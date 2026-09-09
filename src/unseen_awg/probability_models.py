"""Probability models used when sampling analog states.

A probability model turns similarities between the true next state and the
candidate states into unnormalized log probabilities. It is composed of two
orthogonal pieces:

* a SigmaModel, providing the standard deviation that scales the similarities,
  either constant or varying with the day of the year, and
* a sequence of CandidateConstraint objects, each excluding candidates whose
  coordinates are not admissible.

Composing these avoids defining one class per combination of sigma model and
constraints. Models can also be built from plain (JSON/YAML serializable)
specifications via build_probability_model, which allows selecting a model from
a configuration file. See validate_probability_model_spec to check such a
specification without having to construct the model.
"""

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from functools import reduce
from typing import Any

import numpy as np
import xarray as xr
from numpy.typing import NDArray
from scipy.stats import entropy


class ProbabilityModel(ABC):
    """
    Abstract base class for probability models used in analog sampling.

    This class defines the interface for probability models that determine
    the likelihood of selecting an analog based on its similarity with the true next
    state. In some derived classes, restrictions on the coordinates of the candidate
    samples are imposed and probabilities are zero-ed if they aren't fulfilled.
    """

    @abstractmethod
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """
        Initialize the probability model.

        Parameters
        ----------
        *args : Any
            Positional arguments for model initialization.
        **kwargs : Any
            Keyword arguments for model initialization.
        """

    @abstractmethod
    def unnormalized_log_probability(
        self,
        coords_s_next: xr.Dataset,
        coords_candidates: xr.Dataset,
        similarities: NDArray,
    ) -> NDArray:
        """
        Compute unnormalized log probabilities for candidate analogs.

        Parameters
        ----------
        coords_s_next : xr.Dataset
            Coordinates of the true next state.
        coords_candidates : xr.Dataset
            Coordinates of candidate states.
        similarities : NDArray
            Similarity values for candidate states.

        Returns
        -------
        NDArray
            Unnormalized log probabilities for each candidate.
        """

    def sample(
        self,
        rng: np.random.Generator,
        size: int | tuple[int, ...],
        similarities: NDArray,
        coords_s_next: xr.Dataset,
        coords_candidates: xr.Dataset,
    ) -> NDArray:
        """
        Sample analog states using the Gumbel-max trick.

        Parameters
        ----------
        rng : np.random.Generator
            Random number generator.
        size : int or tuple of int
            Number of samples to generate.
        similarities : NDArray
            Similarity values for candidate states.
        coords_s_next : xr.Dataset
            Coordinates of the true next state.
        coords_candidates : xr.Dataset
            Coordinates of candidate states.

        Returns
        -------
        NDArray
            Indices of sampled analog states.
        """
        unnormalized_logp = self.unnormalized_log_probability(
            similarities=similarities,
            coords_s_next=coords_s_next,
            coords_candidates=coords_candidates,
        )

        return gumbel_max_sample(
            unnormalized_logp=unnormalized_logp, rng=rng, size=size
        )

    def get_entropy(
        self,
        coords_s_next: xr.Dataset,
        coords_candidates: xr.Dataset,
        similarities: NDArray,
    ) -> np.float64:
        logits = self.unnormalized_log_probability(
            similarities=similarities,
            coords_s_next=coords_s_next,
            coords_candidates=coords_candidates,
        )
        return entropy(np.exp(logits - logits.max()))


class SigmaModel(ABC):
    """
    Abstract base class for the standard deviation used to scale similarities.

    A sigma model provides the standard deviation sigma that converts
    similarities into unnormalized log probabilities. Implementations may return
    a fixed value or one that depends on the coordinates of the true next state,
    for example on its day of the year.
    """

    @abstractmethod
    def sigma_for(self, coords_s_next: xr.Dataset) -> float:
        """
        Return the standard deviation to be used for a given next state.

        Parameters
        ----------
        coords_s_next : xr.Dataset
            Coordinates of the true next state.

        Returns
        -------
        float
            Standard deviation for the similarity weighting.
        """

    def __repr__(self) -> str:
        args = ", ".join(f"{key}={value!r}" for key, value in vars(self).items())
        return f"{type(self).__name__}({args})"


class ConstantSigma(SigmaModel):
    """
    Standard deviation that is the same for all states.

    If combined with MSE similarities, this amounts to assuming a normal
    distribution centered at s_next with a given standard deviation sigma.
    """

    def __init__(self, sigma: float):
        """
        Initialize the constant sigma model.

        Parameters
        ----------
        sigma : float
            Standard deviation for the similarity weighting.
            Must be a positive value.

        Raises
        ------
        AssertionError
            If sigma is not a positive value.
        """
        assert sigma > 0, "Sigma must be a positive value"
        self.sigma = sigma

    def sigma_for(self, coords_s_next: xr.Dataset) -> float:
        """
        Return the constant standard deviation.

        Parameters
        ----------
        coords_s_next : xr.Dataset
            Coordinates of the true next state (unused in this model).

        Returns
        -------
        float
            Standard deviation for the similarity weighting.
        """
        return self.sigma


class DayOfYearSigma(SigmaModel):
    """
    Standard deviation that varies with the day of the year.

    This model rescales an arbitrary strictly positive profile of sigma values
    over the day of the year, reflecting changes in the variability of the
    atmosphere over the year. Day of year being a finite domain, such a profile
    is the general strictly positive function of it, tabulated.

    How the profile is obtained, for example as an ensemble spread climatology,
    is not a concern of this model, see the module sigma_profiles.
    """

    def __init__(self, sigma: float, sigma_dayofyear: xr.DataArray):
        """
        Initialize the day of year sigma model.

        Parameters
        ----------
        sigma : float
            Amplitude factor for the profile.
            Must be a positive value.
        sigma_dayofyear : xr.DataArray
            Sigma values for each day of the year, indexed by "dayofyear".
            Must be strictly positive.

        Raises
        ------
        AssertionError
            If sigma or any value of the profile is not positive.

        Notes
        -----
        Sigma is split into amplitude and profile to allow rescaling the latter.
        """
        assert sigma > 0, "Sigma must be a positive value"
        assert (sigma_dayofyear > 0).all()
        self.sigma = sigma
        self.sigma_dayofyear = sigma_dayofyear

    def sigma_for(self, coords_s_next: xr.Dataset) -> float:
        """
        Return the standard deviation for the day of year of the next state.

        Parameters
        ----------
        coords_s_next : xr.Dataset
            Coordinates of the true next state.

        Returns
        -------
        float
            Profile value of that day of the year, scaled by the amplitude.
        """
        return (
            self.sigma_dayofyear.sel(
                dayofyear=coords_s_next.valid_time.dt.dayofyear
            ).data.item()
            * self.sigma
        )

    def __repr__(self) -> str:
        # The profile is summarized rather than shown, as it holds one value per
        # day of the year.
        return (
            f"{type(self).__name__}(sigma={self.sigma!r}, sigma_dayofyear="
            f"<{self.sigma_dayofyear.size} values in"
            f" [{self.sigma_dayofyear.min().data.item():.4g},"
            f" {self.sigma_dayofyear.max().data.item():.4g}]>)"
        )


class CandidateConstraint(ABC):
    """
    Abstract base class for restrictions on the coordinates of candidate states.

    A constraint reports which candidates are not admissible. Probability models
    set the unnormalized log probability of excluded candidates to negative
    infinity, so that they are never sampled.
    """

    @abstractmethod
    def excluded(
        self, coords_s_next: xr.Dataset, coords_candidates: xr.Dataset
    ) -> xr.DataArray | NDArray:
        """
        Return a boolean mask that is True for candidates to be excluded.

        Parameters
        ----------
        coords_s_next : xr.Dataset
            Coordinates of the true next state.
        coords_candidates : xr.Dataset
            Coordinates of candidate states.

        Returns
        -------
        xr.DataArray or NDArray
            Boolean mask, True where a candidate must not be sampled.
        """

    def __repr__(self) -> str:
        args = ", ".join(f"{key}={value!r}" for key, value in vars(self).items())
        return f"{type(self).__name__}({args})"


class NotLargerThanFixedDate(CandidateConstraint):
    """
    Constraint excluding candidates whose valid time is later than a fixed date.

    This mimics a forecast setting, in which states that have not been observed
    yet at the time the forecast is issued may not be used as analogs.
    """

    def __init__(self, date_max: np.datetime64):
        """
        Initialize the maximum date restriction.

        Parameters
        ----------
        date_max : np.datetime64
            Maximum allowed date for candidate states.
        """
        self.date_max = date_max

    def excluded(
        self, coords_s_next: xr.Dataset, coords_candidates: xr.Dataset
    ) -> xr.DataArray | NDArray:
        """
        Exclude candidates with a valid time after the maximum date.

        Parameters
        ----------
        coords_s_next : xr.Dataset
            Coordinates of the true next state (unused in this constraint).
        coords_candidates : xr.Dataset
            Coordinates of candidate states.

        Returns
        -------
        xr.DataArray or NDArray
            Boolean mask, True where the valid time is later than date_max.
        """
        return coords_candidates.valid_time > self.date_max


class AssureMoreThanNDaysDistance(CandidateConstraint):
    """
    Constraint assuring a time separation of more than n_days days.

    Candidates within n_days days of the true next state are excluded, both
    bounds included, so that whatever is sampled lies strictly more than n_days
    days away from it. This avoids sampling states that are essentially the state
    to be predicted itself.

    Like ExcludeDatesInWindow, this excludes a window with inclusive boundaries.
    The window is centred on the true next state and therefore moves along the
    trajectory, whereas the window of ExcludeDatesInWindow is the same at every
    step.
    """

    def __init__(self, n_days: int):
        """
        Initialize the time separation.

        Parameters
        ----------
        n_days : int
            Radius in days of the excluded window around the true next state.
            Candidates exactly n_days days away are still excluded, so the
            smallest admissible separation is n_days + 1 days.
        """
        self.n_days = n_days

    def excluded(
        self, coords_s_next: xr.Dataset, coords_candidates: xr.Dataset
    ) -> xr.DataArray | NDArray:
        """
        Exclude candidates that are too close in time to the true next state.

        Parameters
        ----------
        coords_s_next : xr.Dataset
            Coordinates of the true next state.
        coords_candidates : xr.Dataset
            Coordinates of candidate states.

        Returns
        -------
        xr.DataArray or NDArray
            Boolean mask, True where a candidate is at most n_days days away
            from the true next state.
        """
        return abs(
            coords_s_next.valid_time - coords_candidates.valid_time
        ) <= self.n_days * np.timedelta64(1, "D")


class ExcludeDatesInWindow(CandidateConstraint):
    """
    Constraint excluding candidates whose valid time falls in a date window.

    Like AssureMoreThanNDaysDistance, this excludes a window with inclusive
    boundaries. The window is given as two dates and is therefore the same at
    every step, whereas the window of AssureMoreThanNDaysDistance is centred on
    the true next state and moves along the trajectory.

    It holds out a period while leaving the rest of the record available as
    analogs. Placing it over the verification period of an analog forecast, from
    its initialization past its target time, prevents the forecast from sampling
    the states it is meant to predict. Placing it over an observed episode keeps
    a simulation from reproducing that episode.

    Two specification kinds build this constraint, "exclude_dates_in_window",
    which states the window as two dates, and "exclude_forecast_window", which
    derives it from the dates of a forecast setting.
    """

    def __init__(self, window_start: np.datetime64, window_end: np.datetime64):
        """
        Initialize the excluded window.

        Parameters
        ----------
        window_start : np.datetime64
            First excluded date, inclusive.
        window_end : np.datetime64
            Last excluded date, inclusive.

        Raises
        ------
        AssertionError
            If the window ends before it starts.
        """
        assert window_start <= window_end, (
            f"Window ends at {window_end}, before it starts at {window_start}."
        )
        self.window_start = window_start
        self.window_end = window_end

    def excluded(
        self, coords_s_next: xr.Dataset, coords_candidates: xr.Dataset
    ) -> xr.DataArray | NDArray:
        """
        Exclude candidates whose valid time lies inside the window.

        Parameters
        ----------
        coords_s_next : xr.Dataset
            Coordinates of the true next state (unused in this constraint).
        coords_candidates : xr.Dataset
            Coordinates of candidate states.

        Returns
        -------
        xr.DataArray or NDArray
            Boolean mask, True where a candidate falls between window_start and
            window_end, both bounds included.
        """
        return (coords_candidates.valid_time >= self.window_start) & (
            coords_candidates.valid_time <= self.window_end
        )


class NotLargerThanMaxLeadTime(CandidateConstraint):
    """
    Constraint restricting candidates to short lead times.

    Candidates whose lead time, that is valid_time minus init_time, exceeds
    lt_max are excluded. This restricts the analogs to the part of a reforecast
    dataset that is still close to the observed state.
    """

    def __init__(self, lt_max: np.timedelta64):
        """
        Initialize the maximum lead time restriction.

        Parameters
        ----------
        lt_max : np.timedelta64
            Maximal lead time allowed for candidates, inclusive.
        """
        self.lt_max = lt_max

    def excluded(
        self, coords_s_next: xr.Dataset, coords_candidates: xr.Dataset
    ) -> xr.DataArray | NDArray:
        """
        Exclude candidates whose lead time is larger than the maximum lead time.

        Parameters
        ----------
        coords_s_next : xr.Dataset
            Coordinates of the true next state (unused in this constraint).
        coords_candidates : xr.Dataset
            Coordinates of candidate states.

        Returns
        -------
        xr.DataArray or NDArray
            Boolean mask, True where the lead time exceeds lt_max.
        """
        return coords_candidates.valid_time - coords_candidates.init_time > self.lt_max


class AvoidDirectRepeats(CandidateConstraint):
    """
    Constraint excluding the base state of the transition from the candidates.

    A candidate that is the state directly preceding the true next state within
    the same trajectory is an exact repeat of the base state and is excluded.
    """

    def __init__(self) -> None:
        """
        Initialize the direct repeat restriction.

        No parameters are required, the base state is identified from the
        coordinates of the true next state.
        """

    def excluded(
        self, coords_s_next: xr.Dataset, coords_candidates: xr.Dataset
    ) -> xr.DataArray | NDArray:
        """
        Exclude the candidate that is a direct repeat of the base state.

        Parameters
        ----------
        coords_s_next : xr.Dataset
            Coordinates of the true next state.
        coords_candidates : xr.Dataset
            Coordinates of candidate states.

        Returns
        -------
        xr.DataArray or NDArray
            Boolean mask, True for the direct repeat of the base state.
        """
        return (
            (
                coords_s_next.valid_time - np.timedelta64(1, "D")
                == coords_candidates.valid_time
            )
            & (coords_s_next.init_time == coords_candidates.init_time)
            & (coords_s_next.ensemble_member == coords_candidates.ensemble_member)
        )


def apply_constraints(
    logits: NDArray,
    constraints: Sequence[CandidateConstraint],
    coords_s_next: xr.Dataset,
    coords_candidates: xr.Dataset,
) -> NDArray:
    """
    Set the unnormalized log probability of excluded candidates to -infinity.

    Parameters
    ----------
    logits : NDArray
        Unnormalized log probabilities for each candidate. Modified in place.
    constraints : Sequence of CandidateConstraint
        Restrictions on the coordinates of the candidate states. An empty
        sequence leaves the logits unchanged.
    coords_s_next : xr.Dataset
        Coordinates of the true next state.
    coords_candidates : xr.Dataset
        Coordinates of candidate states.

    Returns
    -------
    NDArray
        Unnormalized log probabilities, with excluded candidates set to
        negative infinity.

    Raises
    ------
    AssertionError
        If the constraints exclude every candidate.
    """
    if not constraints:
        return logits

    masks = [
        constraint.excluded(
            coords_s_next=coords_s_next, coords_candidates=coords_candidates
        )
        for constraint in constraints
    ]
    mask = np.asarray(reduce(np.logical_or, masks))

    assert (~mask).any(), (
        f"No candidate found that satisfies the constraints {list(constraints)}."
        + " Consider using a more recent starting point or relaxing the"
        + " constraints."
    )

    logits[mask] = -np.inf
    return logits


class NormalProbabilityModel(ProbabilityModel):
    """
    Probability model assuming probabilities follow a normal distribution.

    If combined with MSE similarities, this amounts to assuming a normal
    distribution centered at s_next, with a standard deviation provided by a
    SigmaModel. Candidates excluded by any of the constraints receive zero
    probability.

    Examples
    --------
    A model with constant sigma and no restrictions on the candidates:

    >>> model = NormalProbabilityModel(sigma=2.5)

    A forecast-like model with a seasonally varying sigma that keeps a minimum
    distance in time between the candidates and the true next state:

    >>> model = NormalProbabilityModel(
    ...     sigma=DayOfYearSigma(sigma=2.5, sigma_dayofyear=sigma_clim),
    ...     constraints=[
    ...         NotLargerThanFixedDate(date_max=date_max),
    ...         AssureMoreThanNDaysDistance(n_days=5),
    ...     ],
    ... )
    """

    def __init__(
        self,
        sigma: SigmaModel | float,
        constraints: Sequence[CandidateConstraint] = (),
    ):
        """
        Initialize the normal probability model.

        Parameters
        ----------
        sigma : SigmaModel or float
            Standard deviation for the similarity weighting. A float is
            interpreted as a ConstantSigma.
        constraints : Sequence of CandidateConstraint, optional
            Restrictions on the coordinates of the candidate states, by default
            no restrictions are imposed.
        """
        self.sigma_model = (
            sigma if isinstance(sigma, SigmaModel) else ConstantSigma(sigma)
        )
        self.constraints = tuple(constraints)

    def unnormalized_log_probability(
        self,
        similarities: NDArray,
        coords_s_next: xr.Dataset,
        coords_candidates: xr.Dataset,
    ) -> NDArray:
        """
        Compute unnormalized log probabilities based on similarities.

        Parameters
        ----------
        similarities : NDArray
            Similarity values for candidate states.
        coords_s_next : xr.Dataset
            Coordinates of the true next state.
        coords_candidates : xr.Dataset
            Coordinates of candidate states.

        Returns
        -------
        NDArray
            Unnormalized log probabilities for each candidate, with candidates
            excluded by the constraints set to negative infinity.

        Raises
        ------
        AssertionError
            If the constraints exclude every candidate.
        """
        sigma = self.sigma_model.sigma_for(coords_s_next=coords_s_next)
        logits = similarities / (2 * sigma**2)

        return apply_constraints(
            logits=logits,
            constraints=self.constraints,
            coords_s_next=coords_s_next,
            coords_candidates=coords_candidates,
        )

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(sigma={self.sigma_model!r},"
            f" constraints={list(self.constraints)!r})"
        )


class UniformProbability(ProbabilityModel):
    """
    Probability model that assigns equal probability to all candidates.

    This model treats all candidate states as equally likely, regardless of
    their similarities. Candidates excluded by any of the constraints receive
    zero probability.
    """

    def __init__(self, constraints: Sequence[CandidateConstraint] = ()) -> None:
        """
        Initialize the Uniform Probability Model.

        Parameters
        ----------
        constraints : Sequence of CandidateConstraint, optional
            Restrictions on the coordinates of the candidate states, by default
            no restrictions are imposed, so that all candidates are treated
            equally.
        """
        self.constraints = tuple(constraints)

    def unnormalized_log_probability(
        self,
        similarities: NDArray,
        coords_s_next: xr.Dataset,
        coords_candidates: xr.Dataset,
    ) -> NDArray:
        """
        Compute unnormalized log probabilities.

        Returns a constant value of 1 for all admissible candidates,
        effectively making them uniformly probable.

        Parameters
        ----------
        similarities : NDArray
            Similarity values for candidate states (ignored in this model).
        coords_s_next : xr.Dataset
            Coordinates of the true next state.
        coords_candidates : xr.Dataset
            Coordinates of candidate states.

        Returns
        -------
        NDArray
            Constant array of ones, representing uniform probabilities, with
            candidates excluded by the constraints set to negative infinity.

        Raises
        ------
        AssertionError
            If the constraints exclude every candidate.
        """
        logits = similarities * 0 + 1

        return apply_constraints(
            logits=logits,
            constraints=self.constraints,
            coords_s_next=coords_s_next,
            coords_candidates=coords_candidates,
        )

    def __repr__(self) -> str:
        return f"{type(self).__name__}(constraints={list(self.constraints)!r})"


# Registries mapping the "kind" of a specification to the class implementing it.
PROBABILITY_MODEL_KINDS: dict[str, type[ProbabilityModel]] = {
    "normal": NormalProbabilityModel,
    "uniform": UniformProbability,
}

SIGMA_MODEL_KINDS: dict[str, type[SigmaModel]] = {
    "constant": ConstantSigma,
    "dayofyear": DayOfYearSigma,
}

CANDIDATE_CONSTRAINT_KINDS: dict[str, type[CandidateConstraint]] = {
    "not_larger_than_fixed_date": NotLargerThanFixedDate,
    "assure_more_than_n_days_distance": AssureMoreThanNDaysDistance,
    # Two ways of specifying an ExcludeDatesInWindow: "exclude_dates_in_window"
    # states the window itself and needs nothing injected, "exclude_forecast_window"
    # derives it from the dates a forecast setting supplies.
    "exclude_dates_in_window": ExcludeDatesInWindow,
    "exclude_forecast_window": ExcludeDatesInWindow,
    "not_larger_than_max_lead_time": NotLargerThanMaxLeadTime,
    "avoid_direct_repeats": AvoidDirectRepeats,
}

# Keys each kind expects in its specification. Parameters that are only known at
# run time, such as the amplitude of sigma, the maximum date of a forecast, or a
# profile computed from the dataset, are injected by the caller of
# build_probability_model and therefore do not appear here.
_SIGMA_SPEC_KEYS: dict[str, frozenset[str]] = {
    "constant": frozenset(),
    # "profile" describes how the caller builds sigma_dayofyear, see the module
    # sigma_profiles. It is opaque here and not consumed by DayOfYearSigma.
    "dayofyear": frozenset({"profile"}),
}

_CONSTRAINT_SPEC_KEYS: dict[str, frozenset[str]] = {
    "not_larger_than_fixed_date": frozenset(),
    "assure_more_than_n_days_distance": frozenset({"n_days"}),
    # The window is stated outright, as two dates. Nothing has to be injected, so
    # this kind can be used wherever the period to exclude is known in advance.
    "exclude_dates_in_window": frozenset({"date_start", "date_end"}),
    # The window spans the dates that date_max and date_protected_end enclose, so
    # that it follows the setting it protects whatever its lead time. Only the
    # margin around date_protected_end is a free choice.
    "exclude_forecast_window": frozenset({"extra_days"}),
    "not_larger_than_max_lead_time": frozenset({"lt_max_days"}),
    "avoid_direct_repeats": frozenset(),
}

# Kinds that are anchored at one of the dates supplied at build time. These
# change with the initialization time of a forecast and are therefore not part of
# a specification.
_CONSTRAINT_KINDS_USING_DATE_MAX = frozenset(
    {"not_larger_than_fixed_date", "exclude_forecast_window"}
)

_CONSTRAINT_KINDS_USING_DATE_PROTECTED_END = frozenset({"exclude_forecast_window"})


def normalize_spec(spec: Mapping[str, Any] | str) -> dict[str, Any]:
    """
    Return a specification as a dictionary with a "kind" entry.

    Parameters
    ----------
    spec : Mapping or str
        Specification, either a mapping containing a "kind" entry or a bare
        string naming the kind.

    Returns
    -------
    dict
        Specification as a dictionary.

    Raises
    ------
    ValueError
        If the specification is not a mapping or a string, or if a mapping does
        not contain a "kind" entry.
    """
    if isinstance(spec, str):
        return {"kind": spec}
    if not isinstance(spec, Mapping):
        raise ValueError(
            f"Expected a mapping or a string as specification, got {spec!r}."
        )
    if "kind" not in spec:
        raise ValueError(f"Specification {dict(spec)!r} is missing the key 'kind'.")
    return dict(spec)


def validate_spec_keys(
    spec: Mapping[str, Any],
    expected_keys: Mapping[str, frozenset[str]],
    what: str,
) -> dict[str, Any]:
    """
    Check the "kind" of a specification and the keys it provides.

    Parameters
    ----------
    spec : Mapping
        Specification, containing a "kind" entry and the parameters of that kind.
    expected_keys : Mapping of str to frozenset of str
        Keys expected for each known kind.
    what : str
        Name of the thing being validated, used in error messages.

    Returns
    -------
    dict
        Parameters of the specification, that is the specification without its
        "kind" entry.

    Raises
    ------
    ValueError
        If the kind is unknown, or if keys are missing or unexpected.
    """
    kind = spec["kind"]
    if kind not in expected_keys:
        raise ValueError(
            f"Unknown {what} kind {kind!r}."
            + f" Available kinds: {sorted(expected_keys)}."
        )

    params = {key: value for key, value in spec.items() if key != "kind"}
    missing = expected_keys[kind] - set(params)
    unexpected = set(params) - expected_keys[kind]
    if missing:
        raise ValueError(f"{what} kind {kind!r} is missing the keys {sorted(missing)}.")
    if unexpected:
        raise ValueError(
            f"{what} kind {kind!r} got unexpected keys {sorted(unexpected)}."
            + f" Expected keys: {sorted(expected_keys[kind])}."
        )
    return params


def validate_probability_model_spec(spec: Mapping[str, Any]) -> None:
    """
    Check that a probability model specification is complete and consistent.

    This validates the structure of a specification without constructing the
    model, so that it can be called before any data is loaded, for example while
    the workflow's job graph is being built.

    Parameters
    ----------
    spec : Mapping
        Probability model specification. Recognized keys are "kind", one of the
        keys of PROBABILITY_MODEL_KINDS and "normal" by default, "sigma", the
        specification of the sigma model, required for the "normal" kind and
        forbidden otherwise, and "constraints", a sequence of constraint
        specifications, empty by default.

    Raises
    ------
    ValueError
        If the specification contains unknown kinds or keys, or if required keys
        are missing.

    Examples
    --------
    >>> validate_probability_model_spec(
    ...     {
    ...         "sigma": {
    ...             "kind": "dayofyear",
    ...             "profile": {
    ...                 "kind": "ensemble_spread_at_lead_time",
    ...                 "lead_time_days": 4,
    ...                 "half_window_size": 30,
    ...             },
    ...         },
    ...         "constraints": [
    ...             {"kind": "exclude_forecast_window", "extra_days": 2},
    ...             {"kind": "assure_more_than_n_days_distance", "n_days": 5},
    ...         ],
    ...     }
    ... )
    """
    spec = dict(spec)
    kind = spec.pop("kind", "normal")
    if kind not in PROBABILITY_MODEL_KINDS:
        raise ValueError(
            f"Unknown probability model kind {kind!r}."
            + f" Available kinds: {sorted(PROBABILITY_MODEL_KINDS)}."
        )

    sigma_spec = spec.pop("sigma", None)
    constraint_specs = spec.pop("constraints", None) or []
    if spec:
        raise ValueError(
            f"Probability model specification got unexpected keys {sorted(spec)}."
            + " Expected keys: ['constraints', 'kind', 'sigma']."
        )

    if kind == "normal":
        if sigma_spec is None:
            raise ValueError(
                "Probability model kind 'normal' requires the key 'sigma'."
            )
        validate_spec_keys(normalize_spec(sigma_spec), _SIGMA_SPEC_KEYS, "sigma model")
    elif sigma_spec is not None:
        raise ValueError(
            f"Probability model kind {kind!r} does not accept the key 'sigma'."
        )

    if isinstance(constraint_specs, Mapping | str):
        raise ValueError(
            "Expected a sequence of constraint specifications, got"
            + f" {constraint_specs!r}."
        )
    for constraint_spec in constraint_specs:
        validate_spec_keys(
            normalize_spec(constraint_spec),
            _CONSTRAINT_SPEC_KEYS,
            "candidate constraint",
        )


def build_sigma_model(
    spec: Mapping[str, Any] | str,
    sigma: float,
    sigma_dayofyear: xr.DataArray | None = None,
) -> SigmaModel:
    """
    Build a sigma model from a specification.

    Parameters
    ----------
    spec : Mapping or str
        Sigma model specification, containing a "kind" entry that is one of the
        keys of SIGMA_MODEL_KINDS, or a bare string naming that kind.
    sigma : float
        Standard deviation, or its amplitude for the "dayofyear" kind. This is
        typically varied during tuning and therefore not part of the
        specification.
    sigma_dayofyear : xr.DataArray, optional
        Sigma values for each day of the year, required for the "dayofyear"
        kind. How it is built is described by the "profile" entry of the
        specification, see the module sigma_profiles.

    Returns
    -------
    SigmaModel
        The sigma model described by the specification.

    Raises
    ------
    ValueError
        If the specification is invalid, or if sigma_dayofyear is required but
        was not supplied.
    """
    spec = normalize_spec(spec)
    validate_spec_keys(spec, _SIGMA_SPEC_KEYS, "sigma model")

    if spec["kind"] == "constant":
        return ConstantSigma(sigma=sigma)

    if sigma_dayofyear is None:
        raise ValueError(
            "Sigma model kind 'dayofyear' requires sigma_dayofyear, built from"
            + f" the profile specification {spec['profile']!r}."
        )
    return DayOfYearSigma(sigma=sigma, sigma_dayofyear=sigma_dayofyear)


def build_constraint(
    spec: Mapping[str, Any] | str,
    date_max: np.datetime64 | None = None,
    date_protected_end: np.datetime64 | None = None,
) -> CandidateConstraint:
    """
    Build a candidate constraint from a specification.

    Parameters
    ----------
    spec : Mapping or str
        Constraint specification, containing a "kind" entry that is one of the
        keys of CANDIDATE_CONSTRAINT_KINDS, or a bare string naming that kind.
        The bound of the "not_larger_than_max_lead_time" kind is given in days,
        as "lt_max_days", the window of the "exclude_dates_in_window" kind as
        "date_start" and "date_end", and the margin of the
        "exclude_forecast_window" kind as "extra_days".
    date_max : np.datetime64, optional
        Maximum allowed date for candidate states, required for the kinds in
        _CONSTRAINT_KINDS_USING_DATE_MAX, which are anchored at it. This changes
        with the initialization time of a forecast and is therefore not part of
        the specification.
    date_protected_end : np.datetime64, optional
        Last date of the period that must not be used, around which the margin
        given by the specification is applied on both sides. Required for the
        kinds in _CONSTRAINT_KINDS_USING_DATE_PROTECTED_END. In a forecast
        setting this is the target time, so that the window derived from it
        covers the whole verification period whatever the lead time.

    Returns
    -------
    CandidateConstraint
        The constraint described by the specification.

    Raises
    ------
    ValueError
        If the specification is invalid, or if a date it is anchored at was not
        supplied.
    """
    spec = normalize_spec(spec)
    params = validate_spec_keys(spec, _CONSTRAINT_SPEC_KEYS, "candidate constraint")
    kind = spec["kind"]

    if kind in _CONSTRAINT_KINDS_USING_DATE_MAX and date_max is None:
        raise ValueError(f"Candidate constraint kind {kind!r} requires date_max.")
    if (
        kind in _CONSTRAINT_KINDS_USING_DATE_PROTECTED_END
        and date_protected_end is None
    ):
        raise ValueError(
            f"Candidate constraint kind {kind!r} requires date_protected_end."
        )

    if kind == "not_larger_than_fixed_date":
        return NotLargerThanFixedDate(date_max=date_max)

    if kind == "assure_more_than_n_days_distance":
        return AssureMoreThanNDaysDistance(n_days=params["n_days"])

    if kind == "exclude_dates_in_window":
        # Dates may be given as strings, as datetime.date, which is what an
        # unquoted date in a YAML configuration becomes, or as datetime64.
        return ExcludeDatesInWindow(
            window_start=np.datetime64(params["date_start"], "ns"),
            window_end=np.datetime64(params["date_end"], "ns"),
        )

    if kind == "exclude_forecast_window":
        extra = params["extra_days"] * np.timedelta64(1, "D")
        # Two lower edges are needed and the earlier of them wins. One starts the
        # window right after the last admissible date, so that this constraint
        # and NotLargerThanFixedDate agree on which dates they admit up to
        # date_max. The other keeps the margin against dependent states
        # symmetric around date_protected_end, which reaches further back
        # whenever the margin exceeds the distance to date_max.
        return ExcludeDatesInWindow(
            window_start=min(
                date_max + np.timedelta64(1, "D"), date_protected_end - extra
            ),
            window_end=date_protected_end + extra,
        )

    if kind == "not_larger_than_max_lead_time":
        return NotLargerThanMaxLeadTime(
            lt_max=params["lt_max_days"] * np.timedelta64(1, "D")
        )

    return AvoidDirectRepeats()


def build_probability_model(
    spec: Mapping[str, Any],
    sigma: float | None = None,
    date_max: np.datetime64 | None = None,
    date_protected_end: np.datetime64 | None = None,
    sigma_dayofyear: xr.DataArray | None = None,
) -> ProbabilityModel:
    """
    Build a probability model from a specification.

    The specification holds the parameters that select a model, so that it can be
    read from a configuration file and hashed. Parameters that are only known at
    run time are passed separately: sigma, which is varied during tuning,
    date_max and date_protected_end, which change with the initialization time of
    a forecast, and sigma_dayofyear, which is built from the dataset.

    Parameters
    ----------
    spec : Mapping
        Probability model specification, see validate_probability_model_spec.
    sigma : float, optional
        Standard deviation for the similarity weighting, required for the
        "normal" kind.
    date_max : np.datetime64, optional
        Maximum allowed date for candidate states, required if the constraints
        include "not_larger_than_fixed_date" or "exclude_forecast_window",
        both of which are anchored at it.
    date_protected_end : np.datetime64, optional
        Last date of the period that must not be used, required if the
        constraints include "exclude_forecast_window". In a forecast setting
        this is the target time, see build_constraint.
    sigma_dayofyear : xr.DataArray, optional
        Sigma values for each day of the year, required for the sigma model kind
        "dayofyear". See build_sigma_profile in the module sigma_profiles.

    Returns
    -------
    ProbabilityModel
        The probability model described by the specification.

    Raises
    ------
    ValueError
        If the specification is invalid, or if a run time parameter it requires
        was not supplied.

    Examples
    --------
    >>> model = build_probability_model(
    ...     {
    ...         "sigma": "constant",
    ...         "constraints": [{"kind": "not_larger_than_fixed_date"}],
    ...     },
    ...     sigma=2.5,
    ...     date_max=np.datetime64("2020-01-01"),
    ... )
    """
    validate_probability_model_spec(spec)

    spec = dict(spec)
    kind = spec.get("kind", "normal")
    constraints = [
        build_constraint(
            constraint_spec,
            date_max=date_max,
            date_protected_end=date_protected_end,
        )
        for constraint_spec in spec.get("constraints") or []
    ]

    if kind == "uniform":
        return UniformProbability(constraints=constraints)

    if sigma is None:
        raise ValueError("Probability model kind 'normal' requires sigma.")
    sigma_model = build_sigma_model(
        spec["sigma"], sigma=sigma, sigma_dayofyear=sigma_dayofyear
    )
    return NormalProbabilityModel(sigma=sigma_model, constraints=constraints)


# The classes below are kept so that existing callers and stored configurations
# keep working. They only assemble a NormalProbabilityModel from a sigma model
# and constraints and are deprecated in favour of doing so directly, or of
# building the model from a specification via build_probability_model.
#
# Their signatures are the historical ones. In particular n_days_min asked for a
# separation of at least that many days, whereas AssureMoreThanNDaysDistance
# excludes its radius inclusively, hence the n_days_min - 1 below.
class NormalProbability(NormalProbabilityModel):
    """
    Deprecated, use NormalProbabilityModel(sigma=sigma) instead.

    Probability model assuming probabilities follow a normal distribution with a
    constant standard deviation and no restrictions on the candidates.
    """

    def __init__(self, sigma: float):
        """
        Initialize the Normal Probability Model.

        Parameters
        ----------
        sigma : float
            Standard deviation for the similarity weighting.
            Must be a positive value.
        """
        super().__init__(sigma=ConstantSigma(sigma=sigma))


class NormalProbabilitySeasonality(NormalProbabilityModel):
    """
    Deprecated, use NormalProbabilityModel with a DayOfYearSigma instead.

    Probability model with a standard deviation that varies with the day of the
    year and no restrictions on the candidates.
    """

    def __init__(self, sigma: float, sigma_climatology: xr.DataArray):
        """
        Initialize the Seasonally Variable Probability Model.

        Parameters
        ----------
        sigma : float
            Amplitude factor for the climatological sigma.
        sigma_climatology : xr.DataArray
            Sigma values for each day of the year.
        """
        super().__init__(
            sigma=DayOfYearSigma(sigma=sigma, sigma_dayofyear=sigma_climatology)
        )


class NormalProbabilityAvoidDirectRepeats(NormalProbabilityModel):
    """
    Deprecated, use NormalProbabilityModel with an AvoidDirectRepeats constraint.

    Probability model with a constant standard deviation that never samples the
    base state of the transition.
    """

    def __init__(self, sigma: float):
        """
        Initialize the Probability Model that Avoids Direct Repeats.

        Parameters
        ----------
        sigma : float
            Standard deviation for the similarity weighting.
            Must be a positive value.
        """
        super().__init__(
            sigma=ConstantSigma(sigma=sigma), constraints=[AvoidDirectRepeats()]
        )


class NormalProbabilityKeepMinimalNDays(NormalProbabilityModel):
    """
    Deprecated, use NormalProbabilityModel with an
    AssureMoreThanNDaysDistance constraint.

    Probability model with a constant standard deviation that enforces a minimum
    time separation to the true next state.
    """

    def __init__(self, sigma: float, n_days_min: int):
        """
        Initialize the Probability Model with Minimal Time Separation.

        Parameters
        ----------
        sigma : float
            Standard deviation for the similarity weighting.
            Must be a positive value.
        n_days_min : int
            Minimum number of days required between candidate and next state.
            Kept as it was, so a separation of exactly n_days_min days is still
            admissible, which is one day less than the radius the equivalent
            AssureMoreThanNDaysDistance excludes.
        """
        super().__init__(
            sigma=ConstantSigma(sigma=sigma),
            constraints=[AssureMoreThanNDaysDistance(n_days=n_days_min - 1)],
        )


class NormalProbabilityNotLargerThanFixedDate(NormalProbabilityModel):
    """
    Deprecated, use NormalProbabilityModel with a NotLargerThanFixedDate
    constraint.

    Probability model with a constant standard deviation that restricts
    candidates to a maximum date.
    """

    def __init__(self, sigma: float, date_max: np.datetime64):
        """
        Initialize the Probability Model with Maximum Date Restriction.

        Parameters
        ----------
        sigma : float
            Standard deviation for the similarity weighting.
            Must be a positive value.
        date_max : np.datetime64
            Maximum allowed date for candidate states.
        """
        super().__init__(
            sigma=ConstantSigma(sigma=sigma),
            constraints=[NotLargerThanFixedDate(date_max=date_max)],
        )


class NormalProbabilitySeasonalityNotLargerThanFixedDate(NormalProbabilityModel):
    """
    Deprecated, use NormalProbabilityModel with a DayOfYearSigma and a
    NotLargerThanFixedDate constraint.

    Combines seasonality in sigma with the forecast-like condition of not using
    states past a certain date.
    """

    def __init__(
        self, sigma: float, sigma_climatology: xr.DataArray, date_max: np.datetime64
    ):
        """
        Initialize the Seasonally Variable Probability Model.

        Parameters
        ----------
        sigma : float
            Amplitude factor for the climatological sigma.
        sigma_climatology : xr.DataArray
            Sigma values for each day of the year.
        date_max : np.datetime64
            Maximum allowed date for candidate states.
        """
        super().__init__(
            sigma=DayOfYearSigma(sigma=sigma, sigma_dayofyear=sigma_climatology),
            constraints=[NotLargerThanFixedDate(date_max=date_max)],
        )


class NormalProbabilitySeasonalityNotLargerThanFixedDateKeepMinimalNDays(
    NormalProbabilityModel
):
    """
    Deprecated, use NormalProbabilityModel with a DayOfYearSigma and the
    NotLargerThanFixedDate and AssureMoreThanNDaysDistance constraints.

    Combines seasonality in sigma with the forecast-like condition of not using
    states past a certain date and forbids resampling states whose valid times
    are too close to each other.
    """

    def __init__(
        self,
        sigma: float,
        sigma_climatology: xr.DataArray,
        date_max: np.datetime64,
        n_days_min: int,
    ):
        """
        Initialize the Seasonally Variable Probability Model.

        Parameters
        ----------
        sigma : float
            Amplitude factor for the climatological sigma.
        sigma_climatology : xr.DataArray
            Sigma values for each day of the year.
        date_max : np.datetime64
            Maximum allowed date for candidate states.
        n_days_min : int
            Minimum number of days required between candidate and next state.
            Kept as it was, so a separation of exactly n_days_min days is still
            admissible, which is one day less than the radius the equivalent
            AssureMoreThanNDaysDistance excludes.
        """
        super().__init__(
            sigma=DayOfYearSigma(sigma=sigma, sigma_dayofyear=sigma_climatology),
            constraints=[
                NotLargerThanFixedDate(date_max=date_max),
                AssureMoreThanNDaysDistance(n_days=n_days_min - 1),
            ],
        )


class NormalProbabilitySeasonalityNotLargerThanFixedDateKeepMinimalNDaysSubsetLt(
    NormalProbabilityModel
):
    """
    Deprecated, use NormalProbabilityModel with a DayOfYearSigma and the
    NotLargerThanFixedDate, AssureMoreThanNDaysDistance and
    NotLargerThanMaxLeadTime constraints.

    Combines seasonality in sigma with the forecast-like condition of not using
    states past a certain date, forbids resampling states whose valid times are
    too close to each other and restricts the candidates to short lead times.

    Notes
    -----
    The lead time restriction now excludes candidates whose lead time is larger
    than lt_max, as documented, that is lt_max is the inclusive upper bound of
    the admissible lead times. The previous implementation excluded those whose
    lead time was smaller than or equal to lt_max, keeping exactly the
    complement.
    """

    def __init__(
        self,
        sigma: float,
        sigma_climatology: xr.DataArray,
        date_max: np.datetime64,
        n_days_min: int,
        lt_max: np.timedelta64,
    ):
        """
        Initialize the Seasonally Variable Probability Model.

        Parameters
        ----------
        sigma : float
            Amplitude factor for the climatological sigma.
        sigma_climatology : xr.DataArray
            Sigma values for each day of the year.
        date_max : np.datetime64
            Maximum allowed date for candidate states.
        n_days_min : int
            Minimum number of days required between candidate and next state.
            Kept as it was, so a separation of exactly n_days_min days is still
            admissible, which is one day less than the radius the equivalent
            AssureMoreThanNDaysDistance excludes.
        lt_max : np.timedelta64
            Maximal lead time allowed for candidates.
        """
        super().__init__(
            sigma=DayOfYearSigma(sigma=sigma, sigma_dayofyear=sigma_climatology),
            constraints=[
                NotLargerThanFixedDate(date_max=date_max),
                AssureMoreThanNDaysDistance(n_days=n_days_min - 1),
                NotLargerThanMaxLeadTime(lt_max=lt_max),
            ],
        )


# gumbel sampling trick: https://en.wikipedia.org/wiki/Categorical_distribution#Sampling_via_the_Gumbel_distribution
def gumbel_max_sample(
    unnormalized_logp: NDArray,
    rng: np.random.Generator,
    size: int | tuple[int, ...],
) -> NDArray:
    """
    Sample from a categorical distribution using the Gumbel-max trick.

    This method provides an efficient way to sample from a categorical distribution
    by using the properties of the Gumbel distribution.

    Parameters
    ----------
    unnormalized_logp : NDArray
        Unnormalized log probabilities for each category.
    rng : np.random.Generator
        Random number generator.
    size : int or tuple of int
        Number of samples to generate.

    Returns
    -------
    NDArray
        Indices of sampled categories.

    Notes
    -----
    The Gumbel-max trick allows sampling from a categorical distribution
    without explicitly normalizing probabilities.
    """
    if type(size) is int:
        size = (size,)
    z = rng.gumbel(loc=0, scale=1, size=size + unnormalized_logp.shape)
    return (unnormalized_logp + z).reshape(size + (-1,)).argmax(axis=-1)
