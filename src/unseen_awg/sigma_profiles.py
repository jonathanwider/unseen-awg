"""Day of year profiles of the standard deviation used in probability models.

A profile is a strictly positive xr.DataArray indexed by "dayofyear". Day of
year being a finite domain, such a profile is the general strictly positive
function of it, tabulated. It is consumed by DayOfYearSigma, which knows nothing
about how it was obtained.

This module owns that production step. Profiles are described by plain
(JSON/YAML serializable) specifications, so that a configuration file can select
one and its hash can cover the choice. Two kinds are available:

* "ensemble_spread_at_lead_time", the spread of the ensemble at a single lead
  time, which measures how uncertain a forecast at that lead time is, and
* "saturated_ensemble_spread", the spread pooled over long lead times, at which
  the members have diverged, which estimates the climatological standard
  deviation of the variable itself.

Note that the two are on different scales, the saturated spread being the larger
one. Profiles are not normalized, so the amplitude sigma that DayOfYearSigma
multiplies them with means something different for each kind.
"""

from collections.abc import Mapping
from typing import Any, Literal

import numpy as np
import xarray as xr

from unseen_awg.preprocessing.compute_climatology import (
    get_sigma2_clim_min_lt,
    get_sigma2_clim_single_lt,
)
from unseen_awg.probability_models import normalize_spec, validate_spec_keys

# Keys each kind expects in its specification. The data the profile is built
# from is injected by the caller of build_sigma_profile and does not appear here.
SIGMA_PROFILE_SPEC_KEYS: dict[str, frozenset[str]] = {
    "ensemble_spread_at_lead_time": frozenset({"lead_time_days", "half_window_size"}),
    "saturated_ensemble_spread": frozenset({"lead_time_days_min", "half_window_size"}),
}


def validate_sigma_profile_spec(spec: Mapping[str, Any] | str) -> None:
    """
    Check that a sigma profile specification is complete and consistent.

    This validates the structure of a specification without building the
    profile, so that it can be called before any data is loaded.

    Parameters
    ----------
    spec : Mapping or str
        Sigma profile specification, containing a "kind" entry that is one of
        the keys of SIGMA_PROFILE_SPEC_KEYS, or a bare string naming that kind.

    Raises
    ------
    ValueError
        If the kind is unknown, or if keys are missing or unexpected.

    Examples
    --------
    >>> validate_sigma_profile_spec(
    ...     {
    ...         "kind": "saturated_ensemble_spread",
    ...         "lead_time_days_min": 30,
    ...         "half_window_size": 30,
    ...     }
    ... )
    """
    validate_spec_keys(normalize_spec(spec), SIGMA_PROFILE_SPEC_KEYS, "sigma profile")


def build_sigma_profile(
    spec: Mapping[str, Any] | str,
    da: xr.DataArray,
) -> xr.DataArray:
    """
    Build a day of year profile of the standard deviation from a specification.

    Parameters
    ----------
    spec : Mapping or str
        Sigma profile specification, see validate_sigma_profile_spec.
    da : xr.DataArray
        Data the profile is estimated from, with ensemble_member, init_time,
        lead_time, latitude and longitude dimensions. May be lazy.

    Returns
    -------
    xr.DataArray
        Strictly positive standard deviation for each day of the year.

    Raises
    ------
    ValueError
        If the specification is invalid.
    AssertionError
        If the resulting profile is not strictly positive, which makes it
        unusable as a standard deviation.
    """
    spec = normalize_spec(spec)
    params = validate_spec_keys(spec, SIGMA_PROFILE_SPEC_KEYS, "sigma profile")
    day = np.timedelta64(1, "D")

    if spec["kind"] == "ensemble_spread_at_lead_time":
        sigma2 = get_sigma2_clim_single_lt(
            da=da.sel(lead_time=params["lead_time_days"] * day).load(),
            hw_sigma=params["half_window_size"],
        )
    else:
        sigma2 = get_sigma2_clim_min_lt(
            da=da,
            lead_time_min=params["lead_time_days_min"] * day,
            hw_sigma=params["half_window_size"],
        )

    profile = np.sqrt(sigma2).compute()
    assert (profile > 0).all(), (
        f"Sigma profile built from {dict(spec)!r} is not strictly positive,"
        + f" its smallest value is {profile.min().data.item()}."
    )
    return profile


def build_sigma_profile_for_model(
    probability_model_spec: Mapping[str, Any],
    da: xr.DataArray,
    ds_type: Literal["era5", "reforecasts"],
) -> xr.DataArray | None:
    """
    Build the day of year profile a probability model specification asks for.

    Only the "dayofyear" sigma model uses a profile, which is described by the
    "profile" entry of its specification. For all other models, including the
    "uniform" kind that has no sigma model, there is nothing to build.

    Parameters
    ----------
    probability_model_spec : Mapping
        Probability model specification, see validate_probability_model_spec in
        the module probability_models.
    da : xr.DataArray
        Data the profile is estimated from, see build_sigma_profile. May be lazy,
        it is only read if a profile is built.
    ds_type : Literal["era5", "reforecasts"]
        Type of the dataset da is taken from.

    Returns
    -------
    xr.DataArray or None
        Strictly positive standard deviation for each day of the year, or None
        if the probability model does not use a profile.

    Raises
    ------
    ValueError
        If the specification of the sigma model or of its profile is invalid.
    AssertionError
        If a profile is asked for on a dataset other than reforecasts, which
        lacks the ensemble the profile is estimated from.
    """
    sigma_spec = normalize_spec(probability_model_spec.get("sigma", "constant"))
    if sigma_spec["kind"] != "dayofyear":
        return None

    assert ds_type == "reforecasts", (
        "Varying sigma currently only implemented for reforecasts."
    )
    return build_sigma_profile(sigma_spec["profile"], da=da)
