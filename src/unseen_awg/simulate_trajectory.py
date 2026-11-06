"""
Trajectory simulation module for weather generator within Snakemake workflows.

This module provides functionality to simulate weather trajectories using analog
sampling methods with configurable probability models and time stepping approaches.
"""

import datetime
from collections.abc import Mapping
from typing import Any, Literal

import numpy as np
import xarray as xr
import yaml

from unseen_awg.probability_models import build_probability_model
from unseen_awg.sigma_profiles import build_sigma_profile_for_model
from unseen_awg.snakemake_utils import snakemake_handler
from unseen_awg.time_steppers import StandardStepper
from unseen_awg.weather_generator import WeatherGenerator


def simulate_trajectory(
    path_wg: str,
    probability_model_spec: Mapping[str, Any],
    sigma: float,
    seed: int,
    n_days: int,
    blocksize: int,
    path_trajectory: str,
    path_ds_rechunk: str,
    ds_type: Literal["era5", "reforecasts"],
    date_max: str | datetime.date | np.datetime64 | None = None,
    date_protected_end: str | datetime.date | np.datetime64 | None = None,
) -> None:
    """Simulate and save a time series with a weather generator.

    Parameters
    ----------
    path_wg : str
        Path of the directory of the weather generator.
    probability_model_spec : Mapping
        Specification of the probability model to be used when sampling analogs,
        see build_probability_model. It is used as written, constraints anchored
        at a date take it from date_max and date_protected_end.
    sigma : float
        Sigma parameter of the probability model used during sampling. For a day
        of year sigma model, this is the amplitude of the profile.
    seed : int
        Seed for the random sampling of the time series.
    n_days : int
        Number of days in the final time series. Gets rounded to
        conform with the selected blocksize.
    blocksize : int
        Size of the contiguous blocks of states during the sampling of the time series.
    path_trajectory : str
        Path to store the trajectory in.
    path_ds_rechunk : str
        Path of the dataset, chunked along longitudes, that a day of year profile
        of sigma is estimated from. Only read if the probability model uses one.
    ds_type : Literal["era5", "reforecasts"]
        Dataset used (ERA5 reanalysis or reforecasts).
    date_max : str, datetime.date or np.datetime64, optional
        Maximum allowed date for candidate states, required if the probability
        model contains a constraint anchored at it, see build_probability_model.
        By default None.
    date_protected_end : str, datetime.date or np.datetime64, optional
        Last date of the period that must not be used, required if the
        probability model contains an "exclude_forecast_window" constraint.
        By default None.

    Raises
    ------
    ValueError
        If the probability model specification is invalid, or if it requires a
        date that was not supplied.
    """
    # Load weather generator
    wg = WeatherGenerator.load(path_wg)

    # The profile is estimated from the variable the similarities are computed
    # on, so that it scales the same quantity.
    sigma_dayofyear = build_sigma_profile_for_model(
        probability_model_spec,
        da=xr.open_zarr(path_ds_rechunk, decode_timedelta=True)[wg.var],
        ds_type=ds_type,
    )

    # Dates may be given as strings, as datetime.date, which is what an unquoted
    # date in a YAML configuration becomes, or as datetime64.
    probability_model = build_probability_model(
        probability_model_spec,
        sigma=sigma,
        date_max=None if date_max is None else np.datetime64(date_max, "ns"),
        date_protected_end=(
            None
            if date_protected_end is None
            else np.datetime64(date_protected_end, "ns")
        ),
        sigma_dayofyear=sigma_dayofyear,
    )

    # Initialize random number generator
    rng = np.random.default_rng(seed)

    # Calculate number of simulation steps
    n_steps = int(np.ceil(n_days / blocksize))

    # Generate trajectory
    traj, _ = wg.sample_trajectory(
        blocksize=blocksize,
        probability_model=probability_model,
        stepper_class=StandardStepper,
        n_steps=n_steps,
        rng=rng,
        show_progressbar=False,
        debug_entropy=False,
    )

    # Save trajectory to NetCDF file
    traj.to_netcdf(path_trajectory)


@snakemake_handler
def main(snakemake: Any) -> None:
    all_params = snakemake.params.all_params
    tracked_params = snakemake.params.tracked_params
    seed = int(snakemake.wildcards.seed)
    sigma = float(snakemake.wildcards.sigma)
    blocksize = int(snakemake.wildcards.blocksize)
    # The config names an entry of its "probability_models" section, which holds
    # the whole specification of the model. Unknown names already fail while the
    # job graph is built, see get_hash_traj.
    probability_model_spec = snakemake.config["probability_models"][
        all_params["simulate_trajectory.probability_model"]
    ]

    # Update tracked parameters with current run values
    tracked_params["seed"] = seed
    tracked_params["sigma"] = sigma
    tracked_params["blocksize"] = blocksize
    # Record the resolved specification, not only its name, so that the
    # simulation can be reconstructed from its parameter file alone.
    tracked_params["probability_model_spec"] = probability_model_spec

    # Save parameters to output file
    with open(snakemake.output.params, "w") as f:
        yaml.dump(tracked_params, f, default_flow_style=False, sort_keys=False)

    simulate_trajectory(
        path_wg=snakemake.input.path_wg,
        probability_model_spec=probability_model_spec,
        sigma=sigma,
        seed=seed,
        n_days=all_params["simulate_trajectory.n_days"],
        blocksize=blocksize,
        path_trajectory=snakemake.output.nc_trajectory,
        path_ds_rechunk=snakemake.input.path_ds_rechunk,
        ds_type=snakemake.config["dataset_type"],
        date_max=all_params["simulate_trajectory.date_max"],
        date_protected_end=all_params["simulate_trajectory.date_protected_end"],
    )


if __name__ == "__main__":
    main(snakemake=snakemake)  # noqa: F821
