from typing import Any

import numpy as np
import xarray as xr
import yaml
from icecream import ic
from tqdm.auto import tqdm

from unseen_awg.snakemake_utils import snakemake_handler
from unseen_awg.utils import (
    AREA_WEIGHTING_ATTR,
    AREA_WEIGHTING_NONE,
    apply_sqrt_area_weighting,
)


def groups_counts_init_time(
    valid_time: xr.DataArray,
) -> tuple[xr.DataArray, xr.DataArray]:
    """
    Given a 2D xarray DataArray of valid_time (with dimensions init_time and lead_time),
    return unique values of valid_time, their counts, and a lookup table for init_time.

    Parameters
    ----------
    valid_time : xr.DataArray
        Array of valid_times with dimensions (init_time, lead_time).
        Order of dimensions should not matter.

    Returns
    -------
    tuple[xr.DataArray, xr.DataArray]
        Tuple containing:
        - DataArray with counts of each valid_time.
        - DataArray with counts of each valid_time and lookup table for init_time
    """
    # Group by unique values
    gb = valid_time.groupby(valid_time)

    # Get counts
    counts_valid_times = gb.count()

    # Calculate maximum number of samples for efficient memory allocation
    max_n_samples = counts_valid_times.max().data

    # Initialize array to store init_times for each valid_time and sample
    init_times = xr.DataArray(
        np.full(
            (len(counts_valid_times), max_n_samples),
            fill_value=np.datetime64("NaT", "ns"),
        ),
        coords={
            "valid_time": counts_valid_times.valid_time,
            "sample": np.arange(max_n_samples),
        },
    )

    # Populate init_times for each valid_time
    for vt, idcs in gb.groups.items():
        idcs = np.unravel_index(idcs, shape=valid_time.shape)
        i_lead_time = valid_time.dims.index("init_time")
        init_times.loc[
            {"valid_time": vt, "sample": slice(None, len(idcs[i_lead_time]) - 1)}
        ] = valid_time.init_time.isel(init_time=idcs[i_lead_time]).data.astype(
            "datetime64[ns]"
        )

    # sort samples such that for a given valid_time,
    # the init_time increases with increasing sample.
    return counts_valid_times, xr.apply_ufunc(
        np.sort, init_times, input_core_dims=[["sample"]], output_core_dims=[["sample"]]
    )


def get_new_coordinates(
    d: xr.DataArray | xr.Dataset, counts_valid_times: xr.DataArray
) -> dict[str, np.ndarray]:
    """
    Extract new coordinates for restructured data with valid_time and sample dimensions.

    Parameters
    ----------
    d : xr.DataArray | xr.Dataset
        Original dataset or data array including init_time and lead_time dimensions.
    counts_valid_times : xr.DataArray
        DataArray with unique valid_time values (coords) and their counts.

    Returns
    -------
    dict[str, np.ndarray]
        Dictionary of new coordinates for valid_time and sample dimensions.
    """
    new_coords = {}
    new_coords["valid_time"] = counts_valid_times.valid_time.data
    new_coords["sample"] = np.arange(counts_valid_times.max())

    # Include other dimensions except init_time and lead_time
    new_coords = new_coords | {
        dim: d.coords[dim] for dim in d.dims if dim not in ["init_time", "lead_time"]
    }

    return new_coords


def get_indices_of_valid_time(
    valid_time_da: xr.DataArray, valid_time: np.datetime64
) -> dict[str, xr.DataArray]:
    """
    Given an array of valid_time values and a specific valid_time, extract a dict
    of indices (for lead_time, init_time) that can be used to extract all elements
    of valid_time_da with date valid_time.

    Parameters
    ----------
    valid_time_da : xr.DataArray
        Array of valid time steps.
    valid_time : np.datetime64
        Specific valid date to select indices for.

    Returns
    -------
    dict[str, xr.DataArray]
        Dictionary of indices for init_time and lead_time dimensions.

    Raises
    ------
    ValueError
        If valid_time_da contains dimensions not in (init_time, lead_time).
    """
    # Transpose to ensure consistent indexing regardless of dimension order
    valid_time_da = valid_time_da.transpose("init_time", "lead_time")

    # Create boolean mask and sort by init_time
    m = (valid_time_da == valid_time).to_series()
    m = m[m].sort_index()  # Sort in ascending order of init_time

    indices = {}
    indices["init_time"] = xr.DataArray(
        np.empty(len(m), dtype="datetime64[ns]"), coords={"sample": np.arange(len(m))}
    )
    indices["lead_time"] = xr.DataArray(
        np.empty(len(m), dtype="timedelta64[ns]"), coords={"sample": np.arange(len(m))}
    )

    # Extract indices for each dimension
    for i, dim in enumerate(valid_time_da.dims):
        if dim == "init_time":
            indices[dim].data = np.array([idx[i] for idx in m.index]).astype(
                "datetime64[ns]"
            )
        elif dim == "lead_time":
            indices[dim].data = np.array([idx[i] for idx in m.index]).astype(
                "timedelta64[ns]"
            )
        else:
            raise ValueError(
                "Invalid dimension. Dimension name must be in (init_time, lead_time)"
            )
    return indices


def to_valid_time_sample(ds: xr.Dataset) -> xr.Dataset:
    """
    Restructure dataset from (init_time, lead_time) to (valid_time, sample) dimensions.

    Parameters
    ----------
    ds : xr.Dataset
        Dataset with dimensions including init_time and lead_time.

    Returns
    -------
    xr.Dataset
        Restructured dataset with valid_time and sample dimensions.
        Includes init_time variable that allows reconstructing init_time for each sample
    """
    counts_valid_times, init_times = groups_counts_init_time(ds.valid_time)

    coords = get_new_coordinates(ds, counts_valid_times)
    res = xr.Dataset(coords=coords)

    for var in ds.data_vars:
        # Initialize empty data array
        coords_var = get_new_coordinates(ds[var], counts_valid_times)
        res[var] = xr.DataArray(
            np.full([len(c) for c in coords_var.values()], fill_value=np.nan),
            coords=coords_var,
        )

        # Process each valid_time
        for valid_time in res.valid_time:
            indices = get_indices_of_valid_time(ds.valid_time, valid_time)
            slice_samples = slice(
                None, counts_valid_times.sel(valid_time=valid_time) - 1
            )
            loc = {"valid_time": valid_time, "sample": slice_samples}
            dims_out = [dim for dim in res[var].dims if dim != "valid_time"]

            # Select and transpose data
            res[var].loc[loc] = (
                ds[var]
                .sel(init_time=indices["init_time"], lead_time=indices["lead_time"])
                .drop_vars(("init_time"))
                .transpose(*dims_out)
            )
        res[var].attrs = ds[var].attrs

    res["init_time"] = init_times
    return res


def merge_restructure_reforecasts(
    dt_used_in_sim: list[int],
    path_input: str,
    path_output: str,
    use_area_weighting: bool = True,
) -> None:
    """
    Merge and restructure reforecast data into valid_time/sample format with
    optional standardization.

    This function takes reforecast data in (init_time, lead_time) format and
    restructures it into (valid_time, sample) dimensions that we introduce to keep
    the weather generator's similarity computations memory and compute efficient.
    The function also prepares data for weather generators that compute similarities
    over more than one timestep by introducing a `lag` dimension.

    Parameters
    ----------
    dt_used_in_sim : list[int]
        List of time lags (in days) to be used in similarity calculations.
    path_input : str
        Path to the input Zarr store containing reforecast data.
    path_output : str
        Path where the restructured dataset will be saved as NetCDF.
    use_area_weighting : bool, optional
        Whether area weighting is to be used in the similarity computation, implement
        because rescaling of dataset is more efficient. By default True.

    Raises
    ------
    ValueError
        If 0 is not included in `dt_used_in_sim`.
    """

    a_dt_used_in_sim = np.array(dt_used_in_sim)
    # Load data
    ds = xr.open_zarr(path_input, decode_timedelta=True)

    # Validate lead time parameters

    if np.max(a_dt_used_in_sim) - np.min(a_dt_used_in_sim) >= len(ds.lead_time):
        raise ValueError(
            "Difference between lags cannot be larger than lead_time dimension length."
        )
    assert 0 in a_dt_used_in_sim, "0 must be included in 'dt_used_in_sim'."

    ic("Restructure data.")

    # Prepare time arrays
    dt_used_in_sim = np.array(a_dt_used_in_sim) * np.timedelta64(1, "D").astype(
        "timedelta64[ns]"
    )
    sel_lead_times = ds.lead_time.isel(
        lead_time=slice(
            -np.amin(a_dt_used_in_sim),
            len(ds.lead_time) - np.amax(a_dt_used_in_sim),
        )
    )
    assert np.isin(
        sel_lead_times
        + xr.DataArray(np.timedelta64(1, "D") * a_dt_used_in_sim, dims="lag"),
        ds.lead_time,
    ).all(), "Invalid setup. Would require accessing lead_times that are not available."

    # Restructure data
    ds = ds.assign_coords(valid_time=ds.init_time + ds.lead_time)
    ds_res = to_valid_time_sample((ds.sel(lead_time=sel_lead_times)).compute())

    # Calculate lead time and init_time
    lead_time = ds_res.valid_time - ds_res.init_time
    init_time = ds_res.init_time
    m = ~np.isnat(lead_time)
    ic(m)

    # Fill data
    for var in ds_res.data_vars:
        if var != "init_time":
            # The weather generator can compute similarities between
            # groups of dates. Set up arrayset to do this.
            da_list = [ds_res[var]] * len(dt_used_in_sim)
            da_list = [
                da_i.expand_dims({"lag": np.array([lag])}, axis=-3)
                for (da_i, lag) in zip(da_list, dt_used_in_sim)
            ]
            stacked_da = xr.concat(da_list, dim="lag")

            # Prepare original data for lagging
            da = (
                ds[var]
                .drop_vars("valid_time")
                .transpose(
                    "init_time",
                    "lead_time",
                    "ensemble_member",
                    "latitude",
                    "longitude",
                )
            )

            # Fill data
            for lag in tqdm(
                dt_used_in_sim, desc=f"Copy lagged values for variable {var}"
            ):
                ic(lag, lead_time)
                ic(lag + lead_time)
                ic(init_time)
                ic(
                    da.sel(
                        lead_time=lead_time + lag,
                        init_time=init_time,
                        method="nearest",
                    )
                )
                ic(
                    da.sel(
                        lead_time=lead_time + lag,
                        init_time=init_time,
                        method="nearest",
                    ).data
                )
                ic(stacked_da)
                ic(stacked_da.loc[{"lag": lag}])
                ic(stacked_da.loc[{"lag": lag}].data)
                ic(stacked_da.loc[{"lag": lag}].data[m, ...].shape)
                if lag != np.timedelta64(0):
                    stacked_da.loc[{"lag": lag}].data[m, ...] = (
                        da.sel(
                            lead_time=lead_time + lag,
                            init_time=init_time,
                            method="nearest",
                        )
                        .load()
                        .data[m, ...]
                    )
            # if we want to use area-weighting in the similarity computation,
            # a cheaper way to do this is to scale the input datasets to the similarity
            # measure. The applied weighting is recorded in the variable's attrs so
            # that readers of the data can undo it (see undo_area_weighting).
            if use_area_weighting:
                ds_res[var] = apply_sqrt_area_weighting(stacked_da)
            else:
                ds_res[var] = stacked_da.assign_attrs(
                    {AREA_WEIGHTING_ATTR: AREA_WEIGHTING_NONE}
                )

    # Save final result
    ds_res.to_netcdf(path_output)


@snakemake_handler
def main(snakemake: Any) -> None:
    all_params = snakemake.params.all_params.copy()
    with open(snakemake.output.params, "w") as f:
        yaml.dump(
            snakemake.params.tracked_params.copy(),
            f,
            default_flow_style=False,
            sort_keys=False,
        )
    merge_restructure_reforecasts(
        dt_used_in_sim=all_params["merge_restructure_ds.dt_used_in_sim"],
        use_area_weighting=all_params["merge_restructure_ds.use_area_weighting"],
        path_input=snakemake.input.path_zarr,
        path_output=snakemake.output.nc_file,
    )


if __name__ == "__main__":
    main(snakemake)  # noqa: F821
