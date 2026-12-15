"""Utility functions for unseen-awg."""

from typing import Literal

import numpy as np
import xarray as xr
from numpy.typing import NDArray

from unseen_awg.timestep_utils import dayofyear_year_to_datetime64


def get_map_valid_n_day_transitions(da: xr.Dataset, n: int) -> xr.Dataset:
    """Map valid n-day transitions in a dataset.

    This function is used when sampling trajectories. In particular, it allows
    identifying the "next state" for each base state - and it allows identifying
    which states are actually valid samples to be included in the sampled time series
    (both the state and the next state are in data set).

    Parameters
    ----------
    da : xr.Dataset
        Input dataset containing valid_time and sample dimensions.
    n : int
        Number of days to look ahead.

    Returns
    -------
    xr.Dataset
        Dataset with next sample, year, and dayofyear information.
    """
    next_year = (da.astype(float) * np.nan).rename("next_year")
    next_dayofyear = (da.astype(float) * np.nan).rename("next_dayofyear")
    next_sample = (da.astype(float) * np.nan).rename("next_sample")

    valid_time = xr.apply_ufunc(
        np.vectorize(dayofyear_year_to_datetime64),
        da.dayofyear,
        da.year,
    ).expand_dims({"sample": da.sample.data}, axis=-1)

    # mask for not missing init times:
    m_init_time_not_nat = ~np.isnat(da)

    sel_init_time = da.data[m_init_time_not_nat.data]
    sel_valid_time = valid_time.data[m_init_time_not_nat.data]
    sel_sample = da.sample.expand_dims(
        {"dayofyear": da.dayofyear, "year": da.year}, axis=(0, 1)
    ).data[m_init_time_not_nat.data]

    next_valid_time = sel_valid_time + np.timedelta64(n, "D")

    # mask for next valid time.
    m_next_valid_time_exists = xr.DataArray(next_valid_time).isin(sel_valid_time).data
    next_valid_time = xr.DataArray(
        next_valid_time[m_next_valid_time_exists], dims="datapoint"
    )
    next_init_time = xr.DataArray(
        sel_init_time[m_next_valid_time_exists], dims="datapoint"
    )

    da_subset = da.sel(
        dayofyear=next_valid_time.dt.dayofyear, year=next_valid_time.dt.year
    )
    idcs_datapoint, idcs_sample = np.where(da_subset == next_init_time)

    nx_doy = da_subset.isel(
        datapoint=xr.DataArray(idcs_datapoint, dims="dim_0"),
        sample=xr.DataArray(idcs_sample, dims="dim_0"),
    ).dayofyear
    nx_yr = da_subset.isel(
        datapoint=xr.DataArray(idcs_datapoint, dims="dim_0"),
        sample=xr.DataArray(idcs_sample, dims="dim_0"),
    ).year
    nx_sample = da_subset.isel(
        datapoint=xr.DataArray(idcs_datapoint, dims="dim_0"),
        sample=xr.DataArray(idcs_sample, dims="dim_0"),
    ).sample

    current_doy = xr.DataArray(
        sel_valid_time[m_next_valid_time_exists][idcs_datapoint], dims="dim_0"
    ).dt.dayofyear
    current_yr = xr.DataArray(
        sel_valid_time[m_next_valid_time_exists][idcs_datapoint], dims="dim_0"
    ).dt.year
    current_sample = xr.DataArray(
        sel_sample[m_next_valid_time_exists][idcs_datapoint], dims="dim_0"
    )

    next_year.loc[
        {"year": current_yr, "dayofyear": current_doy, "sample": current_sample}
    ] = nx_yr
    next_sample.loc[
        {"year": current_yr, "dayofyear": current_doy, "sample": current_sample}
    ] = nx_sample
    next_dayofyear.loc[
        {"year": current_yr, "dayofyear": current_doy, "sample": current_sample}
    ] = nx_doy

    return xr.Dataset(
        {
            "next_sample": next_sample,
            "next_year": next_year,
            "next_dayofyear": next_dayofyear,
        }
    )


def apply_similarity_metric(
    ds_reference: xr.Dataset,
    ds_candidate: xr.Dataset,
    similarity_func,  # The actual function object, e.g., metrics.mse_similarity
    variable_name: str = "geopotential_height",
    ref_core_dims: list | None = None,
    cand_core_dims: list | None = None,
    output_core_dims: list | None = None,
    reduction_axes_for_numpy: tuple[int, ...] = (-3, -2, -1),
    dask_options: dict | None = None,
    **similarity_func_kwargs,  # Extra kwargs for the similarity_func
) -> xr.DataArray:
    """Apply a similarity metric between reference point and candidates.

    Parameters
    ----------
    ds_reference : xr.Dataset
        Reference dataset, expanded to match dimensions of candidates.
    ds_candidate : xr.Dataset
        Candidate for the candidate states.
    similarity_func
        The similarity function to apply.
    variable_name : str, optional
        Name of the variable to compare, by default "geopotential_height".
    ref_core_dims : list of str, optional
        Core dimensions (passed to xr.apply_ufunc) of the reference dataset, by default
        ["latitude", "longitude", "lag"].
    cand_core_dims : list of str, optional
        Core dimensions (passed to xr.apply_ufunc) of the candidate dataset, by default
        ["c_year", "c_sample", "c_ensemble_member", "latitude", "longitude", "lag"].
    output_core_dims : list of str, optional
        Output core dimensions, by default ["c_year", "c_sample", "c_ensemble_member"].
    reduction_axes_for_numpy : tuple of int, optional
        Axes to reduce when applying numpy function, by default (-3, -2, -1).
    dask_options : dict, optional
        Dask options for apply_ufunc, by default None.
    **similarity_func_kwargs
        Additional keyword arguments for the similarity function.

    Returns
    -------
    xr.DataArray
        Array of computed similarities.
    """
    if ref_core_dims is None:
        ref_core_dims = ["latitude", "longitude", "lag"]
    if cand_core_dims is None:
        cand_core_dims = [
            "c_year",
            "c_sample",
            "c_ensemble_member",
            "latitude",
            "longitude",
            "lag",
        ]
    if output_core_dims is None:
        output_core_dims = [
            ["c_year", "c_sample", "c_ensemble_member"]
        ]  # apply_ufunc expects list of lists
    else:
        output_core_dims = [output_core_dims]  # Ensure it's a list of lists

    if dask_options is None:
        dask_options = {"dask": "parallelized", "output_dtypes": [float]}

    # Determine dimensions to exclude from broadcasting/alignment checks
    # These are the dimensions that are *reduced* by the numpy function
    similarity_dims = set(ref_core_dims)  # Assuming these are the ones reduced

    da_reference = ds_reference[variable_name]
    da_candidate = ds_candidate[variable_name]

    # Prepare kwargs for the similarity function
    # The numpy function will receive these through apply_ufunc's kwargs argument
    numpy_func_kwargs = {"reduction_axes": reduction_axes_for_numpy}
    numpy_func_kwargs.update(similarity_func_kwargs)

    da_similarities = xr.apply_ufunc(
        similarity_func,
        da_reference,
        da_candidate,
        input_core_dims=[ref_core_dims, cand_core_dims],
        output_core_dims=output_core_dims,
        exclude_dims=similarity_dims,
        vectorize=True,  # Important if non-core dims don't match perfectly
        kwargs=numpy_func_kwargs,  # Pass reduction_axes and other kwargs here
        **dask_options,
    )
    return da_similarities


def get_k_smallest_indices(arr: NDArray, mask: NDArray, k: int) -> NDArray:
    """Get indices of the k smallest admissible values, in ascending order.

    Parameters
    ----------
    arr : NDArray
        One-dimensional array of values. NaNs are never selected.
    mask : NDArray
        Boolean mask, True for elements that may be selected.
    k : int
        Number of indices to return.

    Returns
    -------
    NDArray
        Indices into arr of the k smallest admissible values, smallest first.

    Raises
    ------
    ValueError
        If k is not positive or exceeds the number of admissible values.
    """
    indices_valid = np.flatnonzero(mask & ~np.isnan(arr))
    if not 1 <= k <= len(indices_valid):
        raise ValueError(
            f"Cannot select k={k} values, {len(indices_valid)} are admissible."
        )

    values = arr[indices_valid]
    smallest = np.argpartition(values, k - 1)[:k]
    return indices_valid[smallest[np.argsort(values[smallest])]]


def get_k_random_indices(
    arr: NDArray, mask: NDArray, k: int, rng: np.random.Generator
) -> NDArray:
    """Get k random indices in an array after applying masking.

    Parameters
    ----------
    arr : NDArray
        Array of values.
    mask : NDArray
        Boolean mask indicating valid elements.
    k : int
        Number of random indices to return.
    rng : np.random.Generator
        Random number generator.

    Returns
    -------
    NDArray
        Array of k random indices.
    """
    indices_valid = np.arange(len(arr))[np.logical_and(~np.isnan(arr), mask)]
    return rng.choice(indices_valid, size=k, replace=False)


def is_no_jump(traj: xr.Dataset) -> NDArray:
    """Check which steps in a trajectory are "jumps".

    For each pair of consecutive states in the trajectory, test whether the trajectory
    has a "jump", i.e. the samples aren't actually consecutive in the original dataset.
    For a reforecast dataset, not having a jump means having the same init_time and
    ensemble_member, while the second state in each pair has a lead_time 1 day larger
    than the first state.

    Parameters
    ----------
    traj : xr.Dataset
        Sampled trajectory data.

    Returns
    -------
    NDArray
        Boolean DataArray indicating where there are no jumps.
    """
    return np.logical_and(
        np.logical_and(
            traj.isel(out_time=slice(1, None)).ensemble_member.data
            == traj.isel(out_time=slice(None, -1)).ensemble_member.data,
            traj.isel(out_time=slice(1, None)).init_time.data
            == traj.isel(out_time=slice(None, -1)).init_time.data,
        ),
        traj.isel(out_time=slice(1, None)).lead_time.data
        == traj.isel(out_time=slice(None, -1)).lead_time.data + np.timedelta64(1, "D"),
    )


def grids_are_identical_subset(
    source_ds: xr.Dataset | xr.DataArray,
    target_ds: xr.Dataset | xr.DataArray,
    coord_names=["latitude", "longitude"],
):
    """Check if target is a simple subset with IDENTICAL spacing"""
    for coord in coord_names:
        source_vals = source_ds[coord].values
        target_vals = target_ds[coord].values

        # Check all target values exist in source
        if not all(np.isin(target_vals, source_vals)):
            return False

        # Check spacing is identical
        source_spacing = np.diff(source_vals)
        target_spacing = np.diff(target_vals)

        # Compare typical spacing (accounting for floating point)
        source_typical = np.median(source_spacing)
        target_typical = np.median(target_spacing)

        if not np.isclose(source_typical, target_typical, rtol=1e-5):
            return False

    return True


def get_area_weights(
    ds: xr.Dataset | xr.DataArray,
    lat_name: str = "latitude",
    lon_name: str = "longitude",
    normalization: Literal["mean-one", "sum-one"] = "mean-one",
) -> xr.DataArray:
    """Exact spherical cell-area weights for a regular lat/lon grid of cell centres.

    Parameters
    ----------
    ds: xr.Dataset | xr.DataArray
        Dataset or DataArray carrying ``lat_name`` and ``lon_name`` as coordinates
        holding cell-centre values. Only the coordinates are read.
    normalization:
        ``"mean-one"`` gives ``weights.mean() == 1`` (so ``weights.sum() == n_cells``),
        which keeps weighted Euclidean distances on the same numerical scale as
        unweighted ones. ``"sum-one"`` gives ``weights.sum() == 1``, i.e. a
        probability measure, for area-weighted means and RMS values.

    Returns
    -------
    xr.DataArray
        Strictly positive 2-D weights on ``(lat_name, lon_name)``.

    Raises
    ------
    ValueError
        If a coordinate has fewer than two points, is not uniformly spaced, or if
        ``normalization`` is not recognised.
    """
    lat: xr.DataArray = ds[lat_name].astype("float64")
    lon: xr.DataArray = ds[lon_name].astype("float64")

    def edges(c: xr.DataArray) -> tuple[xr.DataArray, xr.DataArray]:
        d: np.ndarray = np.diff(c.values)
        if d.size == 0:
            raise ValueError(f"{c.name}: need >= 2 points to infer cell size")
        if not np.allclose(d, d[0], rtol=0.0, atol=1e-6):
            raise ValueError(
                f"{c.name}: non-uniform spacing {np.unique(np.round(d, 6))}"
            )
        half: float = float(d[0]) / 2.0  # signed -> works for ascending or descending
        return c - half, c + half

    lat_lo, lat_hi = edges(lat)
    lon_lo, lon_hi = edges(lon)

    lat_lo = lat_lo.clip(-90.0, 90.0)  # pole-adjacent rows are half cells
    lat_hi = lat_hi.clip(-90.0, 90.0)

    dsin: xr.DataArray = np.abs(np.sin(np.deg2rad(lat_hi)) - np.sin(np.deg2rad(lat_lo)))
    dlon: xr.DataArray = np.abs(np.deg2rad(lon_hi - lon_lo))

    w: xr.DataArray = (dsin * dlon).transpose(lat_name, lon_name)

    if normalization == "mean-one":
        w = w / w.mean()
    elif normalization == "sum-one":
        w = w / w.sum()
    else:
        raise ValueError(f"unknown normalization {normalization!r}")

    return w.rename("area_weights")


# Attribute recording which area weighting a stored circulation variable carries.
AREA_WEIGHTING_ATTR = "area_weighting"
AREA_WEIGHTING_SQRT_MEAN_ONE = "sqrt_mean_one"
AREA_WEIGHTING_NONE = "none"


def apply_sqrt_area_weighting(da: xr.DataArray) -> xr.DataArray:
    """Scale a field by the square root of its mean-one cell-area weights.

    A plain Euclidean distance between fields scaled this way equals the
    area-weighted distance between the original fields, so the weighting is paid
    once in preprocessing rather than in every similarity evaluation. The applied
    weighting is recorded in ``attrs["area_weighting"]`` so that readers can undo
    it with :func:`undo_area_weighting`.

    Parameters
    ----------
    da : xr.DataArray
        Field on a regular ``latitude``/``longitude`` grid.

    Returns
    -------
    xr.DataArray
        Scaled field with the attrs of ``da`` plus ``attrs["area_weighting"]``.
    """
    sqrt_weights = np.sqrt(get_area_weights(da, normalization="mean-one"))
    res = (da * sqrt_weights).transpose(*da.dims).rename(da.name)
    res.attrs = {**da.attrs, AREA_WEIGHTING_ATTR: AREA_WEIGHTING_SQRT_MEAN_ONE}
    return res


def undo_area_weighting(da: xr.DataArray) -> xr.DataArray:
    """Return the physical field of a variable stored with area weighting.

    Reverses :func:`apply_sqrt_area_weighting` according to
    ``attrs["area_weighting"]``. The weights are recomputed from the coordinates
    of ``da``, so ``da`` may be any selection that keeps the full
    ``latitude``/``longitude`` grid.

    Parameters
    ----------
    da : xr.DataArray
        Field read from a preprocessed circulation store.

    Returns
    -------
    xr.DataArray
        Unweighted field, without the ``area_weighting`` attr.

    Raises
    ------
    ValueError
        If ``attrs["area_weighting"]`` is missing or unknown. Stores written before
        the attr was introduced must be regenerated by rerunning
        ``merge_restructure_ds``.
    """
    if AREA_WEIGHTING_ATTR not in da.attrs:
        raise ValueError(
            f"Variable {da.name!r} has no '{AREA_WEIGHTING_ATTR}' attribute, so it is "
            "unknown whether it was area weighted. Regenerate the dataset by "
            "rerunning the 'merge_restructure_ds' and 'to_year_dayofyear_format' rules."
        )
    weighting = da.attrs[AREA_WEIGHTING_ATTR]
    if weighting == AREA_WEIGHTING_NONE:
        res = da.copy(deep=False)
    elif weighting == AREA_WEIGHTING_SQRT_MEAN_ONE:
        sqrt_weights = np.sqrt(get_area_weights(da, normalization="mean-one"))
        res = (da / sqrt_weights).transpose(*da.dims).rename(da.name)
    else:
        raise ValueError(
            f"Variable {da.name!r} has unknown {AREA_WEIGHTING_ATTR}={weighting!r}."
        )
    res.attrs = {k: v for k, v in da.attrs.items() if k != AREA_WEIGHTING_ATTR}
    return res
