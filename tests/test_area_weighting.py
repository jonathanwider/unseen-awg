import numpy as np
import pytest
import xarray as xr

from unseen_awg.utils import (
    AREA_WEIGHTING_ATTR,
    AREA_WEIGHTING_NONE,
    AREA_WEIGHTING_SQRT_MEAN_ONE,
    apply_sqrt_area_weighting,
    get_area_weights,
    undo_area_weighting,
)


def _field() -> xr.DataArray:
    rng = np.random.default_rng(0)
    lat = np.arange(80.0, 19.0, -2.5)
    lon = np.arange(-60.0, 60.1, 2.5)
    return xr.DataArray(
        rng.normal(550.0, 10.0, size=(2, lat.size, lon.size)),
        coords={"lag": [0, 1], "latitude": lat, "longitude": lon},
        dims=("lag", "latitude", "longitude"),
        name="z500",
        attrs={"units": "dam"},
    )


def test_apply_scales_by_sqrt_weights_and_records_attr():
    da = _field()
    weighted = apply_sqrt_area_weighting(da)
    expected = da * np.sqrt(get_area_weights(da, normalization="mean-one"))
    xr.testing.assert_allclose(weighted, expected.transpose(*da.dims))
    assert weighted.dims == da.dims
    assert weighted.name == da.name
    assert weighted.attrs["units"] == "dam"
    assert weighted.attrs[AREA_WEIGHTING_ATTR] == AREA_WEIGHTING_SQRT_MEAN_ONE
    assert AREA_WEIGHTING_ATTR not in da.attrs


def test_undo_inverts_apply():
    da = _field()
    restored = undo_area_weighting(apply_sqrt_area_weighting(da))
    xr.testing.assert_allclose(restored, da)
    assert restored.attrs == da.attrs


def test_undo_on_selection_with_extra_dims():
    da = _field().expand_dims(sample=[0, 1, 2])
    weighted = apply_sqrt_area_weighting(da).isel(sample=[2, 0])
    xr.testing.assert_allclose(undo_area_weighting(weighted), da.isel(sample=[2, 0]))


def test_undo_is_noop_for_unweighted():
    da = _field().assign_attrs({AREA_WEIGHTING_ATTR: AREA_WEIGHTING_NONE})
    restored = undo_area_weighting(da)
    xr.testing.assert_identical(restored, _field())


def test_undo_raises_on_missing_attr():
    with pytest.raises(ValueError, match="merge_restructure_ds"):
        undo_area_weighting(_field())


def test_undo_raises_on_unknown_attr():
    da = _field().assign_attrs({AREA_WEIGHTING_ATTR: "cos_lat"})
    with pytest.raises(ValueError, match="unknown"):
        undo_area_weighting(da)
