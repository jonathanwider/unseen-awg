import pytest
import xarray as xr

from unseen_awg.sigma_profiles import build_sigma_profile_for_model

# Never read by the tests below, which return or fail before a profile is built.
DA_UNUSED = xr.DataArray([])

SPEC_DAYOFYEAR = {
    "sigma": {
        "kind": "dayofyear",
        "profile": {
            "kind": "saturated_ensemble_spread",
            "lead_time_days_min": 30,
            "half_window_size": 10,
        },
    }
}


@pytest.mark.parametrize("spec", [{"sigma": "constant"}, {"kind": "uniform"}])
def test_build_sigma_profile_for_model_without_profile(spec):
    assert build_sigma_profile_for_model(spec, da=DA_UNUSED, ds_type="era5") is None


def test_build_sigma_profile_for_model_requires_reforecasts():
    with pytest.raises(AssertionError, match="only implemented for reforecasts"):
        build_sigma_profile_for_model(SPEC_DAYOFYEAR, da=DA_UNUSED, ds_type="era5")
