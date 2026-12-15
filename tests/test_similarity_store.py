import numpy as np
import pytest
import xarray as xr
import yaml
import zarr
from zarr.storage import LocalStore

from unseen_awg.data_classes import InitTimeLeadTimeMemberState
from unseen_awg.weather_generator import (
    WeatherGenerator,
    setup_lazy_similarity_dataset,
)

WINDOW_SIZE = 1
N_SHIFT = 2 * (WINDOW_SIZE + 1) + 1
YEARS = [2000, 2001]
N_SAMPLE = 2
N_MEMBER = 2
SHARD = (1, 1, N_SAMPLE, N_MEMBER, N_SHIFT, len(YEARS), N_SAMPLE, N_MEMBER)
INNER_CHUNK = (1, 1, 1, 1, N_SHIFT, len(YEARS), N_SAMPLE, N_MEMBER)
# Day of year indices whose similarities are written; all others stay empty.
I_DOYS_WRITTEN = [0, 100]
BLOCKSIZE = 1


@pytest.fixture
def ds_year_dayofyear():
    dayofyear = np.arange(1, 367)
    init_time = np.array(
        [
            [
                np.datetime64(f"{year}-01-01", "ns") + np.timedelta64(doy - 1, "D")
                if doy <= 365 or year % 4 == 0
                else np.datetime64("NaT", "ns")
                for year in YEARS
            ]
            for doy in dayofyear
        ]
    )
    return xr.Dataset(
        coords={
            "dayofyear": dayofyear,
            "year": YEARS,
            "sample": np.arange(N_SAMPLE),
            "ensemble_member": np.arange(N_MEMBER),
            # As in reforecasts, sample s was initialized s days before its valid
            # time, so each state has its own init_time and lead_time.
            "init_time": (
                ("dayofyear", "year", "sample"),
                init_time[:, :, None] - np.arange(N_SAMPLE) * np.timedelta64(1, "D"),
            ),
        }
    )


@pytest.fixture
def ds_similarities(ds_year_dayofyear):
    return setup_lazy_similarity_dataset(
        ds_year_dayofyear_format=ds_year_dayofyear, window_size=WINDOW_SIZE
    )


@pytest.fixture
def dir_wg(tmp_path, ds_similarities):
    """Weather generator directory with a similarity store written in the same way
    as WeatherGenerator.__init__ does, holding random similarities."""
    path_similarities = tmp_path / "similarities.zarr"
    ds_similarities.to_zarr(path_similarities, compute=False, zarr_format=3)

    values = np.random.default_rng(0).random(ds_similarities.similarities.shape)
    for i_doy in I_DOYS_WRITTEN:
        xr.Dataset(
            {
                "similarities": (
                    ds_similarities.similarities.dims,
                    values[i_doy : i_doy + 1],
                )
            }
        ).to_zarr(path_similarities, region={"dayofyear": slice(i_doy, i_doy + 1)})

    params = {
        "weather_generator.window_size": WINDOW_SIZE,
        "weather_generator.var": "unused",
        "weather_generator.similarity": "mse_similarity",
        "dir_wg": str(tmp_path),
        "zarr_year_dayofyear": "unused",
        "weather_generator.use_precomputed_similarities": True,
    }
    with open(tmp_path / "params.yaml", "w") as f:
        yaml.dump(params, f)
    return tmp_path, values


def select_base_state(ds: xr.Dataset, i_doy: int) -> xr.Dataset:
    return ds.isel(dayofyear=i_doy, year=1, sample=1, ensemble_member=0)


def test_similarity_encoding_shards_per_dayofyear_and_year(ds_similarities):
    assert ds_similarities.similarities.dims[:4] == (
        "dayofyear",
        "year",
        "sample",
        "ensemble_member",
    )
    assert ds_similarities.similarities.encoding["shards"] == SHARD
    assert ds_similarities.similarities.encoding["chunks"] == INNER_CHUNK


def test_similarity_store_is_sharded(dir_wg):
    path_wg, _ = dir_wg
    array = zarr.open_array(path_wg / "similarities.zarr", path="similarities")
    assert array.shards == SHARD
    assert array.chunks == INNER_CHUNK


def test_load_reads_similarities_without_dask(dir_wg):
    path_wg, values = dir_wg
    wg = WeatherGenerator.load(str(path_wg))

    assert wg.ds_similarities.similarities.chunks is None
    i_doy = I_DOYS_WRITTEN[1]
    np.testing.assert_array_equal(
        select_base_state(wg.ds_similarities, i_doy).similarities.values,
        values[i_doy, 1, 1, 0],
    )


def test_load_does_not_cache_similarities(dir_wg):
    path_wg, _ = dir_wg
    wg = WeatherGenerator.load(str(path_wg))

    # Loading all similarities must not keep them attached to the weather generator.
    wg.ds_similarities.similarities.values
    assert not wg.ds_similarities.similarities.variable._in_memory


def test_sampling_a_base_state_reads_only_its_chunk(dir_wg, monkeypatch):
    path_wg, _ = dir_wg
    wg = WeatherGenerator.load(str(path_wg))

    reads = []
    original_get = LocalStore.get

    async def recording_get(self, key, prototype, byte_range=None):
        reads.append((key, byte_range))
        return await original_get(self, key, prototype, byte_range)

    monkeypatch.setattr(LocalStore, "get", recording_get)
    select_base_state(wg.ds_similarities, I_DOYS_WRITTEN[1]).load()

    # The coordinates are in memory, so only the similarities are read, and only
    # partially: the shard index and the chunk of the selected base state.
    assert reads
    assert all(key.startswith("similarities/") for key, _ in reads)
    assert all(byte_range is not None for _, byte_range in reads)


def test_transition_map_is_read_once_into_memory(dir_wg):
    path_wg, _ = dir_wg
    # The first weather generator creates the map file, the second one reads it.
    WeatherGenerator.load(str(path_wg)).get_transition_map(BLOCKSIZE)
    wg = WeatherGenerator.load(str(path_wg))
    transition_map = wg.get_transition_map(BLOCKSIZE)

    assert all(variable._in_memory for variable in transition_map.variables.values())
    assert wg.get_transition_map(BLOCKSIZE) is transition_map


def valid_initialization(
    wg: WeatherGenerator, ensemble_member: int
) -> tuple[xr.Dataset, InitTimeLeadTimeMemberState]:
    """Get a valid initial state and the initialization that selects it."""
    # Sample 0 has a successor one day later in sample 1, which has the same
    # init_time, so it is a valid initial state.
    state = wg.ds_similarities.isel(dayofyear=I_DOYS_WRITTEN[1], year=0, sample=0)
    return state, InitTimeLeadTimeMemberState(
        init_time=state.init_time.data,
        lead_time=state.lead_time.data,
        ensemble_member=ensemble_member,
    )


def test_initial_state_matches_initialization(dir_wg):
    path_wg, _ = dir_wg
    wg = WeatherGenerator.load(str(path_wg))
    state, initialization = valid_initialization(wg, ensemble_member=1)

    initial_state = wg.get_initial_state(
        initialization=initialization,
        map_n_step_transition=wg.get_transition_map(BLOCKSIZE),
        rng=np.random.default_rng(0),
    )

    for name in ["dayofyear", "year", "sample"]:
        assert initial_state[name].item() == state[name].item()
    assert initial_state.ensemble_member.item() == 1


def test_initial_state_rejects_ambiguous_initialization(dir_wg):
    path_wg, _ = dir_wg
    wg = WeatherGenerator.load(str(path_wg))
    _, initialization = valid_initialization(wg, ensemble_member=0)
    # Copy sample 0 to sample 1, so that two valid states have the init_time and
    # lead_time of the initialization.
    transition_map = wg.get_transition_map(BLOCKSIZE).isel(sample=[0])
    ambiguous_map = xr.concat(
        [transition_map, transition_map.assign_coords(sample=[1])], dim="sample"
    )

    with pytest.raises(AssertionError, match="exactly one"):
        wg.get_initial_state(
            initialization=initialization,
            map_n_step_transition=ambiguous_map,
            rng=np.random.default_rng(0),
        )
