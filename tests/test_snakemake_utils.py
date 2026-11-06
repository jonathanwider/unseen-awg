import subprocess
import sys

import dask
import pytest
import zarr

from unseen_awg.snakemake_utils import limit_thread_pools

ENV_VARS = ["DASK_NUM_WORKERS", "ZARR_THREADING__MAX_WORKERS"]


@pytest.fixture
def restore_thread_pool_config(monkeypatch):
    """Restore the configuration that limit_thread_pools changes globally."""
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    with (
        dask.config.set(num_workers=None),
        zarr.config.set({"threading.max_workers": None}),
    ):
        yield


@pytest.mark.usefixtures("restore_thread_pool_config")
def test_limit_thread_pools_current_process():
    limit_thread_pools(n_threads=3, n_threads_subprocesses=1)

    assert dask.config.get("num_workers") == 3
    assert zarr.config.get("threading.max_workers") == 3


@pytest.mark.usefixtures("restore_thread_pool_config")
def test_limit_thread_pools_subprocesses():
    limit_thread_pools(n_threads=3, n_threads_subprocesses=1)

    output = subprocess.run(
        [
            sys.executable,
            "-c",
            "import dask, zarr; print(dask.config.get('num_workers'),"
            + " zarr.config.get('threading.max_workers'))",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert output == ["1", "1"]


@pytest.mark.usefixtures("restore_thread_pool_config")
def test_limit_thread_pools_subprocesses_default_to_n_threads():
    limit_thread_pools(n_threads=3)

    output = subprocess.run(
        [sys.executable, "-c", "import dask; print(dask.config.get('num_workers'))"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert output == ["3"]
