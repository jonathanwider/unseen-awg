import logging
import os
import sys
import traceback
from functools import wraps
from typing import Any, Callable

import dask
import zarr
from icecream import ic


def get_n_allocated_cpus(snakemake: Any) -> int:
    """Get the number of CPUs allocated to a Snakemake job.

    Parameters
    ----------
    snakemake : Any
        Snakemake object of the job.

    Returns
    -------
    int
        The job's cpus_per_task resource if it is set, otherwise its threads.
    """
    return getattr(snakemake.resources, "cpus_per_task", None) or snakemake.threads


def limit_thread_pools(
    n_threads: int, n_threads_subprocesses: int | None = None
) -> None:
    """Limit the thread pools of dask and zarr.

    Both size their thread pools from all cores of the node instead of the cores
    allocated to the job, so without a limit a job starts far more threads than it
    has cores.

    Parameters
    ----------
    n_threads : int
        Maximum number of threads of each pool in the current process.
    n_threads_subprocesses : int | None, optional
        Maximum number of threads of each pool in processes started afterwards,
        e.g. joblib workers, which read their configuration from the environment.
        By default n_threads.
    """
    if n_threads_subprocesses is None:
        n_threads_subprocesses = n_threads
    dask.config.set(num_workers=n_threads)
    zarr.config.set({"threading.max_workers": n_threads})
    os.environ["DASK_NUM_WORKERS"] = str(n_threads_subprocesses)
    os.environ["ZARR_THREADING__MAX_WORKERS"] = str(n_threads_subprocesses)


def snakemake_handler(func: Callable) -> Callable:
    """
    Decorator to handle common Snakemake script patterns:
    - Redirect stdout/stderr to log files
    - Configure logging
    - Limit the thread pools of dask and zarr to the CPUs allocated to the job
    - Handle exceptions with proper logging
    - Ensure output streams are flushed
    """

    @wraps(func)
    def wrapper(snakemake: Any) -> None:
        # Redirect stdout and stderr if log files are specified
        if hasattr(snakemake, "log"):
            sys.stdout = open(snakemake.log.stdout, "w", buffering=1)
            sys.stderr = open(snakemake.log.stderr, "w", buffering=1)

        # Configure logging
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(levelname)s - %(message)s",
            stream=sys.stderr,
        )

        try:
            limit_thread_pools(get_n_allocated_cpus(snakemake))
            # Call the actual function
            ic.configureOutput(outputFunction=lambda s: print(s, flush=True))
            func(snakemake)
        except Exception:
            logging.error("Script failed with error:")
            logging.error(traceback.format_exc())
            sys.exit(1)
        finally:
            sys.stdout.flush()
            sys.stderr.flush()

    return wrapper
