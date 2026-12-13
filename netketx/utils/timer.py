"""Elapsed-time helpers for interactive experiments."""

from contextlib import contextmanager
from time import perf_counter

import jax

from .print import mpi_print


@contextmanager
def report_time(name):
    """Time a block. Synchronize outstanding device work inside the block."""
    start = perf_counter()
    yield
    mpi_print(f"Time needed for {name}: {perf_counter() - start}")


def report_time_notebook(func, name):
    """Run twice, waiting for the result of each call before stopping the clock."""

    def measure():
        start = perf_counter()
        jax.block_until_ready(func())
        elapsed, unit = convert_time(perf_counter() - start)
        return f"{elapsed:.2f}{unit}"

    print(f"{name}:\n Warmup time = {measure()}, Actual time = {measure()}")


def convert_time(time_in_seconds):
    if time_in_seconds < 1e-3:
        return time_in_seconds * 1e6, "µs"
    if time_in_seconds < 1:
        return time_in_seconds * 1e3, "ms"
    return time_in_seconds, "s"
