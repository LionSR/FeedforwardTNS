"""Fixtures for all tests."""

from pathlib import Path

import jax
import pytest

MAPS = Path("/proc/self/maps")


@pytest.fixture(autouse=True)
def _free_compiled_programs():
    """Every compiled program holds memory maps, and Linux allows a process 65,530."""
    yield
    if MAPS.exists() and MAPS.read_bytes().count(b"\n") > 30_000:
        jax.clear_caches()
