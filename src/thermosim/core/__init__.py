"""Shared numerical core: units, statistics, random numbers and result I/O.

This is a vendored, self-contained copy: the project depends on no other
package from the same programme.
"""

import numpy as np

from thermosim.core.stats import (
    Estimate,
    block_average,
    effective_sample_size,
    integrated_autocorrelation_time,
    jackknife_blocks,
    linear_fit,
    mean_estimate,
)
from thermosim.core.units import ISING_TC, K_B, LJUnits


def make_rng(seed: int | None) -> np.random.Generator:
    """The single source of randomness: a PCG64 generator from ``seed``."""
    return np.random.default_rng(seed)


__all__ = [
    "Estimate",
    "ISING_TC",
    "K_B",
    "LJUnits",
    "block_average",
    "effective_sample_size",
    "integrated_autocorrelation_time",
    "jackknife_blocks",
    "linear_fit",
    "make_rng",
    "mean_estimate",
]
