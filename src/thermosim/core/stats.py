"""Statistics for correlated time series and independent ensembles.

Every reported mean in this project carries an uncertainty estimate.
Time series from MD and Monte Carlo are autocorrelated, so naive standard
errors are too small; the tools here account for that.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats as _st


@dataclass(frozen=True)
class Estimate:
    """A mean with its standard error and a two-sided confidence interval."""

    mean: float
    stderr: float
    n_eff: float
    ci_low: float
    ci_high: float
    confidence: float = 0.95

    def as_dict(self) -> dict:
        return {
            "mean": self.mean,
            "stderr": self.stderr,
            "n_eff": self.n_eff,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "confidence": self.confidence,
        }


def integrated_autocorrelation_time(x: np.ndarray, c: float = 5.0) -> float:
    """Integrated autocorrelation time tau_int = 1 + 2 sum_t rho(t).

    Uses an FFT autocorrelation and Sokal's automatic window: the sum is
    truncated at the smallest W with W >= c * tau(W). Returns 1.0 for an
    uncorrelated or constant series.
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    if n < 4:
        return 1.0
    y = x - x.mean()
    var = float(np.dot(y, y)) / n
    if var == 0.0:
        return 1.0
    nfft = 1 << (2 * n - 1).bit_length()
    f = np.fft.rfft(y, nfft)
    acf = np.fft.irfft(f * np.conjugate(f), nfft)[:n] / (n * var)
    tau = 1.0
    for w in range(1, n):
        tau += 2.0 * acf[w]
        if w >= c * tau:
            break
    return max(tau, 1.0)


def effective_sample_size(x: np.ndarray) -> float:
    """N / tau_int: the number of effectively independent samples."""
    x = np.asarray(x, dtype=float)
    return x.size / integrated_autocorrelation_time(x)


def mean_estimate(x: np.ndarray, confidence: float = 0.95, correlated: bool = True) -> Estimate:
    """Mean with standard error and Student-t confidence interval.

    If ``correlated`` the standard error uses the effective sample size from
    the integrated autocorrelation time; otherwise samples are treated as
    independent (e.g. one value per random seed).
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    m = float(x.mean())
    if n < 2:
        return Estimate(m, float("nan"), float(n), float("nan"), float("nan"), confidence)
    n_eff = effective_sample_size(x) if correlated else float(n)
    n_eff = max(min(n_eff, float(n)), 1.0)
    se = float(x.std(ddof=1)) / math.sqrt(n_eff)
    dof = max(n_eff - 1.0, 1.0)
    t = float(_st.t.ppf(0.5 + confidence / 2.0, dof))
    return Estimate(m, se, n_eff, m - t * se, m + t * se, confidence)


def block_average(x: np.ndarray, n_blocks: int = 20, confidence: float = 0.95) -> Estimate:
    """Block-averaging estimate of the mean of a correlated series.

    The series is cut into ``n_blocks`` contiguous blocks; the block means are
    treated as independent. Blocks must be longer than the correlation time
    for this to be valid, which :func:`block_error_plateau` helps to check.
    """
    x = np.asarray(x, dtype=float)
    n_blocks = int(min(n_blocks, x.size))
    if n_blocks < 2:
        return mean_estimate(x, confidence, correlated=False)
    b = x.size // n_blocks
    means = x[: b * n_blocks].reshape(n_blocks, b).mean(axis=1)
    return mean_estimate(means, confidence, correlated=False)


def block_error_plateau(x: np.ndarray, min_blocks: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Standard error of the mean versus block size (Flyvbjerg-Petersen).

    Returns (block_sizes, standard_errors). The error rises with block size
    and plateaus once blocks are longer than the correlation time.
    """
    x = np.asarray(x, dtype=float)
    sizes, errs = [], []
    b = 1
    while x.size // b >= min_blocks:
        nb = x.size // b
        means = x[: nb * b].reshape(nb, b).mean(axis=1)
        sizes.append(b)
        errs.append(float(means.std(ddof=1) / math.sqrt(nb)))
        b *= 2
    return np.array(sizes), np.array(errs)


def jackknife_blocks(x: np.ndarray, func, n_blocks: int = 20) -> tuple[float, float]:
    """Blocked jackknife estimate of ``func(x)`` and its standard error.

    Use for nonlinear estimators of correlated data, such as the heat
    capacity (a variance) or the Binder cumulant (a ratio of moments).
    ``x`` may be 1-D or 2-D (rows are time).
    """
    x = np.asarray(x)
    n = x.shape[0]
    n_blocks = int(min(n_blocks, n))
    b = n // n_blocks
    x = x[: b * n_blocks]
    full = float(func(x))
    vals = np.empty(n_blocks)
    for i in range(n_blocks):
        keep = np.concatenate([x[: i * b], x[(i + 1) * b :]])
        vals[i] = func(keep)
    err = math.sqrt((n_blocks - 1) / n_blocks * float(np.sum((vals - vals.mean()) ** 2)))
    return full, err


def linear_fit(t: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Least-squares slope, its standard error, and intercept."""
    res = _st.linregress(np.asarray(t, float), np.asarray(y, float))
    return float(res.slope), float(res.stderr), float(res.intercept)
