import math

import numpy as np
import pytest

from thermosim import entropy, gas
from thermosim.core import LJUnits, block_average, integrated_autocorrelation_time, mean_estimate


# ----------------------------------------------------------------- statistics
def test_autocorrelation_time_white_noise_is_one():
    x = np.random.default_rng(0).normal(size=20000)
    assert integrated_autocorrelation_time(x) == pytest.approx(1.0, abs=0.15)


def test_autocorrelation_time_ar1_matches_theory():
    phi = 0.9
    rng = np.random.default_rng(1)
    x = np.empty(200000)
    x[0] = 0.0
    e = rng.normal(size=x.size)
    for i in range(1, x.size):
        x[i] = phi * x[i - 1] + e[i]
    tau_exact = (1 + phi) / (1 - phi)  # 19
    assert integrated_autocorrelation_time(x) == pytest.approx(tau_exact, rel=0.15)


def test_confidence_interval_covers_true_mean():
    rng = np.random.default_rng(2)
    hits = 0
    for _ in range(200):
        est = mean_estimate(rng.normal(3.0, 1.0, 50), correlated=False)
        hits += est.ci_low <= 3.0 <= est.ci_high
    assert 0.90 <= hits / 200 <= 0.99


def test_block_average_mean():
    x = np.arange(1000.0)
    assert block_average(x, 10).mean == pytest.approx(x.mean())


def test_lj_units_argon_time_unit():
    # sigma sqrt(m/eps) for argon is about 2.15 ps
    assert LJUnits().time == pytest.approx(2.15e-12, rel=0.01)


# -------------------------------------------------------------------- entropy
def test_shannon_entropy_uniform_and_delta():
    assert entropy.shannon_entropy(np.array([5, 5, 5, 5])) == pytest.approx(math.log(4))
    assert entropy.shannon_entropy(np.array([10, 0, 0])) == 0.0


def test_bins_for_2d_and_3d():
    assert entropy.bins_for(2, 2) == (2, 1)
    assert entropy.bins_for(64, 2) == (8, 8)
    assert entropy.bins_for(2) == (2, 1, 1)
    assert entropy.bins_for(16) == (4, 2, 2)
    assert entropy.bins_for(64) == (4, 4, 4)
    with pytest.raises(ValueError):
        entropy.bins_for(10)


def test_occupancy_3d_counts_every_particle_in_right_cell():
    x = np.array([[0.1, 0.1, 0.1], [1.9, 0.9, 0.9], [1.1, 0.1, 0.6]])
    c = entropy.occupancy(x, (2.0, 1.0, 1.0), (2, 2, 2))
    assert c.sum() == 3
    assert c[0] == 1 and c[7] == 1 and c[1 * 4 + 0 * 2 + 1] == 1


def test_log_multiplicity_matches_exact_small_and_no_overflow_large():
    assert entropy.log_multiplicity(10, 3) == pytest.approx(math.log(math.comb(10, 3)))
    big = entropy.log_multiplicity(10**6, 5 * 10**5)
    assert np.isfinite(big)
    # Stirling: ln C(N, N/2) ~ N ln 2 - 0.5 ln(pi N / 2)
    assert big == pytest.approx(1e6 * math.log(2) - 0.5 * math.log(math.pi * 1e6 / 2), rel=1e-9)


def test_ideal_gas_entropy_change():
    assert entropy.ideal_gas_entropy_change(100, 1.0, 2.0) == pytest.approx(100 * math.log(2))


def test_binomial_equilibrium_moments():
    n, p = entropy.binomial_equilibrium(500)
    mean = float((n * p).sum())
    var = float(((n - mean) ** 2 * p).sum())
    assert mean == pytest.approx(250)
    assert var == pytest.approx(125)


def test_expected_equilibrium_entropy_below_ln_m():
    h = entropy.expected_equilibrium_entropy(100, 64, n_samples=500)
    assert h < math.log(64)
    # Miller-Madow first-order bias (M - 1) / (2N)
    assert math.log(64) - h == pytest.approx(63 / 200, rel=0.25)


# ------------------------------------------------------------------ ideal gas
def test_reflect_single_and_multiple_bounces():
    x = np.array([-0.2, 1.3, 0.5, -1.5, 2.6])
    v = np.ones(5)
    xn, vn, lo, hi = gas.reflect(x, v, 1.0)
    np.testing.assert_allclose(xn, [0.2, 0.7, 0.5, 0.5, 0.6])
    np.testing.assert_array_equal(vn, [-1, -1, 1, 1, 1])
    np.testing.assert_array_equal(lo, [1, 0, 0, 1, 1])
    np.testing.assert_array_equal(hi, [0, 1, 0, 1, 1])


def test_initial_state_in_left_half_with_zero_drift():
    s = gas.initial_state(1000, box=(20.0, 10.0), seed=3)
    assert s.x[:, 0].max() <= 10.0
    np.testing.assert_allclose(s.v.mean(axis=0), 0.0, atol=1e-12)


def test_free_expansion_conserves_energy_and_keeps_particles_inside():
    s = gas.initial_state(300, seed=4)
    r = gas.free_expansion(s, dt=0.01, n_steps=2000, record_every=20)
    np.testing.assert_allclose(r.kinetic, r.kinetic[0], rtol=1e-12)
    x = r.final_state.x
    assert x.min() >= 0.0 and x[:, 0].max() <= 20.0 and x[:, 1].max() <= 10.0
    assert r.n_left[0] == 300
    assert r.entropy[2][0] == 0.0


def test_default_gas_is_3d_and_wall_area():
    s = gas.initial_state(10, seed=0)
    assert s.x.shape == (10, 3) and len(s.box) == 3
    assert gas.wall_area((2.0, 1.0, 1.0)) == pytest.approx(10.0)
    assert gas.wall_area((2.0, 1.0)) == pytest.approx(6.0)


def test_free_expansion_2d_pressure():
    s = gas.initial_state(1000, box=(20.0, 10.0), seed=6)
    r = gas.free_expansion(s, dt=0.01, n_steps=4000, record_every=50, pressure_after=10.0)
    assert r.pressure == pytest.approx(r.pressure_ideal, rel=0.04)


def test_free_expansion_equilibrium_and_pressure():
    s = gas.initial_state(2000, seed=5)
    r = gas.free_expansion(s, dt=0.01, n_steps=6000, record_every=10, pressure_after=20.0)
    late = r.n_left[r.t > 30]
    assert abs(late.mean() - 1000) < 4 * math.sqrt(500)
    assert r.pressure == pytest.approx(r.pressure_ideal, rel=0.03)
    assert r.entropy[2][-1] == pytest.approx(math.log(2), abs=0.01)
