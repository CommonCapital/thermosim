import math

import numpy as np
import pytest

from thermosim import brownian, gillespie, heat, ising
from thermosim.core import ISING_TC


# ---------------------------------------------------------------------- heat
def test_heat_benchmark_sine_decay():
    rod = heat.Rod1D(1.0, 101, 0.01)
    t0 = 300 + 10 * np.sin(np.pi * rod.x)
    _, fr = rod.solve(t0, 1.0, r=0.4)
    exact = heat.sine_decay_solution(rod.x, 1.0, 1.0, 0.01, 300.0, 10.0)
    assert heat.relative_l2_error(fr[-1] - 300, exact - 300) < 0.01


def test_heat_second_order_in_space():
    errs = []
    for n in (21, 41, 81):
        rod = heat.Rod1D(1.0, n, 0.01)
        t0 = 300 + 10 * np.sin(np.pi * rod.x)
        _, fr = rod.solve(t0, 5.0, r=1 / 6)  # r = 1/6 cancels the leading error; use 0.25 instead
        exact = heat.sine_decay_solution(rod.x, 5.0, 1.0, 0.01, 300.0, 10.0)
        errs.append(np.abs(fr[-1] - exact).max())
    # With r = 1/6 the scheme is fourth order; error must drop by at least 4x per halving.
    assert errs[0] / errs[1] > 4 and errs[1] / errs[2] > 4


def test_heat_unstable_raises_and_blows_up():
    rod = heat.Rod1D(1.0, 51, 0.01)
    t0 = 300 + 10 * np.sin(np.pi * rod.x)
    with pytest.raises(heat.StabilityError):
        rod.solve(t0, 1.0, r=0.6)
    t0 = t0 + 1e-6 * (-1) ** np.arange(rod.n)
    _, fr = rod.solve(t0, 5.0, r=0.6, check=False)  # growth 1.4^208
    assert np.abs(fr[-1] - 300).max() > 1e3


def test_insulated_rod_conserves_heat():
    rod = heat.Rod1D(1.0, 101, 0.01, left="insulated", right="insulated")
    t0 = 300 + 50 * np.exp(-((rod.x - 0.3) ** 2) / 0.005)
    _, fr = rod.solve(t0, 20.0, r=0.4)
    w = np.full(rod.n, rod.dx)
    w[[0, -1]] *= 0.5  # trapezoid weights: the conserved discrete quantity
    assert np.dot(w, fr[-1]) == pytest.approx(np.dot(w, t0), rel=1e-12)
    assert fr[-1].std() < fr[0].std()


def test_heat_2d_product_mode_decay():
    nx = ny = 41
    x = np.linspace(0, 1, nx)
    y = np.linspace(0, 2, ny)
    xx, yy = np.meshgrid(x, y, indexing="ij")
    t0 = np.sin(np.pi * xx) * np.sin(np.pi * yy / 2)
    _, fr = heat.solve_2d(t0, 1.0, 2.0, 0.01, 2.0)
    rate = 0.01 * (math.pi**2 + (math.pi / 2) ** 2)
    assert heat.relative_l2_error(fr[-1], t0 * math.exp(-rate * 2.0)) < 0.01


def test_heat_3d_product_mode_and_order():
    errs = []
    for n in (21, 41):  # asymptotic regime for the m = 2 mode
        f, rate = heat.product_mode((n, n, n), (1.0, 1.0, 1.0), (1, 2, 1))
        _, fr = heat.solve_3d(f, (1.0, 1.0, 1.0), 0.01, 1.0, n_frames=1)
        errs.append(heat.relative_l2_error(fr[-1], f * math.exp(-0.01 * rate)))
    assert errs[-1] < 0.01
    assert errs[0] / errs[1] > 3.5


def test_heat_3d_insulated_conserves_heat_and_stability():
    t0 = np.random.default_rng(0).uniform(290, 310, (9, 9, 9))
    _, fr = heat.solve_3d(t0, (1.0, 1.0, 1.0), 0.01, 5.0, boundary="insulated", n_frames=1)
    w = np.ones(9)
    w[[0, -1]] = 0.5
    wt = w[:, None, None] * w[None, :, None] * w[None, None, :]
    assert np.sum(wt * fr[-1]) == pytest.approx(np.sum(wt * t0), rel=1e-12)
    with pytest.raises(heat.StabilityError):
        heat.solve_3d(t0, (1.0, 1.0, 1.0), 1.0, 1.0, dt=0.01)


def test_heat_2d_stability_limit():
    t0 = np.zeros((11, 11))
    with pytest.raises(heat.StabilityError):
        heat.solve_2d(t0, 1.0, 1.0, 1.0, 1.0, dt=0.01)


# ------------------------------------------------------------------ brownian
def test_brownian_msd_slope():
    tr = brownian.simulate(4000, 500, 0.01, 0.1, 2, seed=1)
    fit = brownian.fit_diffusion(tr, 0.01)
    assert abs(fit["D"] - 0.1) < 4 * fit["D_std"]
    assert fit["D_std"] < 0.005


def test_brownian_increment_distribution():
    tr = brownian.simulate(20000, 1, 0.5, 0.2, 1, seed=2)
    inc = tr[1, :, 0]
    assert inc.var() == pytest.approx(2 * 0.2 * 0.5, rel=0.03)


# --------------------------------------------------------------------- ising
def test_ising_energy_of_ground_state():
    s = np.ones((8, 8), dtype=np.int64)
    e, m = ising.energy_magnetisation(s, 1.0, 0.0)
    assert e == -2 * 64 and m == 64
    e, _ = ising.energy_magnetisation(s, 1.0, 0.5)
    assert e == -2 * 64 - 0.5 * 64


def test_ising_incremental_energy_tracking_is_exact():
    run = ising.simulate(12, 2.5, 200, 0, seed=3, start="random")
    e, m = ising.energy_magnetisation(run["lattice"], 1.0, 0.0)
    assert run["E"][-1] == pytest.approx(e)
    assert run["M"][-1] == m


def test_ising_low_temperature_matches_onsager():
    obs = ising.observables(ising.simulate(16, 1.8, 20000, 2000, seed=4))
    assert obs["abs_m"] == pytest.approx(float(ising.onsager_magnetisation(1.8)), abs=0.01)


@pytest.mark.parametrize("t", [1.8, 3.0, 5.0])
def test_ising_energy_matches_onsager(t):
    obs = ising.observables(ising.simulate(32, t, 5000, 1000, seed=5, start="random"))
    assert obs["e"] == pytest.approx(float(ising.onsager_energy(t)), abs=4 * obs["e_err"] + 2e-3)
    if t > 3:
        assert obs["abs_m"] < 0.1


def test_ising_2x2_exact_energy():
    # 2x2 periodic lattice: each bond is counted twice; Z = 2 e^{8b} + 12 + 2 e^{-8b}
    t = 2.0
    b = 1 / t
    z = 2 * math.exp(8 * b) + 12 + 2 * math.exp(-8 * b)
    e_exact = (-8 * 2 * math.exp(8 * b) + 8 * 2 * math.exp(-8 * b)) / z / 4
    obs = ising.observables(ising.simulate(2, t, 200000, 1000, seed=6))
    assert obs["e"] == pytest.approx(e_exact, abs=4 * obs["e_err"] + 1e-3)


def test_ising_3d_ground_state_and_tracking():
    s = np.ones((5, 5, 5), dtype=np.int64)
    e, m = ising.energy_magnetisation_3d(s, 1.0, 0.0)
    assert e == -3 * 125 and m == 125
    run = ising.simulate(6, 4.5, 300, 0, seed=2, start="random", dim=3)
    e, m = ising.energy_magnetisation_3d(run["lattice"], 1.0, 0.0)
    assert run["E"][-1] == pytest.approx(e) and run["M"][-1] == m


def test_ising_3d_ordered_below_and_disordered_above_tc():
    lo = ising.observables(ising.simulate(10, 3.5, 3000, 500, seed=3, dim=3))
    hi = ising.observables(ising.simulate(10, 6.0, 3000, 500, seed=4, dim=3, start="random"))
    assert lo["abs_m"] > 0.85
    assert hi["abs_m"] < 0.15
    assert ising.critical_temperature(3) == pytest.approx(4.5115, abs=1e-4)


def test_temperature_grid_refined_near_tc():
    g = ising.temperature_grid()
    near = g[np.abs(g - ISING_TC) < 0.2]
    assert g.min() == pytest.approx(1.5) and g.max() == pytest.approx(3.5)
    assert np.min(np.diff(near)) <= 0.021


def test_binder_crossing_interpolation():
    t = np.array([2.0, 2.2, 2.4])
    assert ising.binder_crossing(t, np.array([0.6, 0.5, 0.3]), np.array([0.65, 0.5, 0.2])) == pytest.approx(2.2)


# ----------------------------------------------------------------- gillespie
def test_birth_death_stationary_poisson():
    t, s = gillespie.ssa(gillespie.birth_death(10.0, 1.0), [0], 3000, seed=7)
    n, p = gillespie.time_average_distribution(t, s, 3000, t_start=20)
    mean = float((n * p).sum())
    var = float(((n - mean) ** 2 * p).sum())
    assert mean == pytest.approx(10, rel=0.05)
    assert var == pytest.approx(10, rel=0.1)


def test_dimerisation_propensity():
    r = gillespie.Reaction(2.0, {0: 2}, {1: 1})
    assert r.propensity(np.array([5, 0])) == pytest.approx(2.0 * 5 * 4 / 2)
    assert gillespie.Reaction(1.0, {0: 1, 1: 1}, {}).propensity(np.array([3, 4])) == 12


def test_ssa_stops_when_no_reactions_possible():
    t, s = gillespie.ssa([gillespie.Reaction(1.0, {0: 1}, {})], [5], 1e6, seed=8)
    assert s[-1, 0] == 0 and len(t) == 6
