import math

import numpy as np
import pytest

from thermosim.md import (
    MDSystem,
    diffusion_coefficient,
    forces_direct,
    forces_pairs,
    lattice_positions,
    make_lj_system,
    maxwell_velocities,
    mean_squared_displacement,
    neighbour_pairs,
    pair_energy_force,
    radial_distribution,
)


def test_pair_potential_minimum_and_cutoff_continuity():
    rmin = 2 ** (1 / 6)
    u, f = pair_energy_force(np.array([rmin, 2.5 - 1e-9, 2.5, 3.0]))
    # Unshifted force is zero at 2^(1/6); the shift adds -F(rc), tiny but nonzero.
    _, f_rc_shift = pair_energy_force(np.array([2.4999999]))
    assert abs(f[0]) < 0.05
    assert abs(u[1]) < 1e-8 and abs(f[1]) < 1e-7
    assert u[2] == 0.0 and f[2] == 0.0 and u[3] == 0.0
    assert abs(f_rc_shift[0]) < 1e-5


def test_pair_force_is_minus_energy_gradient():
    r = np.linspace(0.95, 2.4, 50)
    h = 1e-6
    u_p, _ = pair_energy_force(r + h)
    u_m, _ = pair_energy_force(r - h)
    _, f = pair_energy_force(r)
    np.testing.assert_allclose(-(u_p - u_m) / (2 * h), f, rtol=1e-6, atol=1e-6)


def test_two_particle_forces_equal_and_opposite():
    x = np.array([[1.0, 1.0], [2.2, 1.0]])
    f, u, w = forces_direct(x, np.array([10.0, 10.0]), True, 2.5)
    np.testing.assert_allclose(f[0], -f[1])
    _, fmag = pair_energy_force(1.2)
    assert f[1, 0] == pytest.approx(float(fmag))  # repulsive at r=1.2? check sign: F>0 pushes j away
    assert w == pytest.approx(float(fmag) * 1.2)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("periodic", [True, False])
def test_neighbour_list_forces_match_direct(dim, periodic):
    rng = np.random.default_rng(7)
    n = 300 if dim == 2 else 400
    box = np.full(dim, (n / 0.5) ** (1 / dim))
    x = lattice_positions(n, np.zeros(dim), box, jitter=0.2, rng=rng)
    f0, u0, w0 = forces_direct(x, box, periodic, 2.5)
    pairs = neighbour_pairs(x, box, periodic, 2.8)
    f1, u1, w1 = forces_pairs(x, box, periodic, 2.5, pairs)
    np.testing.assert_allclose(f1, f0, atol=1e-10)
    assert u1 == pytest.approx(u0, abs=1e-10)
    assert w1 == pytest.approx(w0, abs=1e-9)


def test_cell_and_all_pairs_lists_identical():
    rng = np.random.default_rng(8)
    box = np.array([20.0, 20.0])
    x = rng.uniform(0, 20, (400, 2))
    a = neighbour_pairs(x, box, True, 2.8, use_cells=True)
    b = neighbour_pairs(x, box, True, 2.8, use_cells=False)
    sa = {tuple(sorted(p)) for p in a.tolist()}
    sb = {tuple(sorted(p)) for p in b.tolist()}
    assert sa == sb


def test_fcc_lattice_256_fills_box_with_nearest_spacing():
    from thermosim.md import fcc_positions

    side = (256 / 0.6) ** (1 / 3)
    x = fcc_positions(256, np.zeros(3), np.full(3, side))
    assert x.shape == (256, 3)
    assert x.min() > 0 and x.max() < side
    d = np.sqrt(((x[:, None] - x[None]) ** 2).sum(-1)) + np.eye(256) * 1e9
    assert d.min() == pytest.approx(side / 4 / np.sqrt(2), rel=1e-9)


def test_default_lj_system_is_3d_and_conserves_energy():
    s = make_lj_system(256, 0.6, 1.0, seed=1)
    assert s.dim == 3
    out = s.run(0.002, 1500, 50)
    scale = max(abs(out["total"][0]), out["kinetic"].mean())
    assert np.abs(out["total"] - out["total"][0]).max() / scale < 1e-3


def test_maxwell_velocities_exact_temperature_zero_momentum():
    v = maxwell_velocities(500, 2, 1.7, np.random.default_rng(0))
    np.testing.assert_allclose(v.mean(axis=0), 0, atol=1e-12)
    assert float(np.sum(v * v)) / (2 * 499) == pytest.approx(1.7)


def test_velocity_verlet_harmonic_check_via_two_body_energy():
    # Two particles near the LJ minimum oscillate; Verlet should conserve E to O(dt^2).
    x = np.array([[5.0, 5.0], [6.2, 5.0]])
    v = np.zeros((2, 2))
    errs = []
    for dt in (0.004, 0.002):
        s = MDSystem(x.copy(), v.copy(), np.array([10.0, 10.0]), method="direct")
        e0 = s.total_energy
        out = s.run(dt, int(5 / dt), 1)
        errs.append(np.abs(out["total"] - e0).max())
    assert errs[0] / errs[1] == pytest.approx(4.0, rel=0.3)


def test_nve_energy_drift_small_and_second_order():
    drifts = {}
    for dt in (0.004, 0.002):
        s = make_lj_system(256, 0.6, 1.0, 3, seed=1)
        out = s.run(dt, int(4 / dt), 10)
        scale = max(abs(out["total"][0]), out["kinetic"].mean())
        drifts[dt] = np.abs(out["total"] - out["total"][0]).max() / scale
    assert drifts[0.002] < 1e-3
    assert drifts[0.004] / drifts[0.002] > 2.5


def test_methods_give_same_trajectory():
    a = make_lj_system(128, 0.6, 1.0, 2, seed=2, method="direct")
    b = make_lj_system(128, 0.6, 1.0, 2, seed=2, method="verlet")
    c = make_lj_system(128, 0.6, 1.0, 2, seed=2, method="cells")
    for s in (a, b, c):
        s.run(0.002, 200, 50)
    np.testing.assert_allclose(b.x, a.x, atol=1e-9)
    np.testing.assert_allclose(c.x, a.x, atol=1e-9)
    assert b.n_rebuilds >= 1


def test_momentum_conserved_periodic():
    s = make_lj_system(200, 0.6, 1.0, 2, seed=3)
    s.run(0.002, 500, 100)
    np.testing.assert_allclose(s.v.sum(axis=0), 0.0, atol=1e-10)


def test_walls_keep_particles_in_box():
    rng = np.random.default_rng(4)
    box = np.array([30.0, 15.0])
    x = lattice_positions(150, np.zeros(2), np.array([15.0, 15.0]), 0.05, rng)
    v = maxwell_velocities(150, 2, 1.0, rng)
    s = MDSystem(x, v, box, periodic=False)
    out = s.run(0.002, 1500, 50)
    assert s.x.min() >= 0 and s.x[:, 0].max() <= 30 and s.x[:, 1].max() <= 15
    assert np.abs(out["total"] - out["total"][0]).max() / abs(out["kinetic"].mean()) < 1e-3


def test_nose_hoover_controls_temperature_and_conserves_extended_energy():
    s = make_lj_system(256, 0.6, 1.0, 2, seed=5, thermostat_tau=0.5)
    s.thermostat.temperature = 1.5
    out = s.run(0.002, 8000, 10)
    late = out["temperature"][300:]
    assert late.mean() == pytest.approx(1.5, rel=0.05)
    h = out["extended"]
    assert np.abs(h - h[0]).max() / abs(h[0]) < 2e-3


def test_rdf_ideal_gas_is_flat():
    rng = np.random.default_rng(6)
    box = np.array([40.0, 40.0])
    x = rng.uniform(0, 40, (1500, 2))
    r, g = radial_distribution(x, box, 10.0, 40)
    assert np.mean(g[5:]) == pytest.approx(1.0, abs=0.05)


def test_msd_ballistic_and_diffusion_fit():
    t = np.linspace(0, 10, 101)
    traj = np.zeros((101, 10, 2))
    traj[:, :, 0] = t[:, None] * 0.0
    traj[:, :, 0] = np.sqrt(2 * 2 * 0.3 * t)[:, None]  # MSD = 4 D t with D = 0.3
    m = mean_squared_displacement(traj)
    d, _ = diffusion_coefficient(t, m, 2)
    assert d == pytest.approx(0.3)
    assert math.isclose(m[-1], 4 * 0.3 * 10)
