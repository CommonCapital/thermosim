"""Ideal-gas free expansion in a 3-D (or 2-D) box with reflecting walls.

Non-interacting point particles start uniformly in the left half of a
rectangular box ``[0, Lx] x [0, Ly] x [0, Lz]`` (3-D is the default; pass a
two-component box for 2-D). At t = 0 the partition is removed and
each particle moves ballistically, ``r <- r + v dt``. Walls reflect
specularly: the overshoot past a wall is mirrored back and the normal
velocity component changes sign. Pressure is measured from the impulse
``2 m |v_n|`` delivered at each wall reflection, divided by the wall area
(perimeter in 2-D) and the elapsed time; it is compared with ``N k_B T / V``.

Units are reduced: ``k_B = 1`` and mass ``m`` (default 1).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from thermosim.core import make_rng
from thermosim.entropy import bins_for, occupancy, shannon_entropy


@dataclass
class GasState:
    """Positions ``x`` (N, d), velocities ``v`` (N, d) and the box size (d values)."""

    x: np.ndarray
    v: np.ndarray
    box: tuple[float, ...]
    mass: float = 1.0


def initial_state(
    n: int,
    box: tuple[float, ...] = (20.0, 10.0, 10.0),
    temperature: float = 1.0,
    mass: float = 1.0,
    seed: int | None = 0,
    left_fraction: float = 0.5,
    remove_drift: bool = True,
) -> GasState:
    """N particles uniform in the left ``left_fraction`` of the box.

    Velocity components are Gaussian with variance k_B T / m. With
    ``remove_drift`` the centre-of-mass velocity is subtracted.
    """
    rng = make_rng(seed)
    box = tuple(float(b) for b in box)
    d = len(box)
    hi = np.array(box)
    hi[0] *= left_fraction
    x = rng.uniform(0.0, 1.0, size=(n, d)) * hi
    v = rng.normal(0.0, np.sqrt(temperature / mass), size=(n, d))
    if remove_drift and n > 1:
        v -= v.mean(axis=0)
    return GasState(x, v, box, mass)


def wall_area(box: tuple[float, ...]) -> float:
    """Total wall measure: perimeter 2(Lx + Ly) in 2-D, area 2(LxLy + LyLz + LzLx) in 3-D."""
    b = np.asarray(box, float)
    return float(sum(2.0 * np.prod(np.delete(b, k)) for k in range(b.size)))


def reflect(x: np.ndarray, v: np.ndarray, length: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fold coordinates into [0, L] by mirrored overshoot.

    ``x`` is the unfolded coordinate after a ballistic step that started
    inside [0, L]. Works for any number of bounces in one step. Returns the
    folded coordinates, the new velocity components and the number of hits on
    the low (x = 0) and high (x = L) walls for each particle.
    """
    period = 2.0 * length
    y = np.mod(x, period)
    upper = y > length
    xn = np.where(upper, period - y, y)
    vn = np.where(upper, -v, v)
    # Bounces alternate between walls, starting with the wall crossed first.
    c_neg = np.where(x < 0.0, np.floor(-x / length) + 1.0, 0.0).astype(np.int64)
    c_pos = np.where(x > length, np.floor(x / length), 0.0).astype(np.int64)
    hits_low = (c_neg + 1) // 2 + c_pos // 2
    hits_high = c_neg // 2 + (c_pos + 1) // 2
    return xn, vn, hits_low, hits_high


@dataclass
class ExpansionResult:
    """Time series recorded during a free-expansion run."""

    t: np.ndarray
    n_left: np.ndarray
    kinetic: np.ndarray
    entropy: dict[int, np.ndarray]  # bin count M -> H(t)
    pressure: float  # time-averaged wall pressure (force per area; per length in 2-D)
    pressure_ideal: float  # N k_B T / V from the kinetic temperature
    temperature: float
    snapshots: dict[float, np.ndarray] = field(default_factory=dict)
    final_state: GasState | None = None


def kinetic_energy(v: np.ndarray, mass: float = 1.0) -> float:
    return 0.5 * mass * float(np.sum(v * v))


def kinetic_temperature(v: np.ndarray, mass: float = 1.0, remove_com: bool = True) -> float:
    """T = 2K / (f k_B) with f = d N, or d (N - 1) if the COM motion is removed."""
    n, d = v.shape
    f = d * (n - 1) if remove_com and n > 1 else d * n
    vv = v - v.mean(axis=0) if remove_com else v
    return 2.0 * kinetic_energy(vv, mass) / f


def free_expansion(
    state: GasState,
    dt: float = 0.01,
    n_steps: int = 6000,
    record_every: int = 10,
    bins: tuple[int, ...] = (2, 16, 64),
    snapshot_times: tuple[float, ...] = (),
    pressure_after: float = 0.0,
) -> ExpansionResult:
    """Advance the gas ballistically and record macroscopic observables.

    ``pressure_after`` excludes the early transient (t < pressure_after) from
    the wall-impulse pressure average.
    """
    x, v = state.x.copy(), state.v.copy()
    box = tuple(state.box)
    lx = box[0]
    d = len(box)
    m = state.mass
    grids = {mb: bins_for(mb, d) for mb in bins}
    n_rec = n_steps // record_every + 1
    t_rec = np.empty(n_rec)
    n_left = np.empty(n_rec, dtype=np.int64)
    kin = np.empty(n_rec)
    ent = {mb: np.empty(n_rec) for mb in bins}
    snaps: dict[float, np.ndarray] = {}
    pending = sorted(snapshot_times)
    impulse = 0.0
    t_imp = 0.0

    def record(i: int, t: float) -> None:
        t_rec[i] = t
        n_left[i] = int(np.count_nonzero(x[:, 0] < 0.5 * lx))
        kin[i] = kinetic_energy(v, m)
        for mb, g in grids.items():
            ent[mb][i] = shannon_entropy(occupancy(x, box, g))

    record(0, 0.0)
    while pending and pending[0] <= 0.0:
        snaps[pending.pop(0)] = x.copy()
    for step in range(1, n_steps + 1):
        xn = x + v * dt
        t = step * dt
        hit_impulse = 0.0
        vn = np.empty_like(v)
        for k in range(d):
            xk, vk, lo, hi = reflect(xn[:, k], v[:, k], box[k])
            hit_impulse += float(np.sum(np.abs(v[:, k]) * (lo + hi)))
            xn[:, k] = xk
            vn[:, k] = vk
        if t > pressure_after:
            impulse += 2.0 * m * hit_impulse
            t_imp += dt
        x, v = xn, vn
        if step % record_every == 0:
            record(step // record_every, t)
        while pending and pending[0] <= t + 1e-12:
            snaps[pending.pop(0)] = x.copy()
    p_wall = impulse / (t_imp * wall_area(box)) if t_imp > 0 else float("nan")
    temp = kinetic_temperature(v, m, remove_com=False)
    p_ideal = len(x) * temp / float(np.prod(box))
    return ExpansionResult(
        t=t_rec,
        n_left=n_left,
        kinetic=kin,
        entropy=ent,
        pressure=p_wall,
        pressure_ideal=p_ideal,
        temperature=temp,
        snapshots=snaps,
        final_state=GasState(x, v, state.box, m),
    )
