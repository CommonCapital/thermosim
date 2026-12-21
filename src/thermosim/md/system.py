"""Molecular-dynamics system: velocity Verlet (NVE) and Nose-Hoover (NVT).

Velocity Verlet, as specified:

    r <- r + v dt + a dt^2 / 2
    a_new = F(r) / m
    v <- v + (a + a_new) dt / 2

Nose-Hoover adds a friction variable zeta,

    dv/dt = F/m - zeta v,     dzeta/dt = (2K - f k_B T) / Q,

integrated with the time-reversible Trotter splitting
``e^{L_NH dt/2} e^{L_VV dt} e^{L_NH dt/2}``. The extended energy

    H' = K + U + Q zeta^2 / 2 + f k_B T xi,   dxi/dt = zeta,

is conserved by the exact flow and is used to check the integrator.

Positions are stored *unwrapped* so that mean squared displacements are
correct under periodic boundaries; the minimum image convention and the
cell lists wrap internally.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from thermosim.core import make_rng
from thermosim.gas import reflect
from thermosim.md.forces import forces_direct, forces_pairs, neighbour_pairs


def lattice_positions(
    n: int,
    lo: np.ndarray,
    hi: np.ndarray,
    jitter: float = 0.05,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """N sites of a simple square/cubic lattice filling the region [lo, hi],
    each displaced by a uniform jitter of +/- ``jitter`` lattice spacings."""
    lo = np.asarray(lo, float)
    hi = np.asarray(hi, float)
    d = lo.size
    widths = hi - lo
    # Choose sites per side proportional to the side lengths.
    vol = float(np.prod(widths))
    a = (vol / n) ** (1.0 / d)
    counts = np.maximum(np.ceil(widths / a).astype(int), 1)
    while np.prod(counts) < n:
        counts[np.argmax(widths / counts)] += 1
    spacing = widths / counts
    grids = np.meshgrid(*[np.arange(c) for c in counts], indexing="ij")
    sites = np.stack([g.ravel() for g in grids], axis=1)[:n].astype(float)
    x = lo + (sites + 0.5) * spacing
    if jitter > 0 and rng is not None:
        x += rng.uniform(-jitter, jitter, size=x.shape) * spacing
    return x


def fcc_positions(
    n: int,
    lo: np.ndarray,
    hi: np.ndarray,
    jitter: float = 0.02,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """N sites of a face-centred cubic lattice (4 atoms per cubic cell) in a
    3-D region, the natural close-packed start for a 3-D LJ system. With
    n = 4 k^3 (e.g. 256 = 4 * 4^3) the lattice fills the region exactly."""
    lo = np.asarray(lo, float)
    hi = np.asarray(hi, float)
    widths = hi - lo
    k = int(np.ceil((n / 4.0) ** (1.0 / 3.0)))
    cell = widths / k
    basis = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]])
    g = np.stack(np.meshgrid(np.arange(k), np.arange(k), np.arange(k), indexing="ij"), -1).reshape(-1, 3)
    sites = (g[:, None, :] + basis[None, :, :] + 0.25).reshape(-1, 3)[:n]
    x = lo + sites * cell
    if jitter > 0 and rng is not None:
        x += rng.uniform(-jitter, jitter, size=x.shape) * cell / 2
    return x


def initial_lattice(n: int, lo: np.ndarray, hi: np.ndarray, jitter: float, rng: np.random.Generator) -> np.ndarray:
    """FCC in 3-D, square lattice in 2-D."""
    if np.asarray(lo).size == 3:
        return fcc_positions(n, lo, hi, jitter, rng)
    return lattice_positions(n, lo, hi, jitter, rng)


def maxwell_velocities(
    n: int, d: int, temperature: float, rng: np.random.Generator, mass: float = 1.0, remove_com: bool = True
) -> np.ndarray:
    """Gaussian velocities, COM drift removed, rescaled to exactly ``temperature``."""
    v = rng.normal(0.0, math.sqrt(temperature / mass), size=(n, d))
    if remove_com:
        v -= v.mean(axis=0)
    f = d * (n - 1) if remove_com else d * n
    t_now = mass * float(np.sum(v * v)) / f
    if t_now > 0:
        v *= math.sqrt(temperature / t_now)
    return v


@dataclass
class NoseHoover:
    """Nose-Hoover thermostat at temperature ``temperature`` with mass ``Q``."""

    temperature: float
    q: float
    zeta: float = 0.0
    xi: float = 0.0


@dataclass
class MDSystem:
    """A Lennard-Jones system in reduced units.

    ``method`` selects the force route: ``"direct"`` (O(N^2) reference),
    ``"cells"`` (cell list rebuilt every step) or ``"verlet"`` (Verlet
    neighbour list with ``skin``, rebuilt when any particle has moved more
    than half the skin since the last build).
    """

    x: np.ndarray
    v: np.ndarray
    box: np.ndarray
    periodic: bool = True
    rc: float = 2.5
    skin: float = 0.3
    method: str = "verlet"
    mass: float = 1.0
    thermostat: NoseHoover | None = None
    remove_com: bool = True
    # internal state
    f: np.ndarray = field(init=False, repr=False)
    potential: float = field(init=False, default=0.0)
    virial: float = field(init=False, default=0.0)
    time: float = field(init=False, default=0.0)
    n_rebuilds: int = field(init=False, default=0)
    _pairs: np.ndarray | None = field(init=False, default=None, repr=False)
    _x_at_build: np.ndarray | None = field(init=False, default=None, repr=False)

    def __post_init__(self) -> None:
        self.x = np.ascontiguousarray(self.x, dtype=float)
        self.v = np.ascontiguousarray(self.v, dtype=float)
        self.box = np.asarray(self.box, dtype=float)
        if self.method not in ("direct", "cells", "verlet"):
            raise ValueError(f"unknown force method {self.method!r}")
        self.f, self.potential, self.virial = self.compute_forces()

    # ----------------------------------------------------------------- forces
    @property
    def n(self) -> int:
        return self.x.shape[0]

    @property
    def dim(self) -> int:
        return self.x.shape[1]

    @property
    def dof(self) -> int:
        """Unconstrained degrees of freedom f = d(N - 1) (COM removed) or dN."""
        return self.dim * (self.n - 1) if self.remove_com else self.dim * self.n

    def _rebuild(self) -> None:
        self._pairs = neighbour_pairs(self.x, self.box, self.periodic, self.rc + self.skin, use_cells=True)
        self._x_at_build = self.x.copy()
        self.n_rebuilds += 1

    def compute_forces(self) -> tuple[np.ndarray, float, float]:
        if self.method == "direct":
            return forces_direct(self.x, self.box, self.periodic, self.rc)
        if self.method == "cells":
            pairs = neighbour_pairs(self.x, self.box, self.periodic, self.rc, use_cells=True)
            return forces_pairs(self.x, self.box, self.periodic, self.rc, pairs)
        if self._pairs is None:
            self._rebuild()
        else:
            disp = self.x - self._x_at_build
            if float(np.max(np.einsum("ij,ij->i", disp, disp))) > (0.5 * self.skin) ** 2:
                self._rebuild()
        return forces_pairs(self.x, self.box, self.periodic, self.rc, self._pairs)

    # ------------------------------------------------------------- observables
    @property
    def kinetic(self) -> float:
        return 0.5 * self.mass * float(np.sum(self.v * self.v))

    @property
    def temperature(self) -> float:
        """Kinetic temperature T = 2K / (f k_B), COM motion removed."""
        v = self.v - self.v.mean(axis=0) if self.remove_com else self.v
        return self.mass * float(np.sum(v * v)) / self.dof

    @property
    def total_energy(self) -> float:
        return self.kinetic + self.potential

    @property
    def extended_energy(self) -> float:
        """Conserved quantity: E for NVE, H' for Nose-Hoover."""
        e = self.total_energy
        th = self.thermostat
        if th is not None:
            e += 0.5 * th.q * th.zeta**2 + self.dof * th.temperature * th.xi
        return e

    @property
    def volume(self) -> float:
        return float(np.prod(self.box))

    @property
    def pressure(self) -> float:
        """Virial pressure P = (N k_B T + sum_{i<j} r_ij . F_ij / d) / V.

        Valid for bulk periodic systems."""
        return (self.n * self.temperature + self.virial / self.dim) / self.volume

    # --------------------------------------------------------------- dynamics
    def _thermostat_half(self, dt: float) -> None:
        th = self.thermostat
        f_kt = self.dof * th.temperature
        k2 = 2.0 * self.kinetic
        th.zeta += 0.25 * dt * (k2 - f_kt) / th.q
        scale = math.exp(-0.5 * dt * th.zeta)
        self.v *= scale
        th.xi += 0.5 * dt * th.zeta
        k2 *= scale * scale
        th.zeta += 0.25 * dt * (k2 - f_kt) / th.q

    def step(self, dt: float) -> None:
        """One velocity-Verlet step (wrapped in Nose-Hoover half steps if set)."""
        if self.thermostat is not None:
            self._thermostat_half(dt)
        a = self.f / self.mass
        self.x += self.v * dt + 0.5 * a * dt * dt
        if not self.periodic:
            # Specular walls: mirror the overshoot and flip the normal
            # components of v and of the old acceleration, so the second
            # velocity half-kick acts in the reflected frame.
            for k in range(self.dim):
                xk, vk, lo, hi = reflect(self.x[:, k], self.v[:, k], self.box[k])
                flipped = ((lo + hi) % 2).astype(bool)
                self.x[:, k] = xk
                self.v[:, k] = vk
                a[flipped, k] *= -1.0
        self.f, self.potential, self.virial = self.compute_forces()
        self.v += 0.5 * (a + self.f / self.mass) * dt
        if self.thermostat is not None:
            self._thermostat_half(dt)
        self.time += dt

    def run(self, dt: float, n_steps: int, record_every: int = 10, callback=None) -> dict[str, np.ndarray]:
        """Integrate and record t, K, U, E, extended energy, T and P."""
        n_rec = n_steps // record_every + 1
        out = {k: np.empty(n_rec) for k in ("t", "kinetic", "potential", "total", "extended", "temperature", "pressure")}

        def rec(i: int) -> None:
            out["t"][i] = self.time
            out["kinetic"][i] = self.kinetic
            out["potential"][i] = self.potential
            out["total"][i] = self.total_energy
            out["extended"][i] = self.extended_energy
            out["temperature"][i] = self.temperature
            out["pressure"][i] = self.pressure
            if callback is not None:
                callback(i, self)

        rec(0)
        for s in range(1, n_steps + 1):
            self.step(dt)
            if s % record_every == 0:
                rec(s // record_every)
        return out


def make_lj_system(
    n: int = 256,
    density: float = 0.6,
    temperature: float = 1.0,
    dim: int = 3,
    seed: int | None = 0,
    method: str = "verlet",
    rc: float = 2.5,
    skin: float = 0.3,
    jitter: float = 0.05,
    thermostat_tau: float | None = None,
) -> MDSystem:
    """Bulk periodic LJ system at the given density, 3-D by default.

    3-D starts from a jittered FCC lattice, 2-D from a jittered square one.

    With ``thermostat_tau`` a Nose-Hoover thermostat is attached with
    ``Q = f k_B T tau^2``.
    """
    rng = make_rng(seed)
    side = (n / density) ** (1.0 / dim)
    box = np.full(dim, side)
    x = initial_lattice(n, np.zeros(dim), box, jitter, rng)
    v = maxwell_velocities(n, dim, temperature, rng)
    th = None
    if thermostat_tau is not None:
        f = dim * (n - 1)
        th = NoseHoover(temperature, f * temperature * thermostat_tau**2)
    return MDSystem(x, v, box, periodic=True, rc=rc, skin=skin, method=method, thermostat=th)
