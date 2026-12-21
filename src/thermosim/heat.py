"""Explicit (FTCS) finite-difference solver for the heat equation in 1-D, 2-D and 3-D.

    dT/dt = alpha * laplacian(T)

1-D update with ``r = alpha dt / dx^2 <= 1/2`` (stability):

    T_new[j] = T[j] + r (T[j+1] - 2 T[j] + T[j-1])

written into a separate output buffer. In d dimensions the (2d+1)-point
Laplacian is used with the stability limit ``alpha dt sum_k 1/dx_k^2 <= 1/2``
(five-point in 2-D, seven-point in 3-D).

Boundaries: ``"fixed"`` (Dirichlet, end values held) or ``"insulated"``
(zero flux, mirror ghost node T[-1] = T[1], second-order accurate).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


class StabilityError(ValueError):
    """Raised when the explicit scheme's stability limit is exceeded."""


def stability_number_1d(alpha: float, dt: float, dx: float) -> float:
    return alpha * dt / dx**2


def stability_number_2d(alpha: float, dt: float, dx: float, dy: float) -> float:
    return alpha * dt * (1.0 / dx**2 + 1.0 / dy**2)


def step_1d(t: np.ndarray, r: float, left: str = "fixed", right: str = "fixed", out: np.ndarray | None = None) -> np.ndarray:
    """One FTCS step of the 1-D heat equation into a separate buffer."""
    if out is None:
        out = np.empty_like(t)
    out[1:-1] = t[1:-1] + r * (t[2:] - 2.0 * t[1:-1] + t[:-2])
    if left == "fixed":
        out[0] = t[0]
    elif left == "insulated":
        out[0] = t[0] + 2.0 * r * (t[1] - t[0])
    else:
        raise ValueError(f"unknown boundary {left!r}")
    if right == "fixed":
        out[-1] = t[-1]
    elif right == "insulated":
        out[-1] = t[-1] + 2.0 * r * (t[-2] - t[-1])
    else:
        raise ValueError(f"unknown boundary {right!r}")
    return out


@dataclass
class Rod1D:
    """A 1-D rod of length ``length`` discretised with ``n`` nodes (both ends included)."""

    length: float
    n: int
    alpha: float
    left: str = "fixed"
    right: str = "fixed"

    @property
    def dx(self) -> float:
        return self.length / (self.n - 1)

    @property
    def x(self) -> np.ndarray:
        return np.linspace(0.0, self.length, self.n)

    def max_dt(self) -> float:
        return 0.5 * self.dx**2 / self.alpha

    def solve(
        self, t0: np.ndarray, t_end: float, dt: float | None = None, r: float | None = None, n_frames: int = 50, check: bool = True
    ) -> tuple[np.ndarray, np.ndarray]:
        """Integrate to ``t_end``. Give either ``dt`` or the stability number
        ``r``; the last step is shortened so the final time is exact.
        Returns (times, frames) with frames of shape (n_frames + 1, n)."""
        if dt is None:
            dt = (0.4 if r is None else r) * self.dx**2 / self.alpha
        n_steps = int(math.ceil(t_end / dt - 1e-12))
        dt = t_end / n_steps
        r_num = stability_number_1d(self.alpha, dt, self.dx)
        if check and r_num > 0.5 + 1e-12:
            raise StabilityError(f"r = {r_num:.4f} > 1/2: explicit scheme unstable")
        a = np.array(t0, dtype=float)
        b = np.empty_like(a)
        frame_steps = np.unique(np.linspace(0, n_steps, n_frames + 1).round().astype(int))
        times, frames = [0.0], [a.copy()]
        for s in range(1, n_steps + 1):
            step_1d(a, r_num, self.left, self.right, out=b)
            a, b = b, a
            if s in frame_steps:
                times.append(s * dt)
                frames.append(a.copy())
        return np.array(times), np.array(frames)


def sine_decay_solution(x: np.ndarray, t: float, length: float, alpha: float, base: float, amplitude: float, mode: int = 1) -> np.ndarray:
    """Exact T(x, t) = base + A sin(k pi x / L) exp(-alpha (k pi / L)^2 t) with fixed ends."""
    k = mode * math.pi / length
    return base + amplitude * np.sin(k * x) * math.exp(-alpha * k * k * t)


def stability_number_nd(alpha: float, dt: float, spacings) -> float:
    """alpha dt sum_k 1/dx_k^2, which must not exceed 1/2."""
    return alpha * dt * float(sum(1.0 / h**2 for h in spacings))


def step_nd(t: np.ndarray, r: tuple[float, ...], boundary: str = "fixed", out: np.ndarray | None = None) -> np.ndarray:
    """One FTCS step in any dimension (1-D, 2-D, 3-D) with the (2d+1)-point Laplacian.

    ``r[k] = alpha dt / dx_k^2``. ``fixed`` holds every boundary node;
    ``insulated`` uses mirror ghost nodes (zero normal gradient).
    """
    if boundary not in ("fixed", "insulated"):
        raise ValueError(f"unknown boundary {boundary!r}")
    if out is None:
        out = np.empty_like(t)
    p = np.pad(t, 1, mode="reflect")
    core = tuple(slice(1, -1) for _ in range(t.ndim))
    out[:] = t
    for k, rk in enumerate(r):
        plus = list(core)
        minus = list(core)
        plus[k] = slice(2, None)
        minus[k] = slice(None, -2)
        out += rk * (p[tuple(plus)] - 2.0 * t + p[tuple(minus)])
    if boundary == "fixed":
        for k in range(t.ndim):
            for edge in (0, -1):
                idx = [slice(None)] * t.ndim
                idx[k] = edge
                out[tuple(idx)] = t[tuple(idx)]
    return out


def solve_nd(
    t0: np.ndarray,
    lengths: tuple[float, ...],
    alpha: float,
    t_end: float,
    dt: float | None = None,
    boundary: str = "fixed",
    n_frames: int = 20,
    check: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate the heat equation on a node grid covering [0, L_1] x ... x [0, L_d]."""
    spacings = [length / (n - 1) for length, n in zip(lengths, t0.shape, strict=True)]
    if dt is None:
        dt = 0.4 / (alpha * sum(1.0 / h**2 for h in spacings))
    n_steps = int(math.ceil(t_end / dt - 1e-12))
    dt = t_end / n_steps
    s_num = stability_number_nd(alpha, dt, spacings)
    if check and s_num > 0.5 + 1e-12:
        raise StabilityError(f"alpha dt sum 1/dx^2 = {s_num:.4f} > 1/2: unstable")
    r = tuple(alpha * dt / h**2 for h in spacings)
    a = np.array(t0, dtype=float)
    b = np.empty_like(a)
    frame_steps = set(np.linspace(0, n_steps, n_frames + 1).round().astype(int).tolist())
    times, frames = [0.0], [a.copy()]
    for s in range(1, n_steps + 1):
        step_nd(a, r, boundary, out=b)
        a, b = b, a
        if s in frame_steps:
            times.append(s * dt)
            frames.append(a.copy())
    return np.array(times), np.array(frames)


def step_2d(t: np.ndarray, rx: float, ry: float, boundary: str = "fixed", out: np.ndarray | None = None) -> np.ndarray:
    """One FTCS step of the 2-D heat equation (see :func:`step_nd`)."""
    return step_nd(t, (rx, ry), boundary, out)


def solve_2d(t0, lx, ly, alpha, t_end, dt=None, boundary="fixed", n_frames=20, check=True):
    """2-D plate on [0, lx] x [0, ly] (see :func:`solve_nd`)."""
    return solve_nd(t0, (lx, ly), alpha, t_end, dt, boundary, n_frames, check)


def solve_3d(t0, lengths, alpha, t_end, dt=None, boundary="fixed", n_frames=20, check=True):
    """3-D block; stable for alpha dt (1/dx^2 + 1/dy^2 + 1/dz^2) <= 1/2 (see :func:`solve_nd`)."""
    return solve_nd(t0, tuple(lengths), alpha, t_end, dt, boundary, n_frames, check)


def product_mode(shape: tuple[int, ...], lengths: tuple[float, ...], modes: tuple[int, ...]) -> tuple[np.ndarray, float]:
    """prod_k sin(m_k pi x_k / L_k) on the node grid and its decay rate / alpha,
    sum_k (m_k pi / L_k)^2: the exact solution with fixed zero boundaries."""
    axes = [np.linspace(0, length, n) for n, length in zip(shape, lengths, strict=True)]
    grids = np.meshgrid(*axes, indexing="ij")
    f = np.ones(shape)
    rate = 0.0
    for g, length, m in zip(grids, lengths, modes, strict=True):
        f = f * np.sin(m * math.pi * g / length)
        rate += (m * math.pi / length) ** 2
    return f, rate


def relative_l2_error(numeric: np.ndarray, exact: np.ndarray, reference: np.ndarray | None = None) -> float:
    """||numeric - exact||_2 / ||reference||_2 (reference defaults to exact)."""
    ref = exact if reference is None else reference
    return float(np.linalg.norm(numeric - exact) / np.linalg.norm(ref))
