"""Lennard-Jones forces in reduced units (sigma = epsilon = 1).

Pair potential ``U(r) = 4 [r^-12 - r^-6]``, force magnitude
``F(r) = -dU/dr = 24 [2 r^-12 - r^-6] / r``. The interaction is truncated at
``r_c`` (default 2.5) with a *force-shifted* form so that both the force and
the energy go smoothly to zero at the cutoff:

    F_fs(r) = F(r) - F(r_c)
    U_fs(r) = U(r) - U(r_c) + (r - r_c) F(r_c)

Three force routes return identical results (tested):

* :func:`forces_direct`: O(N^2) loop over all pairs, the reference;
* cell-linked lists, used to build
* Verlet neighbour lists (cutoff ``r_c + skin``), consumed by
  :func:`forces_pairs`.

Boundaries are periodic (minimum image) or open (for walled boxes).
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit


def shift_constants(rc: float) -> tuple[float, float]:
    """U(r_c) and F(r_c) for the force-shifted potential."""
    ir6 = rc**-6
    u_rc = 4.0 * (ir6 * ir6 - ir6)
    f_rc = 24.0 * (2.0 * ir6 * ir6 - ir6) / rc
    return u_rc, f_rc


def pair_energy_force(r: np.ndarray | float, rc: float = 2.5) -> tuple[np.ndarray, np.ndarray]:
    """Force-shifted U(r) and F(r) (scalar or array), zero beyond r_c."""
    r = np.asarray(r, dtype=float)
    u_rc, f_rc = shift_constants(rc)
    ir6 = r**-6
    u = 4.0 * (ir6 * ir6 - ir6) - u_rc + (r - rc) * f_rc
    f = 24.0 * (2.0 * ir6 * ir6 - ir6) / r - f_rc
    inside = r < rc
    return np.where(inside, u, 0.0), np.where(inside, f, 0.0)


@njit(cache=True, inline="always")
def _min_image(dx: float, length: float, periodic: bool) -> float:
    if periodic:
        return dx - length * np.rint(dx / length)
    return dx


@njit(cache=True)
def forces_direct(x, box, periodic, rc):
    """All-pairs O(N^2) forces. Returns (F, U, virial) with
    virial = sum_{i<j} r_ij . F_ij (r_ij = r_i - r_j, F_ij on i from j)."""
    n, d = x.shape
    f = np.zeros_like(x)
    rc2 = rc * rc
    ir6c = rc**-6
    u_rc = 4.0 * (ir6c * ir6c - ir6c)
    f_rc = 24.0 * (2.0 * ir6c * ir6c - ir6c) / rc
    u = 0.0
    w = 0.0
    dr = np.empty(d)
    for i in range(n - 1):
        for j in range(i + 1, n):
            r2 = 0.0
            for k in range(d):
                dk = _min_image(x[i, k] - x[j, k], box[k], periodic)
                dr[k] = dk
                r2 += dk * dk
            if r2 < rc2:
                r = math.sqrt(r2)
                ir2 = 1.0 / r2
                ir6 = ir2 * ir2 * ir2
                fmag = 24.0 * (2.0 * ir6 * ir6 - ir6) / r - f_rc
                u += 4.0 * (ir6 * ir6 - ir6) - u_rc + (r - rc) * f_rc
                fr = fmag / r
                for k in range(d):
                    fk = fr * dr[k]
                    f[i, k] += fk
                    f[j, k] -= fk
                w += fmag * r
    return f, u, w


@njit(cache=True)
def forces_pairs(x, box, periodic, rc, pairs):
    """Forces from a precomputed pair list ``pairs`` of shape (P, 2)."""
    n, d = x.shape
    f = np.zeros_like(x)
    rc2 = rc * rc
    ir6c = rc**-6
    u_rc = 4.0 * (ir6c * ir6c - ir6c)
    f_rc = 24.0 * (2.0 * ir6c * ir6c - ir6c) / rc
    u = 0.0
    w = 0.0
    dr = np.empty(d)
    for p in range(pairs.shape[0]):
        i = pairs[p, 0]
        j = pairs[p, 1]
        r2 = 0.0
        for k in range(d):
            dk = _min_image(x[i, k] - x[j, k], box[k], periodic)
            dr[k] = dk
            r2 += dk * dk
        if r2 < rc2:
            r = math.sqrt(r2)
            ir2 = 1.0 / r2
            ir6 = ir2 * ir2 * ir2
            fmag = 24.0 * (2.0 * ir6 * ir6 - ir6) / r - f_rc
            u += 4.0 * (ir6 * ir6 - ir6) - u_rc + (r - rc) * f_rc
            fr = fmag / r
            for k in range(d):
                fk = fr * dr[k]
                f[i, k] += fk
                f[j, k] -= fk
            w += fmag * r
    return f, u, w


@njit(cache=True)
def _cell_coords(x, box, ncell, periodic):
    n, d = x.shape
    cc = np.empty((n, d), dtype=np.int64)
    for i in range(n):
        for k in range(d):
            xi = x[i, k]
            if periodic:
                xi = xi - box[k] * math.floor(xi / box[k])
            c = int(xi / box[k] * ncell[k])
            if c < 0:
                c = 0
            elif c >= ncell[k]:
                c = ncell[k] - 1
            cc[i, k] = c
    return cc


@njit(cache=True)
def _flat(c, ncell):
    idx = 0
    for k in range(c.shape[0]):
        idx = idx * ncell[k] + c[k]
    return idx


@njit(cache=True)
def build_cells(x, box, ncell, periodic):
    """Cell-linked list: (head, next, cell_coords). ``head[c]`` is the first
    particle in cell c, ``nxt[i]`` the next particle after i (-1 ends)."""
    n, d = x.shape
    total = 1
    for k in range(d):
        total *= ncell[k]
    head = -np.ones(total, dtype=np.int64)
    nxt = -np.ones(n, dtype=np.int64)
    cc = _cell_coords(x, box, ncell, periodic)
    for i in range(n):
        c = _flat(cc[i], ncell)
        nxt[i] = head[c]
        head[c] = i
    return head, nxt, cc


@njit(cache=True)
def _neighbour_offsets(d):
    m = 3**d
    off = np.empty((m, d), dtype=np.int64)
    for a in range(m):
        t = a
        for k in range(d):
            off[a, k] = t % 3 - 1
            t //= 3
    return off


@njit(cache=True)
def _pairs_from_cells(x, box, periodic, rlist, ncell, count_only, out):
    n, d = x.shape
    head, nxt, cc = build_cells(x, box, ncell, periodic)
    off = _neighbour_offsets(d)
    rl2 = rlist * rlist
    nb = np.empty(d, dtype=np.int64)
    p = 0
    for i in range(n):
        for a in range(off.shape[0]):
            ok = True
            for k in range(d):
                c = cc[i, k] + off[a, k]
                if periodic:
                    c = c % ncell[k]
                elif c < 0 or c >= ncell[k]:
                    ok = False
                nb[k] = c
            if not ok:
                continue
            j = head[_flat(nb, ncell)]
            while j != -1:
                if j > i:
                    r2 = 0.0
                    for k in range(d):
                        dk = _min_image(x[i, k] - x[j, k], box[k], periodic)
                        r2 += dk * dk
                    if r2 < rl2:
                        if not count_only:
                            out[p, 0] = i
                            out[p, 1] = j
                        p += 1
                j = nxt[j]
    return p


@njit(cache=True)
def _pairs_all(x, box, periodic, rlist, count_only, out):
    n, d = x.shape
    rl2 = rlist * rlist
    p = 0
    for i in range(n - 1):
        for j in range(i + 1, n):
            r2 = 0.0
            for k in range(d):
                dk = _min_image(x[i, k] - x[j, k], box[k], periodic)
                r2 += dk * dk
            if r2 < rl2:
                if not count_only:
                    out[p, 0] = i
                    out[p, 1] = j
                p += 1
    return p


def cell_grid(box: np.ndarray, rlist: float, periodic: bool) -> np.ndarray | None:
    """Number of cells per dimension (cell side >= rlist), or None when a
    periodic box is too small for 3 cells per side (fall back to all pairs)."""
    ncell = np.maximum(np.floor(np.asarray(box) / rlist).astype(np.int64), 1)
    if periodic and np.any(ncell < 3):
        return None
    return ncell


def neighbour_pairs(x: np.ndarray, box: np.ndarray, periodic: bool, rlist: float, use_cells: bool = True) -> np.ndarray:
    """Verlet pair list: all pairs i < j closer than ``rlist`` (shape (P, 2))."""
    box = np.asarray(box, dtype=float)
    dummy = np.empty((0, 2), dtype=np.int64)
    ncell = cell_grid(box, rlist, periodic) if use_cells else None
    if ncell is None:
        npair = _pairs_all(x, box, periodic, rlist, True, dummy)
        out = np.empty((npair, 2), dtype=np.int64)
        _pairs_all(x, box, periodic, rlist, False, out)
    else:
        npair = _pairs_from_cells(x, box, periodic, rlist, ncell, True, dummy)
        out = np.empty((npair, 2), dtype=np.int64)
        _pairs_from_cells(x, box, periodic, rlist, ncell, False, out)
    return out
