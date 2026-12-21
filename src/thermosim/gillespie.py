"""Gillespie stochastic simulation algorithm (direct method).

For a network with propensities a_i(x) and stoichiometry vectors nu_i:

1. a_0 = sum_i a_i(x); stop if a_0 = 0;
2. waiting time tau = -ln(u_1) / a_0, with u_1 ~ U(0, 1];
3. choose reaction i with probability a_i / a_0;
4. x <- x + nu_i, t <- t + tau.

Propensities follow mass action: a zeroth-order reaction has rate k, a
first-order reaction ``k x_A``, a homodimerisation ``k x_A (x_A - 1) / 2`` (generally ``/ c!``),
a heterodimerisation ``k x_A x_B``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from thermosim.core import make_rng


@dataclass(frozen=True)
class Reaction:
    """``reactants`` and ``products`` map species index -> stoichiometric count."""

    rate: float
    reactants: dict[int, int]
    products: dict[int, int]

    def propensity(self, x: np.ndarray) -> float:
        a = self.rate
        for sp, cnt in self.reactants.items():
            xs = x[sp]
            for c in range(cnt):
                a *= max(xs - c, 0)
            a /= math.factorial(cnt)
        return float(a)


def stoichiometry(reactions: list[Reaction], n_species: int) -> np.ndarray:
    nu = np.zeros((len(reactions), n_species), dtype=np.int64)
    for r, rx in enumerate(reactions):
        for sp, c in rx.reactants.items():
            nu[r, sp] -= c
        for sp, c in rx.products.items():
            nu[r, sp] += c
    return nu


def ssa(reactions: list[Reaction], x0, t_end: float, seed: int | None = 0, max_events: int = 10_000_000):
    """Exact SSA trajectory. Returns (event times, states) including t = 0."""
    rng = make_rng(seed)
    x = np.array(x0, dtype=np.int64)
    nu = stoichiometry(reactions, x.size)
    times, states = [0.0], [x.copy()]
    t = 0.0
    for _ in range(max_events):
        a = np.array([r.propensity(x) for r in reactions])
        a0 = a.sum()
        if a0 <= 0.0:
            break
        tau = -np.log(1.0 - rng.random()) / a0
        if t + tau > t_end:
            break
        t += tau
        i = int(np.searchsorted(np.cumsum(a), rng.random() * a0, side="right"))
        x = x + nu[min(i, len(reactions) - 1)]
        times.append(t)
        states.append(x.copy())
    return np.array(times), np.array(states)


def time_average_distribution(times: np.ndarray, states: np.ndarray, t_end: float, species: int = 0, t_start: float = 0.0):
    """Time-weighted histogram of one species' copy number over [t_start, t_end]."""
    t_next = np.append(times[1:], t_end)
    w = np.clip(t_next, t_start, t_end) - np.clip(times, t_start, t_end)
    vals = states[:, species]
    counts = np.bincount(vals, weights=w, minlength=int(vals.max()) + 1)
    return np.arange(counts.size), counts / counts.sum()


def birth_death(k_birth: float, k_death: float) -> list[Reaction]:
    """0 -> X at rate k_birth, X -> 0 at rate k_death x. Stationary law: Poisson(k_birth/k_death)."""
    return [Reaction(k_birth, {}, {0: 1}), Reaction(k_death, {0: 1}, {})]
