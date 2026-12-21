"""Physical constants and unit systems.

Two systems are used:

* SI, for physical benchmarks (heat equation in metres, kelvin, seconds).
* Reduced Lennard-Jones units for molecular dynamics: length ``sigma``,
  energy ``epsilon``, mass ``m``, time ``sigma*sqrt(m/epsilon)`` and
  temperature ``epsilon/k_B``. In reduced units ``k_B = 1``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

#: Boltzmann constant, exact SI value (J/K).
K_B = 1.380649e-23
#: Avogadro constant, exact SI value (1/mol).
N_A = 6.02214076e23
#: Onsager critical temperature of the infinite square-lattice Ising model,
#: in units of J/k_B: 2 / ln(1 + sqrt(2)).
ISING_TC = 2.0 / math.log(1.0 + math.sqrt(2.0))


@dataclass(frozen=True)
class LJUnits:
    """Conversion between reduced Lennard-Jones units and SI.

    The defaults are the common argon parameters (sigma = 3.405 Angstrom,
    epsilon/k_B = 119.8 K, m = 39.948 u).
    """

    sigma: float = 3.405e-10  # m
    epsilon: float = 119.8 * K_B  # J
    mass: float = 39.948 * 1.66053906660e-27  # kg

    @property
    def time(self) -> float:
        """Reduced time unit sigma*sqrt(m/epsilon), in seconds."""
        return self.sigma * math.sqrt(self.mass / self.epsilon)

    @property
    def temperature(self) -> float:
        """Reduced temperature unit epsilon/k_B, in kelvin."""
        return self.epsilon / K_B

    def to_si(self, value: float, quantity: str) -> float:
        """Convert a reduced quantity to SI. ``quantity`` is one of
        length, energy, time, temperature, mass, pressure_2d, pressure_3d."""
        factors = {
            "length": self.sigma,
            "energy": self.epsilon,
            "time": self.time,
            "temperature": self.temperature,
            "mass": self.mass,
            "pressure_2d": self.epsilon / self.sigma**2,
            "pressure_3d": self.epsilon / self.sigma**3,
        }
        if quantity not in factors:
            raise ValueError(f"unknown quantity {quantity!r}")
        return value * factors[quantity]
