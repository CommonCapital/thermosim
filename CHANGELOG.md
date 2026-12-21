# Changelog

All notable changes are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-12-21

### Added
- 3-D (default) and 2-D ideal-gas free expansion with reflecting walls, wall-impulse pressure and coarse-grained spatial entropy on M = 2, 16, 64 equal-volume bins.
- Entropy tools: Shannon histogram entropy, log-gamma multiplicities, ideal-gas entropy change, finite-N expected values.
- Lennard-Jones molecular dynamics in 3-D (FCC start) and 2-D: force-shifted cutoff, velocity Verlet, direct O(N^2), cell-list and Verlet-neighbour-list force routes (identical to 1e-16), specular walls, virial pressure, g(r), MSD.
- Nose-Hoover NVT thermostat with a time-reversible Trotter splitting and a conserved extended energy.
- Explicit heat-equation solver in 1-D, 2-D and 3-D with fixed and insulated boundaries and stability checks.
- Metropolis Ising model on square (2-D) and simple-cubic (3-D) lattices, with blocked-jackknife errors, Binder cumulants and exact Onsager references.
- Overdamped Brownian motion and a Gillespie stochastic simulation algorithm.
- Research study on the emergence of irreversibility (ideal vs Lennard-Jones gas, coarse-graining, velocity reversal).
- YAML experiment configs, `thermosim` CLI (`run`, `validate`, `report`, `list`, `app`), NPZ/HDF5 results with provenance metadata.
- Streamlit dashboard with rotatable 3-D views, animated particles, 3-D isosurfaces and 3-D spin lattices.
