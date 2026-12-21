# thermosim

**A 3-D simulation engine that connects microscopic dynamics to thermodynamic observables.**

[![CI](https://github.com/CommonCapital/Thermodynamics-Simulator/actions/workflows/ci.yml/badge.svg)](https://github.com/CommonCapital/Thermodynamics-Simulator/actions/workflows/ci.yml)
![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)

![256 Lennard-Jones atoms melting in 3-D, with energies and g(r)](docs/images/hero_md.png)

thermosim simulates gases, liquids, heat flow and magnets from their microscopic rules, then measures temperature, pressure, entropy, heat capacity and diffusion from the simulated particles. Every engine is checked against an exact or published answer, and every figure below is regenerated from a YAML file by one command.

All particle simulations run in **three dimensions** by default (2-D is kept as an option):

| Engine | What it simulates | Checked against |
|---|---|---|
| Ideal gas | Free expansion of a gas into vacuum in a walled 3-D box | Binomial occupancy, $PV = Nk_BT$, $\Delta S = Nk_B\ln 2$ |
| Molecular dynamics | Lennard-Jones atoms (FCC start, melting liquid), NVE and Nose-Hoover NVT | Energy conservation, $O(\Delta t^2)$ error, canonical temperature distribution |
| Heat equation | Rod (1-D), plate (2-D) and block (3-D) | Exact Fourier-mode decay, second-order convergence, stability limit |
| Ising model | Square (2-D) and simple-cubic (3-D) lattices | Onsager's exact solution; 3-D $T_c = 4.5115$, universal Binder cumulant |
| Brownian motion | Overdamped random walkers in 3-D | $\langle r^2 \rangle = 2dDt$ |
| Gillespie | Stochastic birth-death reactions | Poisson stationary law |
| Research study | Emergence of irreversibility: ideal vs interacting gas, coarse-graining, velocity reversal | Exact reversibility of the integrators |


## The dashboard

`thermosim app` runs every solver live in the browser. All 3-D views can be rotated, zoomed and animated.

<table>
<tr>
<td width="50%"><img src="docs/images/app_gas.png" alt="Dashboard: 3-D ideal gas expanding, with entropy curves"><br><b>Ideal gas.</b> 500 particles fill a 20 × 10 × 10 box after the partition is removed. Blue particles started on the left. The coarse-grained entropy rises to ln M for three bin grids, and the measured wall pressure is 1.011 × NkT/V.</td>
<td width="50%"><img src="docs/images/app_md.png" alt="Dashboard: 256 Lennard-Jones atoms melting from an FCC lattice"><br><b>Molecular dynamics.</b> 256 Lennard-Jones atoms start on an FCC lattice and melt. Total energy (black) stays flat to 7 × 10⁻⁵ while kinetic and potential energy exchange; g(r) shows the liquid's shell structure.</td>
</tr>
<tr>
<td><img src="docs/images/app_heat.png" alt="Dashboard: 3-D heat-equation isosurfaces of two hot spots"><br><b>Heat equation in 3-D.</b> Two hot spots in a 1 m block whose faces are held at 300 K, drawn as nested isosurfaces plus a mid-plane slice. Drag the time slider to watch them spread and fade.</td>
<td><img src="docs/images/app_ising.png" alt="Dashboard: 3-D Ising lattice at the critical temperature"><br><b>3-D Ising model at T<sub>c</sub>.</b> A 16³ lattice at T = 4.51; the minority spins are drawn as cubes so the critical domains show. Below it is the saved temperature scan for L = 8, 12, 16.</td>
</tr>
</table>

## Results

Every number below was measured by `thermosim validate` on an Apple M1 laptop (8 GB). The full matrix takes about 15 minutes and **all 33 checks pass**. The complete table, with thresholds, is in [reports/benchmarks.md](reports/benchmarks.md). Each subsection's maths is in [The mathematics](#the-mathematics).

### 1. Free expansion of an ideal gas (3-D)

![Free expansion snapshots](docs/images/gas_snapshots.png)

2000 particles start in the left half of a $20 \times 10 \times 10$ box. Once the partition is gone they spread through the whole volume.

![Entropy rise for three coarse-graining grids](docs/images/gas_entropy.png)

| Quantity ($N = 2000$, 340 equilibrium samples) | Measured | Exact |
|---|---|---|
| Mean left-half occupancy | 998.9 (95 % CI 996.4 – 1001.5) | 1000 |
| Variance of left-half occupancy | 508.6 (CI 440 – 595) | 500 |
| Wall pressure (impulse counting) | 1.0097 ± 0.0037 | $NkT/V$ = 1.0088 |
| $N\,\Delta H$ for $M = 2$ | 1385.8 | $N\ln 2$ = 1386.3 |
| Equilibrium $H$, $M = 64$ ($4\times4\times4$ bins) | 4.14297 | finite-$N$ expectation 4.14308 ($\ln 64$ = 4.15888) |

The histogram entropy sits below $\ln M$ by the amount finite-$N$ theory predicts. With $N = 100$ and $M = 64$ the gap is 9 %, which is a bias of the estimator and not missing physics. Pressure agrees with $NkT/V$ to within 0.5 % for $N = 100$, 500 and 2000.

![Binomial occupancy](docs/images/gas_occupancy.png)

### 2. Lennard-Jones molecular dynamics (3-D)

![FCC start and radial distribution](docs/images/md_structure.png)

![Energy conservation and time-step order](docs/images/md_energy.png)

| Check ($N = 256$, $\rho = 0.6$, $T_0 = 1$, 10 000 steps) | Measured |
|---|---|
| Max relative energy deviation, $\Delta t = 0.001 / 0.002 / 0.004$ | $1.7\times10^{-5}$ / $7.3\times10^{-5}$ / $2.8\times10^{-4}$ |
| Fitted order of energy error in $\Delta t$ | **2.01** (velocity Verlet is second order) |
| Neighbour-list vs direct $O(N^2)$ forces | identical (max relative difference 0) |
| Speed (steps/s): direct, cell list, Verlet list | 3108, 818, **5190** |

The FCC crystal melts within about one time unit. The temperature settles at $T \approx 0.88$ because kinetic energy turns into potential energy as the lattice breaks up.

### 3. Nose-Hoover thermostat

![Thermostat coupling and temperature distributions](docs/images/md_thermostat.png)

| Coupling $\tau$ | Mean $T$ | Std of $T$ (canonical 0.0511) | KS distance to $\Gamma(f/2, 2T/f)$ | Extended-energy drift |
|---|---|---|---|---|
| 0.1 | 0.99987 ± 0.0010 | **0.0517** | **0.010** | $1.1\times10^{-4}$ |
| 0.5 | 0.9990 ± 0.0045 | 0.0956 | 0.124 | $5.3\times10^{-5}$ |
| 2.0 | 0.998 ± 0.021 | 0.219 | 0.391 | $8.5\times10^{-5}$ |
| NVE (no thermostat) | 0.885 | 0.0249 | — | — |

**Finding.** Every coupling gives the right *mean* temperature, but only strong coupling ($\tau = 0.1$) gives the canonical *distribution*. Weaker coupling produces slow, large temperature oscillations: the single Nose-Hoover thermostat has not mixed within the run. This is why the right-hand panel compares whole distributions.

### 4. Heat equation (1-D, 3-D)

![Rod against the exact solution, convergence and instability](docs/images/heat_rod.png)

![3-D block: a hot spot diffusing](docs/images/heat_block3d.png)

| Check | Measured |
|---|---|
| Rod, relative $L^2$ error at $t = 1$ s | $1.1\times10^{-5}$ |
| Rod, spatial order of accuracy | 1.91 (expected 2) |
| Insulated rod, change in total heat | $3.7\times10^{-16}$ (machine precision) |
| 3-D block, product mode $(1,2,1)$, relative $L^2$ error | $5.5\times10^{-4}$ |
| 3-D block, spatial order of accuracy | 1.93 (expected 2) |
| Rod with $r = 0.6 > 1/2$ | diverges to $3\times10^{54}$ K, as the stability limit predicts |

### 5. Ising model: 2-D against Onsager, 3-D against the literature

![2-D Ising observables](docs/images/ising_observables.png)

![2-D Ising lattices](docs/images/ising_lattices.png)

| 2-D square lattice ($L$ = 16, 32, 64) | Measured | Exact |
|---|---|---|
| Binder crossing, $L$ = 32/64 | 2.2566 | $T_c$ = 2.2692 (0.56 % off) |
| $\chi$-peak extrapolation $L^{-1/\nu}$ | 2.260 | 2.2692 (0.40 % off) |
| $\langle\lvert m\rvert\rangle$ for $T \le 2$, $L = 64$ | max deviation $1.9\times10^{-4}$ | Yang |
| Energy away from $T_c$, $L = 64$ | within 2.2 standard errors | Onsager |

![3-D Ising lattices and Binder crossing](docs/images/ising3d_lattices.png)

![3-D Ising observables](docs/images/ising3d_observables.png)

| 3-D simple-cubic lattice ($L$ = 8, 12, 16) | Measured | Reference |
|---|---|---|
| Binder crossing, $L$ = 12/16 | **4.5143** | $T_c$ = 4.5115 (0.06 % off) |
| $\chi$-peak extrapolation | 4.465 | 4.5115 (1.0 % off; small lattices) |
| $U_4(T_c)$ at $L = 16$ | 0.4769 | 0.4655 |

### 6. Brownian motion and Gillespie

<p>
<img src="docs/images/brownian.png" width="49%" alt="3-D Brownian paths and MSD">
<img src="docs/images/gillespie.png" width="49%" alt="Gillespie birth-death against Poisson">
</p>

- Brownian, 3-D: $D_\mathrm{fit} = 0.0993 \pm 0.0020$ against the input $D = 0.1$ (0.37 bootstrap standard deviations off; 0.7 % relative error).
- Gillespie birth-death: mean 10.04 and variance 9.91 against Poisson(10); total-variation distance 0.010 over 100 547 events.

### 7. Research study: how does irreversibility emerge?

**Question.** Newton's equations run equally well backwards, yet a gas never un-mixes. The study measures, in 3-D, how the apparent arrow of time depends on particle number, coarse-graining, interactions and the precision of the microscopic state.

**Setup.** $N$ = 100, 400 and 1600 particles start in the left half of a $2L \times L \times L$ box ($\rho_0 = 0.3$, $T_0 = 1.5$). The same start is run as an ideal gas and as a Lennard-Jones gas at equal total energy, with 5 seeds each. Entropy is coarse-grained on $M$ = 2, 16 and 64 bins.

![Single-run entropy curves](docs/images/irrev_entropy.png)

![Decreases, fluctuations and velocity reversal](docs/images/irrev_analysis.png)

Findings, all measured:

1. **The arrow depends on how often you look.** Sampled every 0.2 time units during the approach, up to 15 % of entropy steps go *down* ($M = 16$). Sampled every 2 time units, none do, for every $N$ and both gases. Monotonic entropy increase is a property of coarse observation.
2. **At equilibrium, decreases are normal.** Between 23 % and 55 % of record-to-record steps decrease, depending on $N$, $M$ and sampling. Entropy fluctuates around its maximum; it does not sit there.
3. **Fluctuations shrink with $N$ for the ideal gas, not for the interacting gas.** For the ideal gas with $M = 64$ the standard deviation of $H/\ln M$ falls from 0.0148 to 0.0014 as $N$ goes from 100 to 1600, close to the independent-particle prediction. The Lennard-Jones gas stays at 0.004–0.018, with a mean below the uniform value (0.980 against 0.9995 for $M = 2$, $N = 1600$). Attraction makes the gas cluster, so it does not spread uniformly at this energy.
4. **Reversibility is exact; predictability is not.** Reversing every velocity returns the ideal gas to its start to $2\times10^{-15}$ mean spacings, and a perturbation $\delta$ stays at about $1.1\,\delta$ (no amplification). The Lennard-Jones gas is chaotic. A $10^{-10}$ nudge grows to 1 mean spacing by half a box-crossing time, and even pure round-off ($\delta = 0$) reaches 2.4 spacings after one crossing time. So irreversibility needs both coarse-graining and chaotic dynamics, which amplifies unobservable microscopic detail.

These results are a numerical illustration of known statistical mechanics (Boltzmann, Loschmidt, Lyapunov instability), not a claim of new physics.


## The mathematics

Units: SI for the heat equation; reduced Lennard-Jones units for molecular dynamics (length $\sigma$, energy $\varepsilon$, mass $m$, time $\sigma\sqrt{m/\varepsilon}$, temperature $\varepsilon/k_B$, so $k_B = 1$); $J = k_B = 1$ for the Ising model. `thermosim.core.units.LJUnits` converts reduced values to SI (argon by default: $\sigma\sqrt{m/\varepsilon} = 2.15$ ps).

### State variables and the first law

```math
PV = Nk_BT, \qquad \Delta U = Q - W
```

$W$ is the work done by the system. The kinetic temperature removes the centre-of-mass motion:

```math
T = \frac{2K}{f\,k_B}, \qquad f = d(N-1)
```

### Ideal gas in a walled box

Particles move ballistically, $\mathbf r \leftarrow \mathbf r + \mathbf v\,\Delta t$. A particle that overshoots a wall is mirrored back and its normal velocity flips. Every bounce delivers the impulse $2m|v_n|$, so the wall pressure is

```math
P_\mathrm{wall} = \frac{1}{A_\mathrm{walls}\,t}\sum_\mathrm{bounces} 2m|v_n|, \qquad A_\mathrm{walls} = 2(L_xL_y + L_yL_z + L_zL_x),
```

and it is compared with $P = Nk_BT/V$. Velocity components are drawn from a normal distribution with variance $k_BT/m$.

### Entropy: three different quantities

Boltzmann and Gibbs entropy:

```math
S = k_B\ln\Omega, \qquad S = -k_B\sum_i p_i\ln p_i
```

1. **Coarse-grained spatial entropy** of one configuration on $M$ equal-volume bins ($M = 2$: left/right halves; $M = 16$: $4\times2\times2$; $M = 64$: $4\times4\times4$):

```math
H = -\sum_{i=1}^{M} p_i\ln p_i, \qquad p_i = \frac{n_i}{N}, \qquad 0 \le \frac{H}{\ln M} \le 1
```

   It is a statistic, not the Gibbs entropy. It fluctuates, and for finite $N$ it is biased below $\ln M$ by about $(M-1)/(2N)$ (Miller-Madow), so measured values are compared with the exact expectation for $N$ uniform particles.

2. **Two-chamber multiplicity**, computed with log-gamma to avoid overflow:

```math
\ln\Omega(n) = \ln\Gamma(N+1) - \ln\Gamma(n+1) - \ln\Gamma(N-n+1)
```

3. **Thermodynamic entropy change** of the free expansion:

```math
\Delta S = Nk_B\ln\frac{V_f}{V_i} = Nk_B\ln 2
```

At equilibrium the left-half occupancy is binomial, with mean $N/2$ and variance $N/4$. The fine-grained Hamiltonian entropy is conserved; only coarse-grained entropy can grow, and it need not grow monotonically.

### Lennard-Jones molecular dynamics

```math
m_i\frac{d^2\mathbf r_i}{dt^2} = \mathbf F_i = -\nabla_i U, \qquad U(r) = 4\varepsilon\left[\left(\frac{\sigma}{r}\right)^{12} - \left(\frac{\sigma}{r}\right)^{6}\right]
```

The pair force on $i$ from $j$, with $\mathbf r = \mathbf r_i - \mathbf r_j$, is

```math
\mathbf F_{ij} = \frac{24\varepsilon}{r^2}\left[2\left(\frac{\sigma}{r}\right)^{12} - \left(\frac{\sigma}{r}\right)^{6}\right]\mathbf r, \qquad \mathbf F_{ji} = -\mathbf F_{ij}
```

**Force-shifted cutoff** at $r_c = 2.5\sigma$, so force and energy are both continuous at the cutoff:

```math
F_\mathrm{fs}(r) = F(r) - F(r_c), \qquad U_\mathrm{fs}(r) = U(r) - U(r_c) + (r - r_c)\,F(r_c)
```

Periodic boxes use the minimum image $\Delta x \leftarrow \Delta x - L\,\mathrm{round}(\Delta x/L)$; walled boxes use specular reflection.

**Velocity Verlet**:

```math
\mathbf r \leftarrow \mathbf r + \mathbf v\Delta t + \tfrac12\mathbf a\Delta t^2, \qquad \mathbf a_\mathrm{new} = \mathbf F(\mathbf r)/m, \qquad \mathbf v \leftarrow \mathbf v + \tfrac12(\mathbf a + \mathbf a_\mathrm{new})\Delta t
```

**Neighbour search**: direct $O(N^2)$ pairs (reference), cell-linked lists (cell side $\ge r_c$), and Verlet lists with cutoff $r_c + 0.3\sigma$, rebuilt when any particle has moved more than half the skin.

**Virial pressure** for periodic systems:

```math
P = \frac{1}{V}\left(Nk_BT + \frac{1}{d}\sum_{i<j}\mathbf r_{ij}\cdot\mathbf F_{ij}\right)
```

### Nose-Hoover thermostat (NVT)

```math
\frac{d\mathbf v}{dt} = \frac{\mathbf F}{m} - \zeta\mathbf v, \qquad \frac{d\zeta}{dt} = \frac{2K - f k_BT}{Q}, \qquad Q = f k_BT\tau^2
```

It is integrated with the time-reversible splitting $e^{L_\mathrm{NH}\Delta t/2}\,e^{L_\mathrm{VV}\Delta t}\,e^{L_\mathrm{NH}\Delta t/2}$. The extended energy below is conserved and is used as the integrator check:

```math
H' = K + U + \tfrac12 Q\zeta^2 + f k_BT\,\xi, \qquad \frac{d\xi}{dt} = \zeta
```

In the canonical ensemble the kinetic temperature follows a gamma law, $T_\mathrm{kin} \sim \Gamma(f/2,\ 2T/f)$, with standard deviation $T\sqrt{2/f}$. That whole distribution is compared, not just its mean.

### Heat equation

```math
\frac{\partial T}{\partial t} = \alpha\nabla^2 T
```

Explicit FTCS update in 1-D, written to a separate buffer:

```math
T_j^{n+1} = T_j^n + r\left(T_{j+1}^n - 2T_j^n + T_{j-1}^n\right), \qquad r = \frac{\alpha\Delta t}{\Delta x^2} \le \frac12
```

In $d$ dimensions the $(2d+1)$-point Laplacian (seven-point in 3-D) is stable for

```math
\alpha\Delta t\left(\frac{1}{\Delta x^2} + \frac{1}{\Delta y^2} + \frac{1}{\Delta z^2}\right) \le \frac12
```

Fixed boundaries hold the edge temperature. Insulated boundaries use mirror ghost nodes ($T_{-1} = T_1$), which conserve the trapezoid-weighted total heat exactly. Exact solution with fixed ends:

```math
T(\mathbf x, t) = T_0 + A\prod_{k}\sin\left(\frac{m_k\pi x_k}{L_k}\right)\exp\left[-\alpha t\sum_k\left(\frac{m_k\pi}{L_k}\right)^2\right]
```

### Brownian motion

```math
\Delta\mathbf r = \sqrt{2D\Delta t}\,\boldsymbol\xi, \qquad \boldsymbol\xi \sim \mathcal N(0, I_d), \qquad \left\langle|\mathbf r(t) - \mathbf r(0)|^2\right\rangle = 2dDt
```

### Ising model and Metropolis Monte Carlo

```math
H = -J\sum_{\langle ij\rangle}s_is_j - h\sum_i s_i, \qquad s_i = \pm 1
```

On a square (4 neighbours) or simple-cubic (6 neighbours) periodic lattice. Pick a random site and flip it with probability

```math
p = \min\left(1,\ e^{-\Delta E/k_BT}\right), \qquad \Delta E = 2s_i\left(J\sum_\mathrm{nn}s_j + h\right)
```

One sweep is $N = L^d$ attempts. Observables, with errors from a blocked jackknife:

```math
C = \frac{N\left(\langle e^2\rangle - \langle e\rangle^2\right)}{T^2}, \qquad \chi = \frac{N\left(\langle m^2\rangle - \langle|m|\rangle^2\right)}{T}, \qquad U_4 = 1 - \frac{\langle m^4\rangle}{3\langle m^2\rangle^2}
```

Exact 2-D references (Onsager, Yang):

```math
T_c = \frac{2}{\ln(1 + \sqrt2)} = 2.2692, \qquad m_0 = \left(1 - \sinh^{-4}\frac{2}{T}\right)^{1/8}
```

```math
u = -\coth\frac{2}{T}\left[1 + \frac{2}{\pi}\left(2\tanh^2\frac{2}{T} - 1\right)K(k)\right], \qquad k = \frac{2\sinh(2/T)}{\cosh^2(2/T)}
```

The 3-D model has no exact solution. The reference is $T_c = 4.511523$ (Ferrenberg, Xu and Landau, 2018) and the universal Binder cumulant at $T_c$ on periodic cubes, $U_4^\ast \approx 0.4655$. Finite-size peaks shift as $T_\mathrm{peak}(L) - T_c \propto L^{-1/\nu}$, with $\nu = 1$ (2-D) or $0.630$ (3-D).

### Gillespie stochastic simulation

```math
\tau = -\frac{\ln u_1}{a_0}, \qquad a_0 = \sum_i a_i(\mathbf x), \qquad \text{reaction } i \text{ chosen with probability } \frac{a_i}{a_0}
```

The birth-death process $\varnothing \to X$ (rate $k_b$), $X \to \varnothing$ (rate $k_d x$) has the stationary law $\mathrm{Poisson}(k_b/k_d)$.

### Statistics

Time series from MD and Monte Carlo are correlated. Standard errors use the integrated autocorrelation time

```math
\tau_\mathrm{int} = 1 + 2\sum_{t=1}^{W}\rho(t), \qquad N_\mathrm{eff} = \frac{N}{\tau_\mathrm{int}}
```

with Sokal's automatic window $W \ge 5\tau_\mathrm{int}$. Nonlinear estimators (heat capacity, susceptibility, Binder cumulant) use a blocked jackknife. Confidence intervals use Student's $t$ with $N_\mathrm{eff} - 1$ degrees of freedom.

## Install

```bash
git clone https://github.com/CommonCapital/Thermodynamics-Simulator.git
cd Thermodynamics-Simulator
python -m venv .venv && source .venv/bin/activate
pip install -e ".[app]"          # add ",dev" for tests and linting
```

Python 3.10 or newer. Dependencies: numpy, scipy, matplotlib, numba, h5py, pyyaml; the dashboard adds streamlit, plotly and pandas. The first run compiles the Numba kernels (a few seconds) and caches them.

## Use

```bash
thermosim list                                  # bundled experiments
thermosim run configs/free_gas.yaml             # one experiment -> results/free_gas/
python -m experiments.run configs/lj_nve.yaml   # same thing, as written in the specification
thermosim run configs/ising_scan_3d.yaml --format h5
thermosim validate --report reports/benchmarks.md   # whole benchmark matrix (about 15 min on a laptop)
thermosim validate --quick                      # fast smoke version (about 30 s)
thermosim app                                   # dashboard on http://localhost:8520
```

Each run writes `results/<name>/` with `data.npz` (or `data.h5`), `summary.json`, `summary.csv`, `metadata.json` (full config, seed, package versions, CPU, timestamp) and `figures/*.png`. Every figure in this README is one of those files.

From Python:

```python
from thermosim import gas, ising
from thermosim.md import make_lj_system

s = make_lj_system(n=256, density=0.6, temperature=1.0)   # 3-D, FCC start
out = s.run(dt=0.002, n_steps=10_000)
print(out["total"][-1] - out["total"][0])                 # energy drift

r = gas.free_expansion(gas.initial_state(2000), n_steps=6000)
print(r.pressure / r.pressure_ideal)                      # about 1

obs = ising.observables(ising.simulate(16, 4.0, 20_000, 5_000, dim=3))
```

### An experiment file

```yaml
experiment: lj_nve        # which engine
name: lj_nve              # output folder
seed: 1
n_particles: 256
density: 0.6
temperature: 1.0
dim: 3                    # 2 for the planar variant
method: verlet            # direct | cells | verlet
n_steps: 10000
timesteps: [0.001, 0.002, 0.004]
quick:                    # overrides for --quick
  n_steps: 1000
```

## Dashboard

`thermosim app` opens a Streamlit dashboard with one section per engine. Every section runs the real solvers live at capped sizes:

- **Ideal gas**: rotatable 3-D box with a play button and time slider, $H(t)/\ln M$ for three bin grids, measured pressure against $Nk_BT/V$.
- **Molecular dynamics**: an FCC crystal melting in 3-D (animated), energies, $g(r)$, optional Nose-Hoover thermostat.
- **Heat equation**: the 1-D benchmark against the exact solution (try $r > 1/2$ to watch it blow up), and a 3-D block with nested isosurfaces and a mid-plane slice.
- **Ising model**: 3-D cubic or 2-D square lattice; the 3-D view draws minority spins as cubes so domains are visible inside the lattice.
- **Brownian & Gillespie**: 3-D random walks, MSD against $2dDt$, SSA against Poisson.
- **Irreversibility**: reverse every velocity and watch whether the 3-D gas returns.
- **Benchmarks**: the pass/fail table from the last `thermosim validate`.

Drag a 3-D view to rotate it, scroll to zoom, double-click to reset.

## Tests

```bash
pytest                                     # 81 unit and Streamlit AppTest tests
pytest -m e2e --browser-channel chrome     # 5 Playwright tests in a real browser
thermosim validate --quick                 # benchmark matrix, smoke size
```

The unit tests cover exact cases (two-body forces, $2\times2$ Ising partition function, Stirling limits, ground states), equivalence of the three force routes in 2-D and 3-D with periodic and open boundaries, and convergence orders. The AppTests drive every dashboard section and widget. The Playwright tests open the app in Chrome, check that the 3-D canvas renders, press Play and confirm that the animation advances.

## Repository layout

```
src/thermosim/
  core/            units, statistics (autocorrelation, jackknife), RNG, result I/O
  entropy.py       histogram entropy, multiplicities, binomial equilibrium
  gas.py           ideal-gas free expansion (3-D / 2-D)
  md/              Lennard-Jones forces (Numba), neighbour lists, Verlet, Nose-Hoover, g(r), MSD
  heat.py          FTCS heat equation in 1-D, 2-D, 3-D
  brownian.py      overdamped Brownian motion
  ising.py         Metropolis Ising (square and simple-cubic), Onsager references
  gillespie.py     stochastic simulation algorithm
  experiments/     one module per experiment, registry and runner
  configs/         YAML experiment definitions (also at ./configs)
  app/             Streamlit dashboard and 3-D Plotly helpers
  cli.py           thermosim command
tests/             pytest, AppTest and Playwright suites
results/           summaries, metadata and figures from the last full run
reports/           benchmarks.md generated by thermosim validate
```

The numerical core is self-contained: this project depends on no other repository.

## Limitations

- Classical point particles only: no quantum statistics, no long-range electrostatics, no molecular bonds.
- The Lennard-Jones benchmark uses the specification's state point ($N = 256$, $\rho = 0.6$, $T = 1$). In 3-D that point lies close to the liquid-vapour coexistence region of the truncated potential. The energy-conservation benchmark does not depend on this, but the equilibrium pressure there is not a precise equation-of-state value.
- With $N = 256$ in 3-D the periodic box (side $7.53\sigma$) is too small for three cells of side $r_c + \text{skin}$, so the Verlet list is built from all pairs. The cell-list path is tested separately on larger boxes in 2-D and 3-D.
- A single Nose-Hoover thermostat can be non-ergodic. With weak coupling the sampled temperature distribution depends on the starting state (see the results above). Use a chain or a stochastic thermostat when that matters.
- The explicit heat solver needs $\Delta t \propto \Delta x^2$; implicit schemes are not included.
- Metropolis suffers critical slowing down near $T_c$. Errors there are larger and are reported; cluster algorithms (Wolff) are not included.
- The 3-D Ising reference values come from the literature, not from an exact solution.
- The irreversibility study is a numerical investigation, not a claim of new physics.
- Numba runs on the CPU. C++/OpenMP or CUDA kernels were not added because profiling showed the 3-D runs finish in minutes on a laptop.

## References

- D. V. Schroeder, *An Introduction to Thermal Physics*.
- M. Newman, *Computational Physics*.
- D. Frenkel and B. Smit, *Understanding Molecular Simulation*.
- L. Onsager, Phys. Rev. 65, 117 (1944); C. N. Yang, Phys. Rev. 85, 808 (1952).
- A. M. Ferrenberg, J. Xu and D. P. Landau, Phys. Rev. E 97, 043301 (2018): 3-D Ising $T_c$.
- M. Hasenbusch, Phys. Rev. B 82, 174433 (2010): 3-D Ising universal quantities.
- G. J. Martyna, M. E. Tuckerman, D. J. Tobias and M. L. Klein, Mol. Phys. 87, 1117 (1996): reversible Nose-Hoover integration.
- D. T. Gillespie, J. Phys. Chem. 81, 2340 (1977).
- A. D. Sokal, *Monte Carlo Methods in Statistical Mechanics* (1997): autocorrelation windows.
- Reference engines for comparison (not dependencies): LAMMPS, OpenMM.

## Contributing, citing and licence

See [CONTRIBUTING.md](CONTRIBUTING.md) and the [Code of Conduct](CODE_OF_CONDUCT.md). To cite thermosim, use [CITATION.cff](CITATION.cff). Released under the [MIT License](LICENSE), © 2026 CommonCapital.

This code was written with AI assistance (Claude). Every reported number comes from the included scripts and can be regenerated with `thermosim validate`.
# thermosim
