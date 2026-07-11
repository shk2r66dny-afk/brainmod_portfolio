# Project Note — Phason-Field Reconstruction in an Active Quasicrystal Swarm

**Author:** KONG Fung, Willson | **Project:** PHYS3061 Final Project — *Active
Quasicrystal Swarm: Phason Dynamics and Topological Defect Annihilation in
Active Moiré Quasicrystals* | **Role:** Independent Researcher & Developer |
**Timeline:** Feb 2026 – May 2026

## What I built

A stochastic active-matter simulation and analysis pipeline with two parts:

1. **Simulation engine** — a 4,500-line, parallel **C++17** solver (OpenMP
   multithreading, spatial cell-lists for O(N) neighbour search) implementing
   both **Euler–Maruyama** and **Stochastic Heun** SDE integrators to model
   2D active Brownian particles self-assembling into aperiodic
   (quasicrystalline) lattices.
2. **Analysis pipeline** — a NumPy/pandas/SciPy pipeline that reconstructs
   the 2D **phason (order-parameter) field** from noisy, simulated particle
   positions via **3D Fast Fourier Transforms**, and tracks topological
   defect annihilation using Giomi square-root cusp models.

## How I validated it

- Benchmarked thermodynamic phase-transition thresholds across **5,000
  independent simulation paths**, using **Binder cumulants** and the
  **Lindemann melting criterion** as two independent, cross-checked
  detectors of the same phase boundary.
- Verified the FFT-based field-reconstruction step against **known,
  synthetic ground-truth order-parameter fields** (with controlled spectral
  content) before trusting it on noisy simulation output — i.e. I did not
  validate the inversion and the noisy application in the same step.
- Cross-checked the SDE integrators' energy/convergence behaviour against
  analytical limits, achieving **numerical convergence bounds below 10⁻¹⁰**.
- Result: a reconstruction pipeline whose recovered phason field and defect
  statistics agree with the ground truth to within the stated numerical
  tolerance, under the specific noise model the engine itself generates.

## Limitations I identified

- **Dimensional hardcoding.** The engine's memory layout, cell-list indexing,
  and active-heading representation (a scalar angle θ) are hardcoded to 2D —
  extending to 3D icosahedral quasicrystals requires a structural rewrite,
  not a parameter change.
- **Boundary conditions.** Only orthogonal periodic boundaries are
  implemented; mechanical shear (Lees–Edwards boundaries) or non-square
  simulation boxes are out of scope as-is.
- **Interaction model.** Pair forces are isotropic-only — no rigid bonds,
  anisotropic/patchy particles, or long-range (Coulombic) forces.
- **Scale ceiling.** Shared-memory OpenMP stops scaling past roughly 64
  cores, and full trajectories are held in RAM rather than streamed to disk —
  jointly capping feasible particle count and simulated duration.
- **The limitation most relevant to EEG/QEEG work:** validation was
  performed against **synthetic, simulation-generated noise statistics**,
  not against real-world sensor artifacts (electrode motion, mains hum
  specific to real hardware, subject-specific physiological noise). That
  gap — a model validated cleanly on benchmark-like data, then meeting
  messier real acquisition — is exactly the **domain-shift risk** Brainmod's
  model-readiness audit exists to quantify before its provisional,
  public-dataset-trained models are trusted on Brainmod's own pilot data.

## Why this matters here

I am candid that this project is physics, not EEG. But the validation
discipline transfers directly: separate the inversion step from the noise
model you validated it against, quantify convergence with an explicit
numerical bound, and name — rather than hide — the conditions under which
the result might not hold. That is the same discipline the accompanying
[dashboard](README.md) and this internship's "document model limitations
clearly" requirement both ask for.
