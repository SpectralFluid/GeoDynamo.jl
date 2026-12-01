# Time Integration

GeoDynamo.jl currently supports three end-to-end time-stepping schemes for
magnetohydrodynamic simulations: `CNAB2`, `ExponentialRungeKutta2`, and
`RungeKutta3` (`CB3`).

---

## Quick Selection

!!! tip "Which Scheme Should I Use?"

    | Scenario | Scheme | Why |
    |:---------|:-------|:----|
    | **Production dynamo runs** | CNAB2 | Robust, well-tested, low cost |
    | **Wave studies / benchmarks** | ExponentialRungeKutta2 | Best transient accuracy |
    | **Three-stage integration** | RungeKutta3 | Low-storage RK3 for explicit terms and a second-order diffusion update |
    | **Development / debugging** | CNAB2 | Simplest to understand |

---

## Governing Equations

The geodynamo equations contain both linear diffusion terms, advanced
implicitly, and explicit forcing terms such as advection, Coriolis, buoyancy,
and Lorentz force. GeoDynamo.jl uses magnetic-diffusion time units, and the
momentum mass coefficient is `M = E/Pm` with `E = Ek`. Pressure is eliminated
by the toroidal and poloidal projections.

**Velocity:**
```math
M \frac{\partial \mathbf{u}}{\partial t}
= \underbrace{E \nabla^2 \mathbf{u}}_{\text{viscous diffusion}}
+ \underbrace{\mathbf{N}_u(\mathbf{u}, \mathbf{B}, T, C)}_{\text{explicit forcing}}
```

The explicit momentum forcing assembled by the code is
```math
\mathbf{N}_u =
M(\mathbf{u}\times\boldsymbol{\omega})
-\hat{\mathbf{z}}\times\mathbf{u}
+\frac{Pm}{Pr}Ra\,rT\,\hat{\mathbf{r}}
+\frac{Pm}{Sc}Ra_C\,rC\,\hat{\mathbf{r}}
+(\nabla\times\mathbf{B})\times\mathbf{B},
\qquad \boldsymbol{\omega}=\nabla\times\mathbf{u}.
```

**Magnetic field:**
```math
\frac{\partial \mathbf{B}}{\partial t}
= \underbrace{\nabla^2 \mathbf{B}}_{\text{magnetic diffusion}}
+ \underbrace{\nabla \times (\mathbf{u} \times \mathbf{B})}_{\text{induction}}
```

**Temperature:**
```math
\frac{\partial T}{\partial t}
= \underbrace{\frac{Pm}{Pr} \nabla^2 T}_{\text{thermal diffusion}}
+ \underbrace{N_T(\mathbf{u}, T)}_{\text{explicit scalar forcing}},
\qquad
N_T = -\mathbf{u}\cdot\nabla T + Q_T.
```

`Q_T` is the optional internal-heating/source profile. The compositional field,
when enabled, follows the same scalar form with diffusivity `Pm/Sc` and
`N_C = -\mathbf{u}\cdot\nabla C + Q_C`, where `Q_C` is the compositional source.
The magnetic and compositional terms are omitted from the velocity forcing when
those fields are disabled.

!!! info "Stiffness"
    The **stiffness** comes from diffusion terms with eigenvalues scaling as `ℓ(ℓ+1)/r²` in spherical harmonics—potentially very large for high-degree modes.

---

## Toroidal-Poloidal Decomposition

For incompressible flow (∇·**u** = 0) and solenoidal magnetic fields (∇·**B** = 0), vector fields are decomposed into **toroidal** and **poloidal** scalar potentials:

```math
\mathbf{u} = -\nabla \times (r\mathcal{T} \hat{\mathbf{r}}) + \nabla \times \nabla \times (\mathcal{P} \hat{\mathbf{r}})
```

```math
\mathbf{B} = -\nabla \times (rT \hat{\mathbf{r}}) + \nabla \times \nabla \times (P \hat{\mathbf{r}})
```

where:
- **𝒯** (toroidal potential) generates flow/field with no radial component
- **𝒫** (poloidal potential) generates flow/field with radial component

This decomposition automatically satisfies the divergence-free constraints.

### Velocity Equations

Taking the toroidal and poloidal components of the momentum equation yields separate evolution equations for each potential.

**Toroidal velocity (𝒯):**
```math
M\frac{\partial \mathcal{T}}{\partial t}
= E \nabla^2_\ell \mathcal{T}
+ N_{\mathcal{T}}
```

**Poloidal velocity (𝒫):**
```math
(M\partial_t - E D_{\ell})W = N_W,
\qquad W = D_{\ell}\mathcal{P}
```

where:
- `E` is the Ekman number and `M = E/Pm` is the velocity mass coefficient
- `N_𝒯` and `N_W` contain the nonlinear terms (Coriolis, advection, Lorentz force, buoyancy)
- `W = D_ℓ𝒫` uses the poloidal operator `D_ℓ = ∂²/∂r² − ℓ(ℓ+1)/r²`
- The radial Laplacian operator in spectral space is:
```math
\nabla^2_\ell = \frac{\partial^2}{\partial r^2} + \frac{2}{r}\frac{\partial}{\partial r} - \frac{\ell(\ell+1)}{r^2}
```

### Magnetic Field Equations

The induction equation similarly splits into toroidal and poloidal components.

**Toroidal magnetic field (T):**
```math
\frac{\partial T}{\partial t} = \nabla^2_\ell T + [\nabla \times (\mathbf{u} \times \mathbf{B})]_T
```

**Poloidal magnetic field (P):**
```math
\frac{\partial P}{\partial t} = D_\ell P + [\nabla \times (\mathbf{u} \times \mathbf{B})]_P
```

where:
- The diffusivity is 1.0 (magnetic diffusion time scaling: τ = L²/η)
- The subscripts `T` and `P` denote the toroidal and poloidal projections of the induction term

### Scalar Fields

Temperature and composition are **scalar** fields—they do not have toroidal/poloidal decomposition:

**Temperature:**
```math
\frac{\partial \Theta}{\partial t} = \frac{Pm}{Pr} \nabla^2 \Theta - \mathbf{u} \cdot \nabla \Theta + Q_T
```

**Composition (if enabled):**
```math
\frac{\partial C}{\partial t} = \frac{Pm}{Sc} \nabla^2 C - \mathbf{u} \cdot \nabla C + Q_C
```

### Summary of Timestepped Fields

| Field | Type | Components | Diffusivity Coefficient |
|:------|:-----|:-----------|:------------------------|
| Velocity | Vector | 𝒯 (toroidal), 𝒫 (poloidal) | `Pm` |
| Magnetic | Vector | T (toroidal), P (poloidal) | `1.0` |
| Temperature | Scalar | Θ | `Pm/Pr` |
| Composition | Scalar | C | `Pm/Sc` |

!!! note "Physical Interpretation"
    - **Toroidal velocity** represents zonal flows and azimuthal circulation
    - **Poloidal velocity** represents meridional overturning and radial motion
    - **Toroidal magnetic field** generates the azimuthal (φ) component of **B**
    - **Poloidal magnetic field** generates the dipole and higher multipole structure

---

## IMEX Framework

All schemes split the equations:

| Part | Treatment | Physical Terms |
|:-----|:----------|:---------------|
| **Linear (L)** | Implicit | Diffusion: ∇²**u**, ∇²**B**, ∇²T |
| **Nonlinear (N)** | Explicit | Advection, Coriolis, Lorentz force, buoyancy |

This allows large timesteps limited only by the CFL condition on advection, not by stiff diffusion.

---

## [Christensen dynamo benchmark](@id case1-benchmark)

The Case 1 driver starts from the published temperature and magnetic fields, with a stationary fluid, no-slip walls and an insulating inner core. The full run advances 15 viscous diffusion times and checks kinetic energy, magnetic energy, equatorial temperature, azimuthal velocity, meridional magnetic field and drift frequency. The short run exercises initialization, evolution and sampling. [Christensen et al. (2001), equations 9–12 and Table 2](https://www.ipgp.fr/~aubert/benchmark.pdf)

```sh
julia --project=. scripts/christensen_benchmark_case1.jl smoke
julia --project=. scripts/christensen_benchmark_case1.jl full
```

The same driver accepts a device name. With the [Apple Metal test environment](@ref gpu-backend) installed, run

```sh
julia --project=test/metal scripts/christensen_benchmark_case1.jl smoke metal
```

The package tests also compare both energies at 0.02 viscous diffusion times on the same degree-16, 33-point radial grid as the independent MagIC run. [MagIC Case 1 reference data](https://github.com/magic-sph/magic/tree/ec661ed4fc8412c2cfbb756e4856226a72f882bc/samples/dynamo_benchmark)

A saturated-state comparison used XSHELLS 2.13 to evolve the published initial condition for 15 viscous times at degree 47 with 96 radial points, then for another 0.7 viscous times at degree 63 with 241 radial points. GeoDynamo continued the resulting field for 1,000 CNAB2 steps at degree 64 with 65 radial points and a magnetic-time step of `1e-5` (0.05 viscous times). Both CPU and Metal met all six published tolerances. [XSHELLS](https://nschaeff.bitbucket.io/xshells/) · [Standard insulating solution in Matsui et al. (2016)](https://doi.org/10.1002/2015GC006159)

On the Apple M5, Metal.jl 1.11.1 and 1.12.1 gave identical endpoint diagnostics with SHTnsKit 3.0.0 at revision `bbbd1d4d`. The Metal drift measurement covers the final 500 steps.

| Case 1 diagnostic | Published value ± tolerance | CPU | Apple Metal |
| --- | ---: | ---: | ---: |
| Kinetic energy | 30.773 ± 0.020 | 30.75481 | 30.75858 |
| Magnetic energy | 626.41 ± 0.40 | 626.01022 | 626.02079 |
| Equatorial temperature | 0.37338 ± 0.00040 | 0.373412 | 0.373416 |
| Azimuthal velocity | −7.6250 ± 0.0060 | −7.62546 | −7.62618 |
| Meridional magnetic field | −4.9289 ± 0.0060 | −4.92544 | −4.92565 |
| Drift frequency | −3.1017 ± 0.0040 | −3.10247 | −3.10353 |

The lower magnetic-energy limit is 626.01000. The CPU continuation cleared it by 0.00022 and the Metal continuation by 0.01079. In a separate 97-point radial-grid check the CPU solution became nonfinite at step 150 with the same timestep. Reducing the timestep to `2.5e-6` kept the solution finite through 800 steps on that grid.

### [Measuring timestep performance](@id case1-performance)

`scripts/bench_step.jl` measures the coupled CNAB2 solver starting from the Case 1 initial condition. It runs six warmup steps and reports the median time and Julia heap bytes per step over seven samples. Each GPU sample waits for all device work to finish. Initialization and diagnostic output are outside the timed region.

```sh
julia --threads=1 --project=test/metal scripts/bench_step.jl cpu 32 49 5 7
julia --threads=1 --project=test/metal scripts/bench_step.jl metal 32 49 5 7
```

The numbers after the device select the maximum spherical-harmonic degree, radial grid size, steps per sample and number of samples. These runs used one MPI rank and one Julia thread on an Apple M5 with Julia 1.13.4, SHTnsKit 3.0.0 at `bbbd1d4d` and Metal.jl 1.12.1.

| Maximum degree | Radial points | Steps per sample | CPU Float64 (ms/step) | Metal Float32 (ms/step) | CPU heap (KiB/step) | Metal host heap (KiB/step) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 33 | 8 | 6.11 | 33.45 | 54.1 | 284.0 |
| 32 | 49 | 5 | 42.42 | 28.43 | 54.1 | 284.7 |
| 64 | 65 | 3 | 312.15 | 56.48 | 54.0 | 285.1 |

On the degree-16 grid with 33 radial points, the median CPU RK3 step allocated 161,840 Julia heap bytes over five steps after 12 warmup steps. On Metal, vector synthesis now prepares the radial, spheroidal and toroidal coefficients together. A single kernel per real or imaginary component also enforces both poloidal boundary conditions.

With these kernels and `gpu_sync = :output`, the median Julia heap allocation per Metal step was 289,968 bytes for CNAB2, 585,808 bytes for ERK2 and 856,304 bytes for RK3. These measurements used 12 warmup steps followed by 11 individually synchronized steps. With `gpu_sync = :every`, CNAB2 allocated 319,952 host bytes per step. The median number of new Metal buffers per step was zero in all four runs.

## CNAB2: Crank–Nicolson Adams–Bashforth 2

*The workhorse scheme for production simulations.*

### Mathematical Formulation

```math
\frac{u^{n+1} - u^n}{\Delta t} = \theta L u^{n+1} + (1-\theta) L u^n + \frac{3}{2} N^n - \frac{1}{2} N^{n-1}
```

Rearranging:

```math
\underbrace{(I - \theta \Delta t L)}_{A} u^{n+1} = \underbrace{(I + (1-\theta) \Delta t L) u^n + \Delta t \left(\frac{3}{2} N^n - \frac{1}{2} N^{n-1}\right)}_{\text{RHS}}
```

These expressions use a constant timestep. For a step of length `h` after a
step of length `k`, the explicit weights are `1 + h/(2k)` and `−h/(2k)`.
The first step uses the current forcing alone. Choosing θ = 0.5 gives
second-order Crank–Nicolson for the linear term.

### Implementation

1. **Build RHS** via `build_rhs_cnab2!`:
   - Apply `(1-θ) Δt L` to current solution
   - Add Adams–Bashforth extrapolation of nonlinear terms

2. **Solve** the implicit system using banded LU factorization:
   - One factorization per spherical harmonic degree ℓ
   - Cached in `SHTnsImplicitMatrices` for reuse

3. **Enforce boundary data** through the implicit boundary rows and the velocity poloidal influence correction.

### Usage

```julia
grid = SphericalShellGrid(lmax=64, mmax=64, nr=96, nr_inner=24)
model = GeodynamoModel(grid; Ek=1e-5, Pr=1, Pm=2, Sc=1, Ra=1e7)

simulation = Simulation(
    model;
    Δt=1e-5,
    timestepper=CNAB2(theta=0.5),
    stop_iteration=100,
)
```

### Properties

| Property | Value |
|:---------|:------|
| Order | Second order at `theta=0.5`. Other fixed weights give first-order linear time accuracy. |
| Diffusion stability | The implicit theta method is A-stable for θ ≥ 0.5. The explicit nonlinear terms still limit the timestep. |
| Memory | 1 previous nonlinear term |
| Cost | 1 LU solve per (ℓ,m) mode per field |

---

## ExponentialAdamsBashforth2: Exponential Adams–Bashforth 2

!!! warning "Not currently supported"
    `ExponentialAdamsBashforth2` is not currently supported by `Simulation`.
    Its scalar, toroidal, and Krylov kernels are retained for development, but
    the velocity-poloidal W-split update is incomplete. Parameter validation
    therefore rejects this descriptor before allocating a solver state.

The formulation below documents the experimental kernel work; it is not a
runnable high-level solver option.

### Mathematical Formulation

```math
u^{n+1} = e^{\Delta t L} u^n + \Delta t \, \varphi_1(\Delta t L) \left(\frac{3}{2} N^n - \frac{1}{2} N^{n-1}\right)
```

where:

```math
\varphi_1(z) = \frac{e^z - 1}{z}
```

!!! info "Key Insight"
    The matrix exponential `exp(Δt L)` **exactly** propagates linear dynamics, removing any timestep restriction from diffusion. Nonlinear terms are still treated explicitly with AB2 extrapolation.

### Implementation Strategy

The experimental ExponentialAdamsBashforth2 kernels use the solver-managed Krylov path internally.
The old dense ETD cache builder and manual LU-cache entry points are retained
only as deprecated compatibility wrappers; they are no longer the documented
workflow.

The Krylov approach:
- Builds an Arnoldi basis of dimension `m`
- Computes `exp(Δt L) v` and `φ₁(Δt L) v` in reduced space
- Avoids forming or storing full `nr × nr` exponential matrices

### Properties

| Property | Value |
|:---------|:------|
| Order | 2nd for nonlinear, exact for linear |
| Stability | L-stable (excellent for stiff problems) |
| Memory | 1 previous nonlinear term + Krylov workspace |
| Cost | ~m matrix-vector products per (ℓ,m) mode |

---

## ExponentialRungeKutta2: Exponential Runge–Kutta 2

*Two-stage exponential integrator for maximum accuracy.*

### Mathematical Formulation

**Stage 1:** Compute intermediate state at t + Δt/2

```math
u^* = e^{\frac{\Delta t}{2} L} u^n + \frac{\Delta t}{2} \varphi_1\left(\frac{\Delta t}{2} L\right) N^n
```

**Stage 2:** Full step with midpoint nonlinear evaluation

```math
u^{n+1} = e^{\Delta t L} u^n + \Delta t \, \varphi_1(\Delta t L) N^n + 2\Delta t \, \varphi_2(\Delta t L) \left[N(u^*) - N^n\right]
```

where:

```math
\varphi_2(z) = \frac{e^z - 1 - z}{z^2}
```

### Implementation

The solver constructs an `ERK2StageCache` for each active field. Its half-step and full-step exponential and φ matrices are indexed by spherical-harmonic degree. It reuses compatible radial operators across steps. Configure the integrator when creating the simulation.

```julia
sim = Simulation(model; Δt=1e-5, timestepper=ExponentialRungeKutta2(),
                 stop_iteration=10)
run!(sim)
```

The CPU solver can report the difference between the midpoint and initial nonlinear terms. Enable reporting with `GeoDynamo.enable_erk2_diagnostics!(interval=10)` and turn it off with `GeoDynamo.disable_erk2_diagnostics!()`. The reported norms are the global maximum and L2 norm.

### Properties

| Property | Value |
|:---------|:------|
| Order | 2nd |
| Stability | L-stable |
| Memory | Half-step and full-step stage caches |
| Cost | 2× nonlinear evaluations per step |

---

## RungeKutta3: Low-storage IMEX Runge–Kutta 3

`RungeKutta3()` (alias `CB3()`) uses a three-stage Cavaglieri-Bewley/Williamson
2N-storage recurrence for nonlinear terms and an implicit diffusion solve at
each substage. It is supported by both solver validation and the high-level
`Simulation` API.

```julia
simulation = Simulation(model; Δt=1e-5, timestepper=RungeKutta3(), stop_iteration=100)
```

The explicit recurrence is third order on its own. With diffusion, the companion Crank–Nicolson stages give a second-order method. Each full step evaluates the nonlinear terms three times.

---

## Krylov Subspace Utilities

The supported `ExponentialRungeKutta2` path and experimental exponential-action
kernels share these core routines:

### `exp_action_krylov(Aop!, v, Δt; m=20, tol=1e-8)`

Computes `exp(Δt A) v` using Arnoldi iteration:

1. Build orthonormal Krylov basis `Vₘ = [v, Av, A²v, ...]`
2. Form upper Hessenberg matrix `Hₘ = Vₘᵀ A Vₘ`
3. Compute `exp(Δt Hₘ)` (small dense matrix)
4. Recover solution: `exp(Δt A) v ≈ ‖v‖ Vₘ exp(Δt Hₘ) e₁`

The remaining `φ₁` actions and per-degree LU-cache management are internal to
the timestep implementation in `src/timestep/imex.jl`. External users should
prefer the high-level timestep drivers instead of these low-level compatibility
hooks.

---

## MPI Parallelization

Set `GEODYNAMO_PROC_GRID` to `θ_ranks x r_ranks` without spaces, for example `2x2` for four ranks. Physical fields split latitude and radius and keep longitude local. The spectral solve stores complete radial profiles for its assigned degrees and orders. SHTnsKit's transform and the solver redistribute data between these layouts. All ranks enter collective transforms and output in the same order. [Running with MPI](getting-started.md#Running-with-MPI)

## Changing the timestep

`Simulation` advances by `sim.Δt`. To use a smaller step after inspecting a run, change `sim.Δt` before the next step. The solver rebuilds the affected operators and uses the saved previous step length for CNAB2. The built-in `nan_checker` checks for nonfinite fields every 100 iterations and stops a run when it finds one.

```julia
sim.Δt *= 0.5
time_step!(sim)
```

---

## Practical Recommendations

### Scheme Selection Guide

| Scenario | Scheme | Rationale |
|:---------|:-------|:----------|
| Production dynamo | **CNAB2** | Robust, well-tested, moderate cost |
| Wave studies | **ExponentialRungeKutta2** | Best transient accuracy |
| Multistage nonlinear integration | **RungeKutta3** | Three explicit force evaluations per step |
| Initial development/debugging | **CNAB2** | Simplest to understand |
| Christensen Case 1 | **CNAB2** | Matches the [benchmark driver](@ref case1-benchmark) |

### Timestepper Guidelines

| Option | CNAB2 | ExponentialRungeKutta2 | RungeKutta3 |
|:-------|:------|:------------------------|:------------|
| Damping | `CNAB2(theta=0.5)` | N/A | N/A |
| Nonlinear stages | 1 | 2 | 3 |

### Startup Protocol

On a fresh CNAB2 run the solver evaluates the current nonlinear force and uses a one-step update to establish history. A full checkpoint supplies the previous nonlinear terms and timestep. [Saving and restarting a simulation](@ref checkpoint-restart)

---

## Troubleshooting

### Simulation Blows Up

| Action | Details |
|:-------|:--------|
| Reduce timestep | Set `sim.Δt` to the smaller value before advancing |
| Increase damping | For CNAB2, try `CNAB2(theta = 0.6)` |
| Check BCs | Ensure consistent boundary condition application |

### Simulation Hangs (MPI Deadlock)

| Check | Solution |
|:------|:---------|
| Loop bounds | Ensure loops with `Allreduce` use global bounds |
| Consistent `nlm_total` | Verify all ranks have same value |
| Process topology | Check that the factors in `GEODYNAMO_PROC_GRID` multiply to the MPI rank count |

### Poor Accuracy

| Action | Details |
|:-------|:--------|
| Reduce timestep | For transient accuracy |
| Use ExponentialRungeKutta2 | For critical accuracy requirements |
| Check temporal convergence | Compare the same observable at a fixed final time with `Δt` and `Δt/2` |

### Memory Issues

| Action | Details |
|:-------|:--------|
| Use CNAB2 | Lowest-memory supported timestepper |
| Avoid unnecessary output syncs | Prefer `IterationInterval` with `gpu_sync = :output` |
| Check for leaks | In nonlinear term caching |

---

## Summary Comparison

| Feature | CNAB2 | ExponentialRungeKutta2 | RungeKutta3 |
|:--------|:------|:------------------------|:------------|
| **Time accuracy with diffusion** | 2nd at `theta=0.5` | 2nd | 2nd |
| **Linear Treatment** | Implicit | Exponential | Implicit per stage |
| **Nonlinear Treatment** | AB2 | Midpoint RK | Three-stage low-storage RK |
| **Memory** | Low | High | Medium |
| **Cost per Step** | Low | High | High |
| **Best Use Case** | Production | Wave/transient accuracy | Multistage nonlinear integration |
