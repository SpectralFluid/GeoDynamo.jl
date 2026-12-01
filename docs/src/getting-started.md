# Getting Started

GeoDynamo evolves rotating convection and magnetic fields in a spherical shell or a full sphere. This example runs a small CPU simulation. The same model interface supports a single Apple or NVIDIA GPU for shell simulations.

## Installation

Use Julia 1.10 or later in the 1.x series. From a terminal, clone the repository and instantiate its Julia project.

```sh
git clone https://github.com/SpectralFluid/GeoDynamo.jl
cd GeoDynamo.jl
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

The project accepts SHTnsKit 2.x from 2.0.3 onward and 3.x. For Apple Metal, use the local SHTnsKit 3 checkout and load Metal.jl before constructing `GPU()`. The GPU guide includes the setup commands and supported configurations. [GPU backend](@ref gpu-backend)

MPI.jl supplies an MPI implementation through Julia packages by default. On clusters, use the launcher for the MPI installation configured in MPI.jl. Checkpoint and history output also require MPI-enabled NetCDF/HDF5. [Parallel I/O](@ref parallel-netcdf-io)

## Your first simulation

Start `julia --project=.` from the repository root. This shell has 17 radial points and resolves spherical harmonics through degree 8. The simulation advances four steps of length `1e-5`.

```@example first-run
using GeoDynamo

grid = SphericalShellGrid(CPU(); lmax=8, nr=17)
model = GeodynamoModel(grid; Ek=0.01, Ra=100, include_magnetic=true)
set!(model; temperature=AnalyticIC(:conductive),
            velocity=RandomPerturbation(amplitude=1e-3, lmax=3, seed=7),
            magnetic=AnalyticIC(:dipole; amplitude=0.01))

sim = Simulation(model; Δt=1e-5, stop_iteration=4)
run!(sim)
(time=sim.model.clock.time, iteration=sim.model.clock.iteration)
```

Add a `FieldWriter` to `output_writers` to save history files, or a `CheckpointWriter` to resume a later job. [Saving and restarting a simulation](@ref checkpoint-restart)

### Running with MPI

Save the Julia example as `shell.jl`. For four CPU ranks, set `GEODYNAMO_PROC_GRID` to a latitude-by-radius decomposition whose product is four. This example assigns two ranks to each direction. The launcher must match MPI.jl. To install its `mpiexecjl` wrapper and run the example, use

```sh
julia --project=. -e 'using MPI; MPI.install_mpiexecjl()'
GEODYNAMO_PROC_GRID=2x2 ~/.julia/bin/mpiexecjl --project=. -n 4 julia shell.jl
```

Each rank runs the same script and enters collective I/O calls together. A single CPU rank or a single GPU uses the default `1x1` grid.

---

## Understanding the Physics

GeoDynamo.jl solves the Boussinesq MHD equations in a rotating spherical shell:

```math
\frac{E}{Pm} \frac{\partial \boldsymbol{u}}{\partial t}
= E\nabla^2\boldsymbol{u}
+ \boldsymbol{N}_u(\boldsymbol{u}, \boldsymbol{B}, T, C)
```

```math
\frac{\partial T}{\partial t}
= \frac{Pm}{Pr}\nabla^2T
+ N_T(\boldsymbol{u}, T),
\qquad
N_T = -\boldsymbol{u}\cdot\nabla T + Q_T
```

```math
\frac{\partial \boldsymbol{B}}{\partial t}
= \nabla^2\boldsymbol{B}
+ \nabla\times(\boldsymbol{u}\times\boldsymbol{B})
```

The velocity forcing `N_u` contains the explicit advection, Coriolis, buoyancy,
and optional Lorentz terms. Temperature uses diffusivity `Pm/Pr`; composition,
when enabled, uses `Pm/Sc`. Magnetic diffusion has coefficient 1 in the
magnetic-diffusion time scaling used by the solver.

```math
\nabla\cdot\boldsymbol{u}=0,
\qquad
\nabla\cdot\boldsymbol{B}=0
```

!!! info "Toroidal-Poloidal Decomposition"
    Fields are represented as:
    ```math
    \boldsymbol{u} = -\nabla \times (rT \hat{r}) + \nabla \times \nabla \times (P \hat{r})
    ```
    This automatically satisfies the divergence-free constraint.

---

## Boundary Conditions

### Default Setup (Shell Geometry)

| Field | Inner (ICB) | Outer (CMB) | Model keyword |
|:------|:------------|:------------|:----------|
| **Velocity** | No-slip | No-slip | `velocity_bcs = BoundaryConditions(inner = NoSlip(), outer = NoSlip())` |
| **Velocity** | Stress-free | Stress-free | `velocity_bcs = BoundaryConditions(inner = StressFree(), outer = StressFree())` |
| **Temperature** | Fixed T | Fixed T | `temperature_bcs = BoundaryConditions(inner = FixedTemperature(1), outer = FixedTemperature(0))` |
| **Magnetic** | Insulating | Insulating | (automatic) |
| **Composition** | Fixed C | Fixed C | `composition_bcs = BoundaryConditions(inner = FixedTemperature(1), outer = FixedTemperature(0))` |

### Custom Boundaries

```julia
using GeoDynamo

grid = SphericalShellGrid(nr = 64, lmax = 31)
model = GeodynamoModel(
    grid;
    temperature_bcs = BoundaryConditions(
        inner = FixedTemperature(1.0),
        outer = FixedTemperature(0.0),
    ),
    velocity_bcs = BoundaryConditions(
        inner = NoSlip(),
        outer = StressFree(),
    ),
)
simulation = Simulation(model; Δt = 1e-5, stop_time = 0.02)
```

---

## Initial Conditions

### Setting Up Fields

Use the high-level `set!` interface to apply initial conditions by field name:

```julia
using GeoDynamo

grid  = SphericalShellGrid(CPU(); lmax=32, nr=64, nr_inner=16)
model = GeodynamoModel(grid; include_magnetic = true)

# Oceananigans-style: set! dispatches to set_initial_condition! per field
set!(model;
     temperature = RandomPerturbation(amplitude=0.1, lmax=10),
     magnetic    = AnalyticIC(:dipole; amplitude=1.0))

simulation = Simulation(model; Δt = 1e-5, stop_time = 0.02)
```

Equivalent descriptor calls are also accepted at model construction:

```julia
model = GeodynamoModel(grid;
    include_magnetic = true,
    initial_conditions = (
        temperature = AnalyticIC(:conductive),
        velocity = RandomPerturbation(amplitude = 1e-4, lmax = 8),
        magnetic = AnalyticIC(:dipole; amplitude = 1.0),
    ),
)
```

### Loading from files

Use `set!(model; temperature=FileIC("temperature_ic.nc"))` for a fresh initial condition from a compatible field file. To continue a stopped simulation with its time, iteration and multistep history, rebuild the same model and pass the checkpoint directory to `Simulation`. [Saving and restarting a simulation](@ref checkpoint-restart)

---

## Workflow Overview

```
    ┌─────────────────────────────────────────────────────────┐
    │  1. GRID                                                │
    │     SphericalShellGrid(...)                             │
    └───────────────────────────┬─────────────────────────────┘
                                ▼
    ┌─────────────────────────────────────────────────────────┐
    │  2. BOUNDARIES (optional)                               │
    │     BoundaryConditions(inner = ..., outer = ...)         │
    └───────────────────────────┬─────────────────────────────┘
                                ▼
    ┌─────────────────────────────────────────────────────────┐
    │  3. MODEL + SIMULATION                                  │
    │     GeodynamoModel(grid; ...)                           │
    │     Simulation(model; Δt, stop_time)                    │
    │     set!(model; temperature = ..., magnetic = ...)       │
    └───────────────────────────┬─────────────────────────────┘
                                ▼
    ┌─────────────────────────────────────────────────────────┐
    │  4. RUN                                                 │
    │     run!(simulation)                                    │
    └───────────────────────────┬─────────────────────────────┘
                                ▼
    ┌─────────────────────────────────────────────────────────┐
    │  5. ANALYZE                                             │
    │     Read files from your writer directory                  │
    └───────────────────────────┬─────────────────────────────┘
                                ▼
    ┌─────────────────────────────────────────────────────────┐
    │  6. RESTART (optional)                                  │
    │     Simulation(model; Δt, restart_from = dir)          │
    └─────────────────────────────────────────────────────────┘
```

---

## Next Steps

!!! tip "Where to Go From Here"
    | I want to... | Read... |
    |:-------------|:--------|
    | Understand all parameters | [Configuration](configuration.md) |
    | Learn about time integration | [Time Integration](timestepping.md) |
    | Explore spherical harmonics | [Spherical Harmonics](shtnskit.md) |
    | Configure output files | [Data Output](io.md) |
    | Add non-spherical boundaries | [Boundary Topography](topography.md) |
    | Contribute code | [Developer Guide](developer.md) |
