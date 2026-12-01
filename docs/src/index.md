# GeoDynamo.jl

**High-performance spherical-MHD solver for geodynamo and planetary-core simulations**

[![Julia](https://img.shields.io/badge/Julia-1.10%2B-blue)](https://julialang.org)
[![Apache License 2.0](https://img.shields.io/badge/License-Apache%202.0-green)](https://github.com/SpectralFluid/GeoDynamo.jl/blob/main/LICENSE)

---

!!! tip "New to GeoDynamo.jl?"
    Get up and running in minutes with our [Getting Started](getting-started.md) guide.

---

## What is GeoDynamo.jl?

GeoDynamo.jl is a modern Julia package for simulating magnetohydrodynamic (MHD) flows in rapidly rotating planetary interiors. It couples:

- **Spectral spherical-harmonic transforms** via SHTnsKit
- **Domain-decomposed finite differences** via PencilArrays
- **Scalable MPI parallelism** for multi-node simulations

```julia
using GeoDynamo

# Configure and run a simulation
grid = SphericalShellGrid(
    nr=64,
    nr_inner=16,
    lmax=31,
    mmax=31,
    nlat=64,
    nlon=128,
)
model = GeodynamoModel(grid; Ek=1e-4, Ra=1e6, include_magnetic=true)
simulation = Simulation(model; Δt=1e-5, stop_time=0.1)
run!(simulation)
```

---

## Highlights

!!! success "End-to-End MHD Pipeline"
    Temperature, composition, velocity, and magnetic fields evolved in a single tightly coupled solver.

!!! success "Hybrid Spectral-Radial Discretization"
    SHTnsKit for fast spherical harmonics + pencil-decomposed finite differences for radial terms.

!!! success "Multiple Time Integrators"
    CNAB2 IMEX, exponential RK2 (`ExponentialRungeKutta2`), and three-stage low-storage IMEX RK (`RungeKutta3`).

!!! success "Scalable MPI I/O"
    All ranks write a shared NetCDF file at each scheduled output. A checkpoint restores the fields, simulation clock and multistep history. [Save and restart a simulation](@ref checkpoint-restart)

!!! success "CPU and GPU execution"
    CPU solvers support shells and full spheres. Single-rank shells can advance on an Apple GPU with Metal.jl or on an NVIDIA GPU with CUDA.jl. [GPU configuration](@ref gpu-backend) · [Case 1 benchmarks](@ref case1-benchmark)

!!! success "Boundary Topography"
    Linearized non-spherical CMB/ICB boundaries with Gaunt tensor mode coupling.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                          GeoDynamo.jl                                   │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│   ┌───────────────┐   ┌───────────────┐   ┌───────────────┐            │
│   │    Fields     │   │  Parameters   │   │    Pencil     │            │
│   │  & Transforms │   │  & Config     │   │ Decomposition │            │
│   └───────┬───────┘   └───────┬───────┘   └───────┬───────┘            │
│           │                   │                   │                     │
│           └───────────────────┼───────────────────┘                     │
│                               ▼                                         │
│   ┌─────────────────────────────────────────────────────────┐          │
│   │                   Physics Kernels                        │          │
│   │  ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────────┐   │          │
│   │  │Velocity │ │Magnetic │ │ Thermal │ │Compositional│   │          │
│   │  └─────────┘ └─────────┘ └─────────┘ └─────────────┘   │          │
│   └─────────────────────────────────────────────────────────┘          │
│                               │                                         │
│                               ▼                                         │
│   ┌─────────────────────────────────────────────────────────┐          │
│   │             Time Integration (CNAB2 / ERK2 / RK3)             │          │
│   └─────────────────────────────────────────────────────────┘          │
│                               │                                         │
│                               ▼                                         │
│   ┌─────────────────────────────────────────────────────────┐          │
│   │                  NetCDF Output & Restart                 │          │
│   └─────────────────────────────────────────────────────────┘          │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Core Modules

### Infrastructure

| Module | Description |
|:-------|:------------|
| `fields/containers.jl` | PencilArray-backed spectral and physical fields |
| `core/parameters.jl` | Parameter loading, validation, and runtime state |
| `parallel/mpi.jl`, `parallel/process_grid.jl`, `parallel/pencils.jl` | MPI setup, explicit r×θ process grids, and PencilArrays topology |
| `parallel/disttranspose_adapter.jl`, `parallel/transposes.jl` | r↔mode redistribution and pencil transpose helpers |
| `numerics/banded_operators.jl` | Banded matrix operations for radial derivatives |

### SHTnsKit Integration

| Module | Description |
|:-------|:------------|
| `transforms/spectral.jl` | SHTnsKit config, FFT plans, transform pencils, and θ/r subcommunicators |
| `fields/transforms.jl` | Transforms, energy spectra, rotations |

### Physics

| Module | Description |
|:-------|:------------|
| `physics/velocity/field.jl` | Toroidal-poloidal velocity evolution |
| `physics/magnetic/field.jl` | Magnetic field induction and diffusion |
| `physics/temperature/field.jl` | Temperature advection-diffusion |
| `physics/composition/field.jl` | Composition advection-diffusion |

### Boundary Conditions

| Module | Description |
|:-------|:------------|
| `bcs/` | Modular BC system (thermal, velocity, magnetic, composition) |
| `bcs/topography/` | Non-spherical CMB/ICB with Gaunt tensors |

---

## Dependencies

GeoDynamo.jl builds on a robust stack of Julia packages:

```
                    ┌─────────────────┐
                    │   GeoDynamo.jl  │
                    └────────┬────────┘
                             │
        ┌────────────────────┼────────────────────┐
        │                    │                    │
        ▼                    ▼                    ▼
┌───────────────┐   ┌───────────────┐   ┌───────────────┐
│   SHTnsKit    │   │ PencilArrays  │   │    MPI.jl     │
│  (Harmonics)  │   │(Decomposition)│   │  (Parallel)   │
└───────────────┘   └───────────────┘   └───────────────┘
                             │
                             ▼
                    ┌───────────────┐
                    │ NCDatasets.jl │
                    │     (I/O)     │
                    └───────────────┘
```

!!! note "Automatic Installation"
    Julia resolves the dependencies in `Project.toml`. Parallel NetCDF output uses the MPI-enabled HDF5 and NetCDF libraries selected for the Julia environment.

---

## Governing Equations

The solver advances the nondimensional Boussinesq MHD system from
*Sreenivasan & Kar, Phys. Rev. Fluids* **3**, 093801 (2018), using
magnetic diffusion time units. With `E = Ek = ν/(2Ωd²)` and Elsasser field
scale `√(2Ωρμη)`, the velocity mass coefficient is `M = E/Pm`.

### Momentum

```math
M\frac{\partial \boldsymbol{u}}{\partial t}
  = E\nabla^2 \boldsymbol{u}
    + \boldsymbol{N}_u(\boldsymbol{u}, \boldsymbol{B}, T, C)
```

```math
\boldsymbol{N}_u =
M(\boldsymbol{u}\times\boldsymbol{\omega})
-\hat{\boldsymbol{z}}\times\boldsymbol{u}
+\frac{\mathrm{Pm}}{\mathrm{Pr}}\mathrm{Ra}\,rT\,\hat{\boldsymbol{r}}
+\frac{\mathrm{Pm}}{\mathrm{Sc}}\mathrm{Ra}_C\,rC\,\hat{\boldsymbol{r}}
+(\nabla\times\boldsymbol{B})\times\boldsymbol{B}
```

The solver removes the pressure gradient by projecting the forcing onto the toroidal and poloidal equations.

### Temperature & Magnetic Field

```math
\frac{\partial T}{\partial t}
= \frac{\mathrm{Pm}}{\mathrm{Pr}} \nabla^2 T
+ N_T(\boldsymbol{u}, T),
\qquad
N_T = -\boldsymbol{u}\cdot\nabla T + Q_T
```

```math
\frac{\partial \boldsymbol{B}}{\partial t}
= \nabla^2 \boldsymbol{B}
+ \nabla \times (\boldsymbol{u} \times \boldsymbol{B})
```

### Constraints

```math
\nabla \cdot \boldsymbol{u} = 0 \qquad \nabla \cdot \boldsymbol{B} = 0
```

!!! info "Toroidal-Poloidal Decomposition"
    Both velocity and magnetic fields use toroidal-poloidal decomposition, which spectrally enforces the divergence-free constraints.

---

## Documentation

| Page | Description |
|:-----|:------------|
| **[Getting Started](getting-started.md)** | Installation and first simulation |
| **[Configuration](configuration.md)** | All parameter options explained |
| **[Boundary Conditions](boundary-conditions.md)** | Velocity, magnetic, thermal, and compositional BCs |
| **[Time Integration](timestepping.md)** | CNAB2, ExponentialRungeKutta2, and RungeKutta3 schemes |
| **[Spherical Harmonics](shtnskit.md)** | SHTnsKit transforms and operators |
| **[Boundary Topography](topography.md)** | Non-spherical boundary coupling |
| **[Data Output](io.md)** | NetCDF files, restarts, diagnostics |
| **[Developer Guide](developer.md)** | Contributing and code structure |
| **[API Reference](api.md)** | Complete function documentation |

---

## Compatibility

| Component | Supported configuration |
|:----------|:------------------------|
| Julia | 1.10 or later in the 1.x series |
| CPU | Shell and ball geometries, on one or multiple MPI ranks |
| SHTnsKit | 2.x from 2.0.3 onward, or 3.x |
| Apple Metal | Single-rank shell, SHTnsKit 3 and Metal.jl 1.x from 1.11, with Float32 device fields |
| NVIDIA CUDA | Single-rank shell, CUDA.jl 5.x |

The [developer guide](developer.md#CI-Matrix) lists the operating systems and Julia versions exercised by CI.

---

## Citation

If GeoDynamo.jl supports your research, please cite:

```bibtex
@software{geodynamo_jl,
  author = {Kar, Subhajit},
  title  = {GeoDynamo.jl: Spherical-MHD Solver for Planetary Cores},
  url    = {https://github.com/SpectralFluid/GeoDynamo.jl},
  year   = {2024}
}
```

---

!!! tip "Get Involved"
    Community feedback via [GitHub Issues](https://github.com/SpectralFluid/GeoDynamo.jl/issues) and PRs is the fastest way to expand physics modules and add diagnostic hooks!
