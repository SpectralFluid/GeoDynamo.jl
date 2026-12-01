# Boundary Conditions

This page documents the boundary condition options for all field types in GeoDynamo.jl. Proper boundary conditions are essential for physically meaningful simulations of planetary core dynamics.

---

## Overview

GeoDynamo.jl supports boundary conditions at two radial surfaces:

- **Inner boundary (ICB)**: Inner core boundary or center (for ball geometry)
- **Outer boundary (CMB)**: Core-mantle boundary or outer surface

Each field type (velocity, magnetic, temperature, composition) has specific BC options appropriate for its physics.

---

## Specifying Boundary Conditions

Boundary conditions are passed to [`GeodynamoModel`](@ref) per field, wrapped
in `FieldBoundaryConditions(inner = ..., outer = ...)`:

```julia
t_bcs = FieldBoundaryConditions(
    inner = ValueBoundaryCondition(1.0),   # Dirichlet: fixed value
    outer = FluxBoundaryCondition(0.0),    # Neumann: fixed flux
)
```

### BC type names

The canonical names follow Oceananigans.jl; the original GeoDynamo names
remain as aliases and keep working:

| Canonical (Oceananigans-style) | Alias | Meaning |
|:-------------------------------|:------|:--------|
| `ValueBoundaryCondition(v)` | `FixedTemperature(v)` | Dirichlet — fixed value `v` |
| `FluxBoundaryCondition(q)` | `FixedFlux(q)` | Neumann — fixed flux `q` |
| `FieldBoundaryConditions(inner=…, outer=…)` | `BoundaryConditions(…)` | per-field inner/outer pair |
| `NoSlip()` / `StressFree()` | — | velocity walls (no Oceananigans equivalent) |
| `InsulatingMagnetic()` / `ConductingMagnetic()` | — | magnetic boundaries |

### Two equivalent ways to pass them

Per-field keywords:

```julia
model = GeodynamoModel(grid;
    velocity_bcs    = FieldBoundaryConditions(inner = NoSlip(), outer = NoSlip()),
    temperature_bcs = FieldBoundaryConditions(inner = ValueBoundaryCondition(1.0),
                                              outer = ValueBoundaryCondition(0.0)),
)
```

or one `boundary_conditions` NamedTuple (Oceananigans style):

```julia
model = GeodynamoModel(grid;
    boundary_conditions = (
        velocity    = FieldBoundaryConditions(inner = NoSlip(), outer = NoSlip()),
        temperature = FieldBoundaryConditions(inner = ValueBoundaryCondition(1.0),
                                              outer = ValueBoundaryCondition(0.0)),
    ))
```

Specifying the same field through both paths throws an `ArgumentError`.

### Defaults

| Field | Default |
|:------|:--------|
| velocity | `inner = NoSlip()`, `outer = NoSlip()` |
| temperature | `inner = FluxBoundaryCondition(1.0)`, `outer = ValueBoundaryCondition(0.0)` |
| composition | `inner = FluxBoundaryCondition(0.0)`, `outer = ValueBoundaryCondition(0.0)` |
| magnetic | insulating (`magnetic_inner_bc = :insulating`) |

---

## Velocity Boundary Conditions

The solver stores velocity as toroidal and poloidal potentials, with **u** = −∇×(rT r̂) + ∇×∇×(P r̂).

### Available BC Types

| BC Type | Model value | Toroidal (T) | Poloidal (P) | Physical Meaning |
|:--------|:-------|:-------------|:-------------|:-----------------|
| **No-slip** | `NoSlip()` | T = 0 (Dirichlet) | P = 0, ∂P/∂r = 0 | All velocity components vanish at boundary |
| **Stress-free** | `StressFree()` | ∂T/∂r = T/r (Neumann) | P = 0, ∂²P/∂r² − (2/r)∂P/∂r = 0 | Zero tangential stress, v_r = 0 |

### Physical Interpretation

#### No-Slip (Rigid Boundary)
```
All velocity components = 0 at boundary
u_r = u_θ = u_φ = 0
```
- Appropriate for solid boundaries (e.g., rigid inner core, solid mantle)
- Most common choice for geodynamo simulations
- Toroidal: T = 0 directly sets tangential velocity to zero
- Poloidal: P = 0 enforces impermeability and ∂P/∂r = 0 removes tangential velocity

#### Stress-Free (Free-Slip)
```
Zero tangential stress at boundary
σ_rθ = σ_rφ = 0, with v_r = 0
```
- Appropriate for fluid-fluid interfaces or idealized boundaries
- Toroidal condition derived from: σ_rθ = η·r·∂(v_θ/r)/∂r = 0 → ∂T/∂r = T/r
- Poloidal conditions: P = 0 enforces impermeability and ∂²P/∂r² − (2/r)∂P/∂r = 0 removes tangential stress

### Usage

```julia
grid = SphericalShellGrid(nr = 64, lmax = 31)
model = GeodynamoModel(
    grid;
    velocity_bcs = BoundaryConditions(inner = NoSlip(), outer = NoSlip()),
)
simulation = Simulation(model; Δt = 1e-5, stop_time = 0.02)
```

---

## Magnetic Field Boundary Conditions

The magnetic field uses the same convention, **B** = −∇×(rT r̂) + ∇×∇×(P r̂).

### Available BC Types

| `magnetic_inner_bc` | Inner boundary | Outer boundary |
|:--------------------|:---------------|:---------------|
| `:insulating` (default) | T = 0 and P′ − (ℓ+1)P/r = 0 | T = 0 and P′ + ℓP/r = 0 |
| `:conducting_inner_core` | T, P and their radial derivatives match the conducting core | T = 0 and P′ + ℓP/r = 0 |

### Physical Interpretation

#### Insulating Boundary
```
Exterior region has σ = 0 (no electrical conductivity)
Current cannot flow across boundary: J_n = 0
Field matches potential field solution outside
```

The l-dependent conditions ensure proper matching to potential field solutions.
Because B_r = l(l+1)P/r², the interior potential field (Φ ∝ r^l, so B_r ∝ r^{l-1})
corresponds to P ∝ r^{l+1}, and the exterior potential field (Φ ∝ r^{-(l+1)}, so
B_r ∝ r^{-(l+2)}) corresponds to P ∝ r^{-l}; matching P′/P at each boundary gives:

- **Inner**: (∂/∂r - (l+1)/r)P = 0 → P behaves as r^{l+1} (regular interior vacuum)
- **Outer**: (∂/∂r + l/r)P = 0 → P decays as r^{-l} (vanishes at infinity)

This is the standard choice for:
- CMB (core-mantle boundary): Mantle is nearly insulating
- ICB with no inner core: Insulating condition at inner boundary

#### Conducting Inner Core
```
Inner core has finite electrical conductivity
Magnetic field diffuses through inner core
B and ∂B/∂r continuous at ICB
```

For simulations with a solid, electrically conducting inner core:
- Field and its derivative must match across the ICB interface
- Outer boundary remains insulating (CMB)
- Inner core field satisfies regularity at r = 0

!!! note "Enabling a conducting inner core"
    Pass `magnetic_inner_bc = :conducting_inner_core` to `SolverParameters` /
    `GeodynamoModel` (requires `geometry = :shell`). The inner-core toroidal and
    poloidal scalars are then evolved by diffusion on the `[0, ri]` ball domain and
    coupled to the outer core at the ICB (continuity of the field and its radial
    derivative) via a Schur-complement / admittance method that reuses the implicit
    solver matrices.

    The solver assumes equal electrical conductivity in the two regions and an inner core co-rotating with the reference frame. This model uses CNAB2 on both CPU and supported single-rank GPUs. The `inner_core_conductivity_ratio` keyword is used by the Stefan thermal routines.

### Usage

```julia
grid = SphericalShellGrid(lmax=16, nr=33, nr_inner=9)
model = GeodynamoModel(grid; include_magnetic=true,
                       magnetic_inner_bc=:conducting_inner_core)
sim = Simulation(model; timestepper=CNAB2(), Δt=1e-5, stop_iteration=4)
```

---

## Temperature Boundary Conditions

Temperature is a scalar field with simpler BC structure.

### Available BC Types

| BC Type | Symbol | Mathematical Form | Physical Meaning |
|:--------|:-------|:------------------|:-----------------|
| **Fixed Temperature** | `:dirichlet` | T = T₀ | Prescribed temperature at boundary |
| **Fixed Heat Flux** | `:neumann` / `:flux` | ∂T/∂r = q | Prescribed heat flux at boundary |

### BC Combinations

| Inner | Outer | Use Case |
|:------|:------|:---------|
| Dirichlet | Dirichlet | Fixed temperatures at both boundaries |
| Dirichlet | Neumann | Fixed ICB temperature, prescribed CMB heat flux |
| Neumann | Dirichlet | Prescribed ICB heat flux, fixed CMB temperature |
| Neumann | Neumann | Prescribed heat flux at both boundaries |

### Flux at both walls

During time integration, both walls enforce the prescribed radial derivative for every spherical harmonic, including the mean mode (ℓ = 0). The initial temperature sets the starting mean. The separate steady conductive solve fixes a reference temperature to determine the additive constant.

### Time-dependent scalar data

For a time-dependent temperature or composition `BoundaryConditionSet`, the CPU solver selects the nearest sample on each wall independently. It holds the first or last sample outside the supplied time range. CNAB2 imposes the end-of-step wall, ERK2 samples the midpoint and endpoint, and RK3 samples each substage. A `Simulation` with these data uses CPU stepping even when the model requests a GPU.

### Usage

```julia
# Fixed temperature boundaries
temperature_bcs = BoundaryConditions(
    inner = FixedTemperature(1.0),
    outer = FixedTemperature(0.0),
)

# Heat flux boundaries
temperature_bcs = BoundaryConditions(
    inner = FixedFlux(0.1),
    outer = FixedFlux(0.0),
)

model = GeodynamoModel(grid; temperature_bcs)
```

---

## Composition Boundary Conditions

Composition follows the same structure as temperature.

### Available BC Types

| BC Type | Symbol | Mathematical Form | Physical Meaning |
|:--------|:-------|:------------------|:-----------------|
| **Fixed Composition** | `:dirichlet` | C = C₀ | Prescribed composition at boundary |
| **Fixed Flux** | `:neumann` / `:flux` | ∂C/∂r = q | Prescribed compositional flux at boundary |

### Physical Interpretation

- **Dirichlet**: Fixed light element concentration (e.g., at ICB during inner core growth)
- **Neumann**: Prescribed mass flux (e.g., compositional release during freezing)
- **Zero flux** (∂C/∂r = 0): No compositional exchange across boundary

### Flux at both walls

The transient composition solve also enforces both prescribed fluxes on the mean mode. Its initial condition sets the starting mean composition.

### Usage

```julia
# Fixed composition at ICB, zero flux at CMB
composition_bcs = BoundaryConditions(
    inner = FixedTemperature(1.0),
    outer = FixedFlux(0.0),
)

model = GeodynamoModel(grid; include_composition = true, composition_bcs)
```

---

## Summary Table

| Field | BC Type | Inner Boundary | Outer Boundary |
|:------|:--------|:---------------|:---------------|
| **Velocity** | No-slip | T=0, P=0, ∂P/∂r=0 | T=0, P=0, ∂P/∂r=0 |
| | Stress-free | ∂T/∂r=T/r, P=0, P″−2P′/r=0 | ∂T/∂r=T/r, P=0, P″−2P′/r=0 |
| **Magnetic** | Insulating | T=0, (∂/∂r-(l+1)/r)P=0 | T=0, (∂/∂r+l/r)P=0 |
| | Conducting IC | ∂T/∂r continuous | T=0, (∂/∂r+l/r)P=0 |
| **Temperature** | Fixed T | T = T₀ | T = T₀ |
| | Fixed flux | ∂T/∂r = q | ∂T/∂r = q |
| **Composition** | Fixed C | C = C₀ | C = C₀ |
| | Fixed flux | ∂C/∂r = q | ∂C/∂r = q |

---

## Model Reference

```julia
grid = SphericalShellGrid(nr = 64, lmax = 31)
model = GeodynamoModel(
    grid;
    include_composition = true,
    velocity_bcs = BoundaryConditions(inner = NoSlip(), outer = StressFree()),
    temperature_bcs = BoundaryConditions(inner = FixedTemperature(1.0), outer = FixedFlux(0.0)),
    composition_bcs = BoundaryConditions(inner = FixedTemperature(0.0), outer = FixedFlux(0.0)),
)
simulation = Simulation(model; Δt = 1e-5, stop_time = 0.02)
```

### Programmatic API

```julia
# Per-field keyword form
model = GeodynamoModel(grid;
    include_composition = true,
    velocity_bcs = BoundaryConditions(inner = NoSlip(), outer = StressFree()),
    temperature_bcs = BoundaryConditions(inner = FixedTemperature(1.0),
                                         outer = FixedFlux(0.0)),
    composition_bcs = BoundaryConditions(inner = FixedFlux(0.01),
                                         outer = FixedTemperature(0.0)),
    magnetic_inner_bc = :insulating,
)

# Oceananigans-style NamedTuple form
model = GeodynamoModel(grid;
    boundary_conditions = (
        velocity = FieldBoundaryConditions(inner = NoSlip(), outer = NoSlip()),
        temperature = FieldBoundaryConditions(inner = ValueBoundaryCondition(1.0),
                                              outer = FluxBoundaryCondition(0.0)),
    ),
    magnetic_inner_bc = :conducting_inner_core,
    include_magnetic = true,
)
```

---

## Next Steps

| Topic | Resource |
|:------|:---------|
| Non-spherical boundaries | [Boundary Topography](topography.md) |
| Time integration with BCs | [Time Integration](timestepping.md) |
| Loading BC data from files | [Configuration](configuration.md) |
