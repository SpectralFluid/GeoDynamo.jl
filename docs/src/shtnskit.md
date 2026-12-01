# Spherical Harmonic Transforms

```
┌─────────────────────────────────────────────────────────────────────────┐
│                     Spectral ⟷ Physical Transforms                      │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│    Physical Space              SHTnsKit              Spectral Space     │
│   ┌─────────────┐                                   ┌─────────────┐     │
│   │  f(θ,φ,r)   │  ──── analysis ────────────────▶  │   aₗₘ(r)    │     │
│   │             │                                   │             │     │
│   │  Grid Data  │  ◀──── synthesis ──────────────   │  Harmonics  │     │
│   └─────────────┘                                   └─────────────┘     │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

GeoDynamo.jl supports SHTnsKit 2.x starting with 2.0.3, and SHTnsKit 3.x. Apple Metal transforms require 3.x. [SHTnsKit.jl](https://github.com/SpectralFluid/SHTnsKit.jl)

---

## Quick Reference

!!! tip "Essential Functions"

    | Operation | Function |
    |:----------|:---------|
    | Spectral → Physical | `shtnskit_synthesis_inplace!(config, alm, f)` |
    | Physical → Spectral | `shtnskit_analysis_inplace!(config, f, alm)` |
    | Check features | `get_shtnskit_version_info()` |

---

## Configuration

The `SHTnsKitConfig` struct holds all transform state:

```julia
config = create_shtnskit_config(
    lmax = 63,              # Maximum spherical harmonic degree
    mmax = 63,              # Maximum order (defaults to lmax)
    nlat = 96,              # Latitude grid points (≥ lmax + 1)
    nlon = 192,             # Longitude grid points (≥ 2*mmax + 1)
    nr = 32,                # Radial grid points
    optimize_decomp = true  # Optimize MPI decomposition
)
```

The configuration includes:
- SHTnsKit Gauss-Legendre grid setup
- PencilArrays decomposition for MPI parallelization
- Pre-computed FFT plans via PencilFFTs
- Transpose plans for pencil reorientations
- Scratch buffers for efficient memory reuse

### Feature Flags

GeoDynamo.jl uses three transform feature flags.

| Flag | Default | Description |
|:-----|:--------|:------------|
| `SHTNSKIT_USE_DISTRIBUTED` | `true` | Use native `dist_analysis`/`dist_synthesis` for MPI |
| `SHTNSKIT_USE_QST` | `true` | Use `synthesis_qst`/`analysis_qst` for 3D vectors |
| `SHTNSKIT_USE_SCRATCH_BUFFERS` | `true` | Pre-allocate scratch buffers |

### Checking Available Features

```julia
info = get_shtnskit_version_info()
# Returns: (version, has_distributed_transforms, has_qst_transforms,
#           has_energy_functions, has_rotation_functions, has_inplace_transforms, ...)
```

---

## Core Transforms

### Scalar Fields

```julia
# Spectral → Physical (synthesis)
shtnskit_spectral_to_physical!(spectral_field, physical_field)

# Physical → Spectral (analysis)
shtnskit_physical_to_spectral!(physical_field, spectral_field)

# In-place variants - reduced allocations
shtnskit_synthesis_inplace!(config, alm, f_out)
shtnskit_analysis_inplace!(config, f, alm_out)
```

### Vector Fields (Toroidal-Poloidal)

```julia
velocity = model.velocity
domain = model.state.runtime.outer_core_domain
shtnskit_vector_synthesis!(velocity.toroidal, velocity.poloidal, velocity.velocity; domain)
shtnskit_vector_analysis!(velocity.velocity, velocity.toroidal, velocity.poloidal; domain)
```

### QST Vector Fields

For full 3D vector handling with radial component:

```julia
# QST coefficients → Physical
shtnskit_qst_to_spatial!(config, Qlm, Slm, Tlm, vr, vtheta, vphi)

# Physical → QST coefficients
shtnskit_spatial_to_qst!(config, vr, vtheta, vphi, Qlm, Slm, Tlm)
```

!!! info "QST Decomposition"
    | Component | Symbol | Description |
    |:----------|:-------|:------------|
    | **Q** | Radial | Relates to radial velocity/field component |
    | **S** | Spheroidal/Poloidal | Divergent part of tangential flow |
    | **T** | Toroidal | Rotational part of tangential flow |

---

## Energy & Power Spectra

SHTnsKit computes energy spectra from spectral coefficients.

```julia
# Scalar field energy spectrum by degree l
spectrum = compute_scalar_energy_spectrum(config, alm)  # Vector of length lmax+1

# Vector field kinetic energy spectrum
spectrum = compute_vector_energy_spectrum(config, Slm, Tlm)

# Total energies
E_scalar = compute_total_scalar_energy(config, alm)
E_vector = compute_total_vector_energy(config, Slm, Tlm)

# Enstrophy (mean square vorticity)
enstrophy = compute_enstrophy(config, Tlm)
```

!!! note
    All functions accept `real_field=true` (default) to account for the conjugate symmetry of real-valued fields.

---

## Spectral Differential Operators

### Horizontal Gradient

```julia
# Compute ∇_h f on the sphere
spectral_gradient!(config, Slm, grad_theta, grad_phi)
```

The gradient uses SHTnsKit’s `synthesis_grad` on the unit sphere.

### Divergence and Vorticity

```julia
# From spheroidal potential → divergence coefficients
div_coeffs = extract_divergence_coefficients(config, Slm)

# From toroidal potential → vorticity coefficients
vort_coeffs = extract_vorticity_coefficients(config, Tlm)
```

### Horizontal Laplacian

The horizontal Laplacian on the unit sphere satisfies: ∇²_h Y_ℓ^m = -ℓ(ℓ+1) Y_ℓ^m

```julia
# Apply ∇²_h in spectral space
apply_horizontal_laplacian!(config, alm)  # In-place
apply_horizontal_laplacian!(config, alm; alm_out=result)

# Inverse Laplacian (for Poisson problems)
apply_inverse_horizontal_laplacian!(config, alm; regularize_l0=true)

# Gradient magnitude |∇_h f|²
grad_mag = compute_horizontal_gradient_magnitude(config, alm)
```

---

## Field Rotations

SHTnsKit uses Wigner D-matrices to rotate fields in spectral space.

### Basic Rotations

```julia
# Z-axis rotation (pure phase shift)
rotate_field_z!(config, alm, alpha)  # In-place
rotate_field_z!(config, alm, alpha; alm_out=result)

# Y-axis rotation (requires Wigner d-matrices)
rotate_field_y!(config, alm, beta; alm_out=result)

# Special 90° rotations (optimized)
rotate_field_90y!(config, alm; alm_out=result)
rotate_field_90x!(config, alm; alm_out=result)
```

### General Euler Rotation

```julia
# ZYZ convention: R = Rz(gamma) * Ry(beta) * Rz(alpha)
rotate_field_euler!(config, alm, alpha, beta, gamma; alm_out=result)
```

!!! tip
    Rotations in spectral space are exact and avoid interpolation artifacts.

---

## Spectral Filtering

### Custom Filters

```julia
# Apply any filter function (l, m) -> scale
my_filter(l, m) = l <= 32 ? 1.0 : 0.0  # Sharp truncation
apply_spectral_filter!(config, alm, my_filter)
```

### Exponential Filter (Dealiasing)

```julia
# Standard exponential filter for 2/3 dealiasing
apply_exponential_filter!(config, alm; order=16, cutoff=0.65)
```

The filter is: `exp(-α * (l/lmax)^order)` where α is chosen so `filter(cutoff*lmax) = 0.5`.

### Mode Truncation

```julia
# Truncate to lower resolution
truncate_spectral_modes!(config, alm, 31, 31)
```

---

## Threading Control

```julia
# Set FFTW threads before creating transform plans
set_shtnskit_threads(4)
```

Useful when running hybrid MPI+threads configurations.

---

## Boundary Condition Transforms

For boundary data, use the cached transform utilities:

```julia
# Physical boundary data → spectral coefficients
coeffs = shtns_physical_to_spectral(physical_data, config)
coeffs = shtns_physical_to_spectral(physical_data, config; return_complex=true)

# Spectral → physical (inverse)
physical = shtns_spectral_to_physical(coeffs, config, nlat, nlon)

# Clear cached configurations (when grid changes)
clear_bc_shtns_config_cache!()
```

These functions cache SHTnsKit configurations to avoid repeated setup overhead.

---

## Performance Tips

For single-rank CPU runs the solver copies between compatible spectral layouts directly. Multi-rank runs use distributed transposes. On Metal and CUDA the shell solver batches scalar and tangential transforms across radial levels and reuses the physical velocity and magnetic field within a nonlinear stage. Timings for single-threaded CPU and Apple Metal runs, with matching Case 1 inputs, are available in the [timestep benchmark](@ref case1-performance).


| Tip | Details |
|:----|:--------|
| Use in-place transforms | Reduce allocations with `_inplace!` variants |
| Pre-warm FFT plans | `optimize_erk2_transforms!(config)` |
| Batch transforms | `batch_spectral_to_physical!` for multiple fields |
| Monitor usage | `get_shtnskit_performance_stats()` to verify features |
| Set threading | Match to your MPI configuration |

---

## Diagnostics

```julia
# Get performance statistics
stats = get_shtnskit_performance_stats()
# Returns: (library, version, parallelization, fft_backend, optimization,
#           distributed_transforms, qst_transforms, energy_functions)

# Validate decomposition efficiency
validate_pencil_decomposition(config)
```

---

## Verification

The package tests exercise scalar and toroidal–poloidal round trips. Run the transform test from the repository root.

```sh
julia --project=. -e 'using GeoDynamo; include("test/shtnskit_roundtrip.jl")'
```

The [Metal hardware suite](@ref gpu-backend) also checks batched transforms on an odd longitude grid against an independent CPU evaluation.

-----|:------------|
| **Scalar roundtrip** | `spectral → physical → spectral` preserves coefficients |
| **Vector roundtrip** | Toroidal-poloidal `synthesis → analysis` cycle |
| **MPI consistency** | Distributed transforms match across ranks |

!!! tip "Expected Output"
    All tests should pass with relative errors below `1e-7`.

---

## API Summary

| Category | Functions |
|:---------|:----------|
| **Scalar Transforms** | `shtnskit_synthesis_inplace!`, `shtnskit_analysis_inplace!` |
| **Vector Transforms** | `shtnskit_vector_synthesis!`, `shtnskit_vector_analysis!`, `shtnskit_qst_*` |
| **Energy Spectra** | `compute_*_energy_spectrum`, `compute_total_*_energy`, `compute_enstrophy` |
| **Operators** | `spectral_gradient!`, `apply_horizontal_laplacian!`, `extract_*_coefficients` |
| **Rotations** | `rotate_field_z!`, `rotate_field_y!`, `rotate_field_euler!`, `rotate_field_90*!` |
| **Filtering** | `apply_spectral_filter!`, `apply_exponential_filter!`, `truncate_spectral_modes!` |

See the [API Reference](api.md) for complete function documentation.
