# Data Output & Restart Files

Attach a `FieldWriter` to a `Simulation` to save selected fields, or a `CheckpointWriter` to save the state needed by a later job. All MPI ranks contribute to one shared NetCDF file per scheduled write. The output directory and schedule belong to the writer.

```julia
history = FieldWriter("history"; schedule=IterationInterval(100),
                      fields=[:velocity, :magnetic, :temperature])
checkpoints = CheckpointWriter("checkpoints"; schedule=IterationInterval(500))
sim = Simulation(model; Δt=1e-5, stop_iteration=1000,
                 output_writers=(history, checkpoints))
run!(sim)
```

For the full two-job workflow, see [Saving and restarting a simulation](@ref checkpoint-restart).

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                    GeoDynamo I/O System                         │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌─────────────┐     ┌─────────────┐     ┌─────────────┐        │
│  │ Simulation  │────▶│ TimeTracker │────▶│  write_     │        │
│  │    Loop     │     │             │     │  fields!    │        │
│  └─────────────┘     └─────────────┘     └───────┬─────┘        │
│                                                  │              │
│         ┌────────────────────────────────────────┼──────┐       │
│         │                                        ▼      │       │
│         │  ┌─────────────┐  ┌─────────────┐  ┌───────┐  │       │
│         │  │ Grid File   │  │ History     │  │Restart│  │       │
│         │  │ (rank 0)    │  │ (shared)    │  │ Files │  │       │
│         │  └─────────────┘  └─────────────┘  └───────┘  │       │
│         │      Parallel NetCDF (MPI-IO) Output Layer     │       │
│         └───────────────────────────────────────────────┘       │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### Design Principles

| Principle | Description |
|:----------|:------------|
| **Parallel I/O** | All ranks write concurrently to a single shared NetCDF file via MPI-IO |
| **Mixed-space output** | Spectral data for velocity/magnetic, physical for T/C |
| **Memory safe** | Each rank holds only its local pencil slice; no gathering |
| **Time-based scheduling** | Automatic output at specified intervals |

---

## OutputConfig

The lower-level `write_fields!` and `write_restart!` functions accept an `OutputConfig`. The scheduled writers above construct their own configs and write floating-point data as `Float64`.

### Creating Configurations

```julia
# Method 1: From defaults
config = default_config(precision=Float64)

# Use explicit output parameters
config = output_config_from_parameters(output_precision=:float64, output_interval=0.2)

# Method 3: Modify existing config
config = with_output_precision(config, Float32)
```

### Configuration Options

| Field | Type | Default | Description |
|:------|:-----|:--------|:------------|
| `output_space` | OutputSpace | `MIXED_FIELDS` | Data representation mode |
| `output_dir` | String | `"./output"` | Output directory |
| `filename_prefix` | String | `"geodynamo"` | File prefix |
| `include_metadata` | Bool | `true` | Include simulation metadata |
| `include_grid` | Bool | `true` | Include coordinate arrays |
| `include_diagnostics` | Bool | `true` | Include diagnostic scalars |
| `output_precision` | DataType | `Float64` | Precision for field data |
| `spectral_lmax_output` | Int | `-1` | Reserved for spectral truncation. The writer currently saves all represented modes. |
| `overwrite_files` | Bool | `true` | Allow overwriting existing files. A filename collision raises an error when set to `false`. |
| `output_interval` | Float64 | `0.1` | Time between snapshots |
| `restart_interval` | Float64 | `1.0` | Time between restarts |
| `max_output_time` | Float64 | `Inf` | Stop output after this time |
| `time_tolerance` | Float64 | `1e-10` | Tolerance for time comparisons |

### Output Space Modes

The default `GeoDynamo.MIXED_FIELDS` writes physical temperature and composition and the available spectral components, including the velocity and magnetic potentials. `GeoDynamo.PHYSICAL_ONLY` selects the available physical scalars. `GeoDynamo.SPECTRAL_ONLY` selects the available spectral coefficients. Velocity and magnetic components on the physical grid require vector synthesis from the potentials.

---

## File Layout

### Naming Convention

Each writer numbers its files in order of writes. The number in a filename counts outputs. The NetCDF `step` and `time` variables identify the simulation state.
```
{prefix}_{geometry}_{type}_{N}.nc
```

**Examples:**
```
geodynamo_shell_hist_1.nc       # History snapshot 1 (all ranks)
geodynamo_shell_hist_42.nc      # History snapshot 42 (all ranks)
geodynamo_shell_restart_3.nc    # Restart file 3 (all ranks)
geodynamo_shell_grid.nc         # Grid file (rank 0 only)
```

### NetCDF Structure

```
NetCDF File Structure
├── Dimensions
│   ├── theta         (nlat)
│   ├── phi           (nlon)
│   ├── r             (nr)
│   ├── spectral_mode (nlm)
│   ├── time          (1)
│   └── scalar        (1, when diagnostics are present)
│
├── Coordinate Variables
│   ├── theta[theta]        : Colatitude (radians, 0 to π)
│   ├── phi[phi]            : Longitude (radians, 0 to 2π)
│   ├── r[r]                : Radial coordinate (dimensionless)
│   ├── l_values[spectral_mode]  : Spherical harmonic degree
│   ├── m_values[spectral_mode]  : Spherical harmonic order
│   ├── time[time]          : Simulation time
│   └── step[time]          : Timestep number
│
├── Physical Fields (MIXED_FIELDS or PHYSICAL_ONLY)
│   ├── temperature[theta,phi,r]
│   └── composition[theta,phi,r]
│
├── Spectral Fields (MIXED_FIELDS or SPECTRAL_ONLY)
│   ├── velocity_toroidal_real[spectral_mode,r]
│   ├── velocity_toroidal_imag[spectral_mode,r]
│   ├── velocity_poloidal_real[spectral_mode,r]
│   ├── velocity_poloidal_imag[spectral_mode,r]
│   ├── magnetic_toroidal_real[spectral_mode,r]
│   ├── magnetic_poloidal_real[spectral_mode,r]
│   └── (optional) temperature_spectral_*, composition_spectral_*
│
├── Diagnostics
│   ├── diag_temp_mean, diag_temp_std, diag_temp_min, diag_temp_max
│   ├── diag_velocity_toroidal_energy, diag_velocity_toroidal_rms
│   ├── diag_magnetic_toroidal_energy, diag_magnetic_poloidal_energy
│   └── diag_*_peak_l, diag_*_spectral_centroid
│
└── Global Attributes
    ├── title, source, history, Conventions
    ├── mpi_total_ranks
    ├── geometry (shell/ball)
    └── simulation parameters...
```

### Grid File

The grid file (`{prefix}_{geometry}_grid.nc`) is written once by rank 0 and contains:

- Coordinate arrays at the configured output precision
- Gauss-Legendre quadrature weights when supplied by the transform configuration
- SHTnsKit configuration metadata
- Grid type descriptors

---

## Time Tracking

The `TimeTracker` manages output scheduling:

```julia
# Create tracker starting at t=0
tracker = create_time_tracker(config, 0.0)

# In simulation loop
if should_output_now(tracker, current_time, config)
    write_fields!(fields, tracker, metadata, config)
end

# Query next output time for adaptive timestep
dt_to_output = GeoDynamo.time_to_next_output(tracker, current_time, config)
```

### TimeTracker Fields

| Field | Type | Description |
|:------|:-----|:------------|
| `last_output_time` | Float64 | Time of last snapshot |
| `last_restart_time` | Float64 | Time of last restart |
| `output_count` | Int | Total snapshots written |
| `restart_count` | Int | Total restarts written |
| `next_output_time` | Float64 | Scheduled next snapshot |
| `next_restart_time` | Float64 | Scheduled next restart |
| `grid_file_written` | Bool | Whether grid file exists |

### Adaptive Timestep Integration

```julia
# Adjust timestep to hit exact output times
time_to_next = GeoDynamo.time_to_next_output(tracker, t, config)
if 0 < time_to_next < dt
    dt = time_to_next  # Shorten step to hit output exactly
end
```

---

## Writing Simulation Data

### Low-level field output

The scheduled `FieldWriter` selects fields from the model for you. If you are implementing your own writer, the dictionary overload takes `fields`, a `TimeTracker`, metadata and an `OutputConfig`. Pass the transform configuration and pencil decomposition for distributed fields. The metadata supplies `current_time` and `current_step` for each snapshot.

Physical scalar entries such as `fields["temperature"]` hold a local `(theta, phi, r)` array. Spectral entries such as `fields["velocity_toroidal"]` contain `"real"` and `"imag"` arrays in local spectral-pencil order. The writer packs these coefficients into the global `(spectral_mode, r)` NetCDF variables. [Writer API](api/solver.md)

### Metadata Dictionary

```julia
metadata = Dict{String,Any}(
    "current_time" => t,
    "current_step" => step,
    "current_dt" => dt,
    "Rayleigh_number" => Ra,
    "Ekman_number" => E,
    "Prandtl_number" => Pr,
    "magnetic_Prandtl" => Pm,
    "geometry" => "shell"  # or "ball"
)
```

---

## Restart Files

### [Saving and restarting a simulation](@id checkpoint-restart)

Define the model and writers in a setup file shared by both jobs. Each call to `build_model()` creates a fresh model with the same grid, physical parameters, boundary conditions and timestepper configuration. Choose a persistent checkpoint directory visible to every rank.

```julia
using GeoDynamo

build_model() = GeodynamoModel(SphericalShellGrid(lmax=8, nr=17);
                               Ek=0.01, Ra=100, include_magnetic=true)
directory = "checkpoints"
writers() = (CheckpointWriter(directory; schedule=IterationInterval(2)),)
```

In the first job, initialize the fields and run three steps. The writer creates `checkpoints/geodynamo_shell_restart_1.nc` at iteration 2.

```julia
model = build_model()
set!(model; velocity=RandomPerturbation(amplitude=1e-3, lmax=3, seed=7),
            magnetic=AnalyticIC(:dipole; amplitude=0.01))
sim = Simulation(model; Δt=1e-5, stop_iteration=3, output_writers=writers())
run!(sim)
```

In the next job, load the shared setup and pass the **directory** to `restart_from`. A fresh model selects the matching file with the newest modification time. A later absolute `stop_iteration` lets the calculation advance. Attaching the writer again continues checkpoint numbering in the same directory.

```julia
resumed = Simulation(build_model(); Δt=1e-5, stop_iteration=5,
                     restart_from=directory, output_writers=writers())
@assert resumed.model.clock.iteration == 2
run!(resumed)
@assert resumed.model.clock.iteration == 5
```

The checkpoint stores the active spectral fields, scalar source profiles, previous nonlinear terms, previous timestep, simulation time and iteration, and output counters. Conducting-core runs also save both magnetic potentials on the inner radial grid. Callbacks, writer definitions and static model settings come from the new job. Model construction initializes MPI through GeoDynamo's communicator. Restart reads and checkpoint writes are collective, including for a single rank.

The same workflow supports single-rank Metal shell runs. Use a GPU grid in the shared setup and `gpu_sync=:output` in both simulations. The writer synchronizes the device fields before saving them. In a degree-32 Case 1 check with 49 radial points, fresh CPU and Metal processes resumed at iteration 41. At iteration 44 each matched the fields, CNAB2 history and clock of its respective uninterrupted run exactly.

Older checkpoint schemas use the scalar sources configured on the model and rebuild the multistep history on the next step. When a legacy conducting-core checkpoint lacks the interior potentials, the reader warns and initializes those potentials to zero.

---

## Boundary Condition I/O

### Reading Boundary Data

```julia
using GeoDynamo.bcs

# Read from NetCDF
bc_data = read_netcdf_boundary_data("boundary_temperature.nc"; precision=Float64)

# Access fields
bc_data.values       # The boundary values
bc_data.theta        # Colatitude coordinates
bc_data.phi          # Longitude coordinates
bc_data.time         # Time values (if time-dependent)
```

### Writing Boundary Data

```julia
# Create boundary data structure
bc = create_boundary_data(
    values_array, "temperature";
    theta=theta_grid, phi=phi_grid, time=time_series,
    units="K", description="Surface temperature"
)

# Write to file
write_netcdf_boundary_data("boundary_out.nc", bc)
```

### Validating Boundary Files

```julia
# Check file structure
validate_netcdf_boundary_file("boundary.nc")

# Get file information
info = get_netcdf_file_info("boundary.nc")
println("Grid: $(info["nlat"]) × $(info["nlon"])")
println("Time-dependent: $(info["is_time_dependent"])")
```

### Boundary File Format

```
boundary_temperature.nc
├── Dimensions
│   ├── theta (nlat)
│   ├── phi (nlon)
│   └── time (ntime)  # optional
│
├── Coordinates
│   ├── theta[theta]   : 0 to π
│   ├── phi[phi]       : 0 to 2π
│   └── time[time]     : simulation times
│
└── Field
    └── temperature[theta,phi] or temperature[theta,phi,time]
```

---

## Diagnostics

### Automatic Diagnostics

History files include diagnostics for the selected fields when diagnostics are enabled.

**Scalar Field Statistics:**

| Diagnostic | Description |
|:-----------|:------------|
| `diag_temp_mean` | Mean over grid samples |
| `diag_temp_std` | Temperature standard deviation |
| `diag_temp_min`, `diag_temp_max` | Temperature extrema |

**Spectral Field Diagnostics:**

| Diagnostic | Description |
|:-----------|:------------|
| `diag_{field}_energy` | Total spectral energy |
| `diag_{field}_rms` | RMS amplitude |
| `diag_{field}_max` | Maximum coefficient magnitude |
| `diag_{field}_peak_l` | Degree with maximum energy |
| `diag_{field}_spectral_centroid` | Energy-weighted mean degree |
| `diag_{field}_low_mode_fraction` | Energy fraction in ℓ ≤ 10 |

### Run-time diagnostics

Use a scheduled callback to record additional diagnostics. The callback receives the simulation and can read its model and clock. [Solver API](api/solver.md)

---

## [MPI Parallel I/O](@id parallel-netcdf-io)

### How It Works

All MPI ranks collectively open a single NetCDF file using parallel HDF5 (MPI-IO). Each rank writes only its local pencil slice at the correct global offset. No data gathering is required.

| Field | In-memory ownership | NetCDF layout |
|:------|:--------------------|:--------------|
| Temperature and composition | The physical pencil splits latitude and radius. Longitude is local. | `(theta, phi, r)` |
| Spectral potentials | Each rank owns a block of degrees and orders and the full radial profile for those modes. | `(spectral_mode, r)`, with `l_values` and `m_values` identifying each row |
| Conducting inner-core potentials | The same angular ownership on the inner radial grid. | `(spectral_mode, r_inner)` in checkpoints |

### Runtime Check

Parallel output needs HDF5/netCDF built with MPI-IO. Whether a build has it cannot be
queried — it has to be probed by opening a collective dataset — so GeoDynamo exposes the
check rather than running it at load time (aborting at `using GeoDynamo` would break
serial-only work on a build without MPI-IO). Both forms are collective: call them on
every rank.

```julia
check_parallel_netcdf_support(comm)   # errors, with installation instructions
parallel_netcdf_available(comm)       # Bool, for degrading or skipping
```

The Windows JLLs currently ship without MPI-IO, so collective opens there fail with
NetCDF error `-114`. Linux and macOS builds normally have it.

### Verification

```julia
# Verify the shared output file exists and has correct dimensions
success, missing, info = verify_all_ranks_wrote(
    "output", hist_number;
    geometry="shell",
    expected_dims=Dict("theta" => 64, "phi" => 128, "r" => 20)
)
```

---

## Post-Processing Tools

### File Analysis Utilities

```julia
# Get available time series from output directory
times = get_time_series("output")

# Get file information
info = GeoDynamo.get_file_info("output/geodynamo_shell_hist_1.nc")
println("Time: $(info["time"]), Step: $(info["step"])")
println("Dimensions: $(info["dimensions"])")
println("Variables: $(info["variables"])")
```

### Cleanup Old Files

```julia
# Keep only last 10 time snapshots
cleanup_old_files("output", 10)
```

### Reading Output Files

Since all data is in a single file per timestep, reading is straightforward:

```julia
using NCDatasets

NCDataset("output/geodynamo_shell_hist_5.nc", "r") do ds
    temperature = Array(ds["temperature"][:, :, :])   # Full global array
    vel_tor_real = Array(ds["velocity_toroidal_real"][:, :])  # (nlm, nr)
    println("Dimensions: theta=$(ds.dim["theta"]), phi=$(ds.dim["phi"]), r=$(ds.dim["r"])")
end
```

---

## Performance

### Precision vs Size

| Precision | Bytes/Element | Relative Size |
|:----------|:--------------|:--------------|
| Float64 | 8 | 100% |
| Float32 | 4 | 50% |

With the lower-level output interface, you can choose a precision for each configuration.

```julia
history_config = with_output_precision(default_config(), Float32)
restart_config = with_output_precision(default_config(), Float64)
```

---

## Troubleshooting

### Files Not Created

```julia
# Check directory exists and is writable
mkpath(config.output_dir)
@assert isdir(config.output_dir)

# Verify parallel HDF5 is available
check_parallel_netcdf_support(MPI.COMM_WORLD)
```

### Output File Verification

```julia
success, missing, info = verify_all_ranks_wrote("output", 1;
    expected_dims=Dict("theta" => nlat, "phi" => nlon, "r" => nr))
if !success
    @warn "Output verification failed: $missing"
end
```

### Dimension Mismatches

```julia
validate_output_compatibility(field_info, shtns_config)
```

### NaN in Output

```julia
if any(isnan, temperature)
    @warn "NaN detected in temperature field!"
end
```

For a runnable simulation with scheduled output, follow the [checkpoint example](@ref checkpoint-restart). Run multi-rank jobs with a shared output directory and the [process grid](getting-started.md#Running-with-MPI) configured on every rank.

---

## Next Steps

| Goal | Resource |
|:-----|:---------|
| Configure simulation parameters | [Configuration & Parameters](configuration.md) |
| Understand time integration | [Time Integration](timestepping.md) |
| Set up boundary conditions | [Boundary Conditions](boundary-conditions.md) |
| Contribute to development | [Developer Guide](developer.md) |
