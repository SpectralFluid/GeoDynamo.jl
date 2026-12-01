# Christensen et al. (2001), Case 1, equations (9)–(12), (17)–(18) and Table 2.
# https://www.ipgp.fr/~aubert/benchmark.pdf
# Run with julia --project=. scripts/christensen_benchmark_case1.jl smoke|full [cpu|metal|cuda]
using GeoDynamo
using FFTW: rfft
using MPI

const G = GeoDynamo
const R_I = 7 / 13
const R_O = 20 / 13
const V_S = (4π / 3) * (R_O^3 - R_I^3)
const E_CASE1 = 1e-3
const PM_CASE1 = 5.0
# Standard insulating solution as tabulated by Matsui et al. (2016), Table C2,
# with the uncertainties from Christensen et al. (2001), Table 4.
# https://doi.org/10.1002/2015GC006159
const REF = (Ekin=30.773, Emag=626.41, T=0.37338, uφ=-7.6250, Bθ=-4.9289, ω=-3.1017)
const TOL = (Ekin=0.020, Emag=0.40, T=0.00040, uφ=0.0060, Bθ=0.0060, ω=0.0040)

function case1_parameters(; mode::Symbol=:smoke, architecture::Symbol=:cpu, nr=mode === :full ? 65 : 17,
        lmax=mode === :full ? 64 : 8, dt=mode === :full ? 1e-5 : 2e-5)
    mode in (:smoke, :full) || throw(ArgumentError("mode must be :smoke or :full"))
    nr >= 9 && isodd(nr) || throw(ArgumentError("use an odd nr ≥ 9 to sample mid-depth"))
    lmax >= 4 || throw(ArgumentError("the initial perturbation requires lmax ≥ 4"))
    isfinite(dt) && dt > 0 || throw(ArgumentError("dt must be positive and finite"))
    # With viscous units in the paper, t_paper=Pm*t, u_paper=u/Pm and B_paper=√2*B.
    # Dividing their momentum equation by 2 and changing units gives the factors
    # below. The solver uses g ∝ r and the paper uses g ∝ r/r_o.
    min_nlat = (3lmax)÷2 + 1
    nlat = isodd(min_nlat) ? min_nlat : min_nlat+1  # include the equator
    return G.SolverParameters(; architecture, geometry=:shell, radius_ratio=R_I/R_O,
        nr=nr, nr_inner=max(2, nr÷4), lmax=lmax, mmax=lmax,
        nlat=nlat, nlon=nextprod((2,3,5), 3lmax+1), Ek=E_CASE1/2, Ra=100/(2R_O),
        Pr=1.0, Pm=PM_CASE1, include_magnetic=true, include_composition=false,
        magnetic_inner_bc=:insulating, timestep=dt, timestepper=G.CNAB2(),
        velocity_bcs=G.BoundaryConditions(inner=G.NoSlip(), outer=G.NoSlip()),
        temperature_bcs=G.BoundaryConditions(inner=G.FixedTemperature(1.0),
            outer=G.FixedTemperature(0.0)))
end

# Companion nonmagnetic case uses the same buoyancy and rotation in viscous units.
const REF_CASE0 = (Ekin=58.348, T=0.42812, uφ=-10.157, ω=0.18241)
function case0_parameters(; kwargs...)
    p = case1_parameters(; kwargs...)
    return G.SolverParameters(; (k => getfield(p, k) for k in fieldnames(typeof(p)))...,
        Pm=1.0, include_magnetic=false)
end

christensen_temperature_perturbation(r, θ, φ; A=0.1) =
    (210A / sqrt(17920π)) * (1 - (2r-R_I-R_O)^2)^3 * sin(θ)^4 * cos(4φ)

function case1_mode(f, l, m)
    G.local_spectral_storage_slot(f.config, G.get_mode_index(f.config, l, m))
end

function initialize_case1(params)
    MPI.Initialized() || MPI.Init()
    state = G.initialize_solver_state(Float64; params)
    G.initialize_solver_fields!(state)
    (; velocity, magnetic, temperature) = state.fields
    for f in (velocity.toroidal, velocity.poloidal, magnetic.toroidal, magnetic.poloidal,
            temperature.spectral)
        fill!(f.data_real, 0)
        fill!(f.data_imag, 0)
    end
    r = view(state.runtime.outer_core_domain.r, :, 4)
    function set_mode!(f, l, m, values)
        slot = case1_mode(f, l, m)
        isnothing(slot) || (view(parent(f.data_real), slot, :) .= values)
    end
    # Orthonormal complex harmonics, with both signs of m represented by a
    # single stored coefficient. B_r = l(l+1)P/r² and B_φ = T ∂θY for m=0.
    set_mode!(temperature.spectral, 0, 0, @. sqrt(4π) * (R_O * R_I/r - R_I))
    set_mode!(temperature.spectral, 4, 4, @. 0.1 * (1 - (2r-R_I-R_O)^2)^3)
    set_mode!(magnetic.poloidal, 1, 0,
        @. (5/8) * (8R_O - 6r - 2R_I^4/r^3) * r^2 / (2sqrt(3/(4π))*sqrt(2)))
    set_mode!(magnetic.toroidal, 2, 0,
        @. -10sin(π*(r-R_I)) / (3sqrt(5/(4π))*sqrt(2)))
    return state
end

function case1_energies(state)
    dom = state.runtime.outer_core_domain
    return (Ekin=G.compute_kinetic_energy(state.fields.velocity, dom)/(V_S*PM_CASE1^2),
        Emag=2G.compute_magnetic_energy(state.fields.magnetic, dom)/(V_S*E_CASE1*PM_CASE1))
end

# Recover the band-limited values between longitude nodes. All ranks contribute
# their share of the equatorial ring before finding its positive-slope zero.
function case1_point(state)
    (; velocity, magnetic, temperature) = state.fields
    dom = state.runtime.outer_core_domain
    cfg = velocity.toroidal.config
    G.refresh_velocity_physical_fields!(velocity, dom)
    G.refresh_magnetic_physical_fields!(magnetic, dom)
    G.sync_output_physical_scalars!(state)
    rings = zeros(cfg.nlon, 4)
    θrange, φrange, rrange = ntuple(d -> G.local_range(cfg.pencils.r, d), 3)
    θmid, rmid = (cfg.nlat+1)÷2, (dom.N+1)÷2
    if θmid in θrange && rmid in rrange
        θ, k = θmid-first(θrange)+1, rmid-first(rrange)+1
        fields = (velocity.velocity.r_component, temperature.temperature,
            velocity.velocity.φ_component, magnetic.magnetic.θ_component)
        for (j, f) in enumerate(fields)
            rings[φrange, j] .= view(parent(f.data), θ, :, k)
        end
    end
    MPI.Allreduce!(rings, MPI.SUM, G.get_comm())
    cross = findfirst(i -> rings[i, 1] <= 0 < rings[mod1(i+1, cfg.nlon), 1], 1:cfg.nlon)
    isnothing(cross) && return (T=NaN, uφ=NaN, Bθ=NaN)
    coeff = rfft(rings, 1) ./ cfg.nlon
    sample(j, φ) = real(coeff[1,j]) + 2sum(real(coeff[m+1,j]*cis(m*φ)) for m in 1:cfg.mmax)
    lo, hi = 2π*(cross-1)/cfg.nlon, 2π*cross/cfg.nlon
    for _ in 1:48
        mid = (lo+hi)/2
        if sample(1, mid) > 0
            hi = mid
        else
            lo = mid
        end
    end
    φ = (lo+hi)/2
    return (T=sample(2, φ), uφ=sample(3, φ)/PM_CASE1, Bθ=sqrt(2)*sample(4, φ))
end

function case1_phase_coefficient(state)
    f = state.fields.temperature.spectral
    k = (state.parameters.nr+1)÷2
    slot = case1_mode(f, 4, 4)
    z = isnothing(slot) ? 0.0im : complex(parent(f.data_real)[slot,k], parent(f.data_imag)[slot,k])
    return MPI.Allreduce(z, MPI.SUM, G.get_comm())
end

function case1_simulation(state)
    p = state.parameters
    grid = G.SphericalShellGrid(state.backend.architecture; p.lmax, p.mmax, p.nlat,
        p.nlon, p.nr, p.nr_inner, r_inner=R_I, r_outer=R_O)
    model = G.GeodynamoModel(state, grid, G.Clock(time=state.time, iteration=state.step))
    return G.Simulation(model; dt=p.timestep, timestepper=p.timestepper, gpu_sync=:output)
end

function run_case1(; mode::Symbol=:smoke, dt=mode === :full ? 1e-5 : 2e-5, steps=mode === :full ? ceil(Int,15/(PM_CASE1*dt)) : 10,
        check=mode === :full, kwargs...)
    steps >= 1 || throw(ArgumentError("steps must be positive"))
    params = case1_parameters(; mode, dt, kwargs...)
    check && steps*dt*PM_CASE1 < 15-1e-12 && throw(ArgumentError("full comparison requires 15 viscous times"))
    state = initialize_case1(params)
    simulation = case1_simulation(state)
    # Measure terminal drift over at most 0.05 viscous times to resolve the phase of m=4.
    drift_steps = clamp(round(Int, 0.05/(dt*PM_CASE1)), 1, steps)
    z0 = case1_phase_coefficient(state)
    for step in 1:steps
        G.time_step!(simulation)
        if step == steps - drift_steps
            G.sync_gpu_host!(simulation)
            z0 = case1_phase_coefficient(state)
        end
    end
    G.sync_gpu_host!(simulation)
    z1 = case1_phase_coefficient(state)
    ω = iszero(z0*z1) ? NaN : -angle(z1*conj(z0))/(4*PM_CASE1*dt*drift_steps)
    result = (; case1_energies(state)..., case1_point(state)..., ω)
    G.get_rank() == 0 && @info "Christensen Case 1" mode steps viscous_time=PM_CASE1*state.time result
    all(isfinite, values(result)) || error("Nonfinite Case 1 diagnostics: $result")
    if check
        failures = [k for k in keys(REF) if abs(result[k]-REF[k]) > TOL[k]]
        isempty(failures) || error("Case 1 outside published tolerances for $failures: measured $result, reference $REF")
    end
    return state
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) <= 2 || error("usage: christensen_benchmark_case1.jl [smoke|full] [cpu|metal|cuda]")
    device = get(ARGS, 2, "cpu")
    if device == "metal"
        import Metal
    elseif device == "cuda"
        import CUDA
    elseif device != "cpu"
        throw(ArgumentError("unknown device $device (use cpu, metal or cuda)"))
    end
    run_case1(; mode=Symbol(get(ARGS, 1, "smoke")), architecture=device == "cpu" ? :cpu : :gpu)
end
