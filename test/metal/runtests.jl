using GeoDynamo, Test
import Metal

Metal.functional() || error("Metal tests require an Apple GPU")
Metal.allowscalar(false)
@assert GeoDynamo.gpu_functional(:metal)
@assert Metal.MtlArray(zeros(Float32, 1)) isa Metal.MtlArray{Float32,1,Metal.PrivateStorage}

function shell_model(arch; inner = :insulating, T = Float64)
    grid = SphericalShellGrid(arch; lmax = 6, nr = 13)
    model = GeodynamoModel(grid; T, Ek = 0.01, Ra = 100, Pm = 2,
        include_magnetic = true, include_composition = true, magnetic_inner_bc = inner)
    set!(model; velocity = RandomPerturbation(amplitude = 1e-3, lmax = 3, seed = 7),
        magnetic = RandomPerturbation(amplitude = 2e-3, lmax = 3, seed = 11),
        temperature = (r, θ, φ) -> 1-r + 0.01sin(θ)*cos(φ),
        composition = (r, θ, φ) -> 0.01r*sin(θ)*sin(φ))
    return model
end

function spectra(model)
    f = model.state.fields
    fields = (f.temperature.spectral, f.composition.spectral, f.velocity.toroidal,
        f.velocity.poloidal, f.magnetic.toroidal, f.magnetic.poloidal)
    return map(x -> complex.(parent(x.data_real), parent(x.data_imag)), fields)
end

include(joinpath(@__DIR__, "..", "gpu_entry_point_parity.jl"))
test_gpu_entry_points(() -> shell_model(GPU()), GPU())

@testset "Metal shell time integration" begin
    for (stepper, inner, T) in ((CNAB2(), :insulating, Float64),
            (ExponentialRungeKutta2(), :insulating, Float64), (RungeKutta3(), :insulating, Float64),
            (CNAB2(), :conducting_inner_core, Float64), (CNAB2(), :insulating, Float32),
            (ExponentialRungeKutta2(), :insulating, Float32), (RungeKutta3(), :insulating, Float32))
        @testset "$(typeof(stepper)), $inner, $T" begin
            reference = Simulation(shell_model(CPU(); inner, T); Δt = 1e-5,
                timestepper = stepper, stop_iteration = 6)
            device = Simulation(shell_model(GPU(); inner, T); Δt = 1e-5,
                timestepper = stepper, stop_iteration = 6, gpu_sync = :output)
            run!(reference)
            run!(device)
            @test device.gpu
            @test device._gpu.bundle.temperature.spec_r isa Metal.MtlArray{Float32}
            @test device.model.clock.time == reference.model.clock.time
            for (result, expected) in zip(spectra(device.model), spectra(reference.model))
                @test isapprox(result, expected; rtol = 3e-4, atol = 3e-8)
            end
            if inner === :conducting_inner_core
                for key in (:poloidal_ic, :toroidal_ic)
                    result = getproperty(device.model.magnetic, key)
                    expected = getproperty(reference.model.magnetic, key)
                    @test parent(result.data_real) ≈ parent(expected.data_real) atol=3e-8 rtol=3e-4
                    @test parent(result.data_imag) ≈ parent(expected.data_imag) atol=3e-8 rtol=3e-4
                end
            end
            # run! has warmed both the step and the host mirrors, including the inner core.
            before = copy(Metal.alloc_stats)
            time_step!(device)
            sync_gpu_host!(device)
            Metal.synchronize()
            @test (Metal.alloc_stats - before).alloc_count == 0
        end
    end
end

@testset "Metal scalar and vector transforms" begin
    cfg = GeoDynamo.create_shtnskit_config(
        lmax=4, mmax=4, nlat=12, nlon=24, nr=3, device=:metal)
    @test GeoDynamo.gpu_backend_device() === :metal
    @test GeoDynamo.get_backend(GeoDynamo.transform_arch(cfg)) isa Metal.MetalBackend
    s = zeros(ComplexF64, 5, 5)
    t = zeros(ComplexF64, 5, 5)
    s[3, 2] = 0.25 - 0.5im
    t[4, 1] = 0.75
    field = GeoDynamo.gpu_scalar_synthesis(cfg.sht_config, s)
    @test field isa Metal.MtlArray{Float32}
    @test Array(GeoDynamo.gpu_scalar_analysis(cfg.sht_config, field)) ≈ s atol=3e-7
    vθ, vφ = GeoDynamo.gpu_vector_synthesis(cfg.sht_config, s, t)
    @test vθ isa Metal.MtlArray{Float32} && vφ isa Metal.MtlArray{Float32}
    sr, tr = GeoDynamo.gpu_vector_analysis(cfg.sht_config, vθ, vφ)
    @test Array(sr) ≈ s atol=3e-7
    @test Array(tr) ≈ t atol=3e-7
end

@testset "Batched radial transforms on an odd longitude grid" begin
    lmax, mmax, nr = 4, 2, 3
    cfg = GeoDynamo.create_shtnskit_config(; lmax, mmax, nlat=9, nlon=15, nr, device=:metal)
    s = zeros(ComplexF32, lmax+1, mmax+1, nr)
    t = similar(s)
    fill!(t, 0)
    for k in 1:nr
        s[3, 2, k] = k * (0.25f0 - 0.5f0im)
        t[4, 3, k] = (4 - k) * (0.5f0 + 0.125f0im)
    end
    arch, ws = GPU(), GeoDynamo.GPUWorkspace()
    spec(a) = field_to_device(arch, (real.(a), imag.(a)), cfg, nr)
    physical() = allocate_gpu_physical_field(Float32, arch, cfg, nr)
    pol, tor = spec(s), spec(t)
    vr, vt, vp = physical(), physical(), physical()
    recovered = allocate_gpu_spectral_field(ComplexF32, arch, cfg, nr)
    GeoDynamo.gpu_scalar_spectral_to_physical!(vr, pol, cfg; ws)
    GeoDynamo.gpu_scalar_physical_to_spectral!(recovered, vr, cfg; ws)
    @test complex.(Array(recovered.data_real), Array(recovered.data_imag)) ≈ s atol=2e-6

    one_l = on_architecture(arch, ones(Float32, lmax+1))
    one_r = on_architecture(arch, ones(Float32, nr))
    d1 = on_architecture(arch, ones(Float32, 1, nr))
    # Exercise both neighboring radial levels and distinct radial/degree
    # scale factors in the solenoidal synthesis.
    band = Float32[0 1 1; 2 2 2; -1 -1 0]
    rinv = Float32[1, 0.75, 0.5]
    lfac = Float32[l*(l+1) for l in 0:lmax]
    dev(x) = on_architecture(arch, x)
    GeoDynamo.gpu_vector_spectral_to_physical!(vr, vt, vp, tor, pol, cfg,
        dev(lfac), dev(rinv.^2), dev(band), dev(rinv), 1; ws)
    radial, theta, phi = Array(vr.data), Array(vt.data), Array(vp.data)
    for k in 1:nr
        dp = 2s[:, :, k]
        k > 1 && (dp .-= s[:, :, k-1])
        k < nr && (dp .+= s[:, :, k+1])
        ref_t, ref_p = GeoDynamo.SHTnsKit.synthesis_sphtor(cfg.sht_config,
            ComplexF64.(dp .* rinv[k]), ComplexF64.(t[:, :, k]); real_output=true)
        q = ComplexF64.(s[:, :, k] .* lfac .* rinv[k]^2)
        ref_r = GeoDynamo.SHTnsKit.synthesis(cfg.sht_config, q; real_output=true)
        @test radial[:, :, k] ≈ ref_r atol=3e-6
        @test theta[:, :, k] ≈ ref_t atol=3e-6
        @test phi[:, :, k] ≈ ref_p atol=3e-6
    end

    GeoDynamo.gpu_vector_spectral_to_physical!(vr, vt, vp, tor, pol, cfg, one_l,
        one_r, d1, one_r, 0; raw_spheroidal=true, ws)
    theta, phi = Array(vt.data), Array(vp.data)
    for k in 1:nr
        ref_t, ref_p = GeoDynamo.SHTnsKit.synthesis_sphtor(cfg.sht_config,
            ComplexF64.(s[:, :, k]), ComplexF64.(t[:, :, k]); real_output=true)
        @test maximum(abs, theta[:, :, k] .- ref_t) <= 3e-6
        @test maximum(abs, phi[:, :, k] .- ref_p) <= 3e-6
    end
    GeoDynamo.gpu_vector_physical_to_spectral!(tor, pol, vt, vp, cfg; raw_spheroidal=true, ws)
    @test complex.(Array(pol.data_real), Array(pol.data_imag)) ≈ s atol=3e-6
    @test complex.(Array(tor.data_real), Array(tor.data_imag)) ≈ t atol=3e-6

    Metal.synchronize()
    before = copy(Metal.alloc_stats)
    GeoDynamo.gpu_vector_spectral_to_physical!(vr, vt, vp, tor, pol, cfg, one_l,
        one_r, d1, one_r, 0; raw_spheroidal=true, ws)
    GeoDynamo.gpu_vector_physical_to_spectral!(tor, pol, vt, vp, cfg; raw_spheroidal=true, ws)
    GeoDynamo.gpu_scalar_physical_to_spectral!(recovered, vr, cfg; ws)
    Metal.synchronize()
    @test (Metal.alloc_stats - before).alloc_count == 0
end

@testset "Poloidal endpoint correction on Metal" begin
    nl, nm, nr = 4, 3, 7
    inner = Float32[-1.5, 2, -0.5, 0, 0, 0, 0]
    outer = -reverse(inner)
    x = Float32.(0:nr-1)
    h1 = repeat(transpose(x), nl, 1)
    h2 = repeat(transpose(x.^2), nl, 1)
    M = zeros(Float32, 2, 2, nl)
    for l in 2:nl-1
        M[:, :, l] .= [inner outer]' * [x x.^2]
    end
    pt = reshape(sin.(Float32.(1:nl*nm*nr)), nl, nm, nr)
    result = similar(Metal.MtlArray(pt))
    GeoDynamo._gpu_correct_poloidal_endpoints!(result, Metal.MtlArray(pt),
        Metal.MtlArray(inner), Metal.MtlArray(outer), Metal.MtlArray(M),
        Metal.MtlArray(h1), Metal.MtlArray(h2))
    recovered = Array(result)
    @test all(iszero, recovered[1, :, :])
    @test recovered[end, :, :] == pt[end, :, :]
    for l in 2:nl-1, m in 1:nm
        p = pt[l, m, :]
        weights = Float64.(M[:, :, l]) \ (-[inner outer]' * Float64.(p))
        @test recovered[l, m, :] ≈ p + [x x.^2] * weights atol=4e-6
    end
end

@testset "Metal checkpoint continuation" begin
    mktempdir() do path
        dt = 1e-5
        writer = CheckpointWriter(path; schedule = SpecifiedTimes(3dt))
        sim = Simulation(shell_model(GPU()); Δt = dt, gpu_sync = :output,
            output_writers = (writer,))
        for _ in 1:3
            time_step!(sim)
        end
        resumed = Simulation(shell_model(GPU()); Δt = dt, gpu_sync = :output,
            restart_from = path)
        @test resumed.model.clock.iteration == 3
        for run in (sim, resumed)
            time_step!(run)
            sync_gpu_host!(run)
        end
        @test spectra(sim.model) == spectra(resumed.model)
    end
end

module MetalCase1Tests
using Test
include(joinpath(@__DIR__, "..", "..", "scripts", "christensen_benchmark_case1.jl"))

@testset "Metal Case 1 transient against MagIC" begin
    state = run_case1(; architecture=:gpu, nr=33, lmax=16, dt=2e-5, steps=200)
    energy = case1_energies(state)
    @test state.time * PM_CASE1 ≈ 0.02
    @test energy.Ekin ≈ 36.02483 rtol=0.01
    @test energy.Emag ≈ 1065.03794 rtol=0.003
end
end
