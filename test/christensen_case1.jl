module ChristensenCase1Tests
using Test
include(joinpath(@__DIR__, "..", "scripts", "christensen_benchmark_case1.jl"))

@testset "Christensen Case 1 initial field and MagIC transient" begin
    state = initialize_case1(case1_parameters(nr=33, lmax=16, dt=2e-5))
    dom = state.runtime.outer_core_domain
    (; temperature, magnetic) = state.fields
    cfg = temperature.spectral.config
    G.refresh_magnetic_physical_fields!(magnetic, dom)
    G.sync_output_physical_scalars!(state)
    θrange, φrange, rrange = ntuple(d -> G.local_range(cfg.pencils.r, d), 3)
    err = zeros(4)
    for (k, kr) in enumerate(rrange), (j, jφ) in enumerate(φrange), (i, iθ) in enumerate(θrange)
        r, θ, φ = dom.r[kr,4], cfg.theta_grid[iθ], cfg.phi_grid[jφ]
        b = magnetic.magnetic
        actual = (parent(temperature.temperature.data)[i,j,k],
            sqrt(2)*parent(b.r_component.data)[i,j,k],
            sqrt(2)*parent(b.θ_component.data)[i,j,k], sqrt(2)*parent(b.φ_component.data)[i,j,k])
        expected = (R_O*R_I/r - R_I + christensen_temperature_perturbation(r, θ, φ),
            (5/8)*(8R_O - 6r - 2R_I^4/r^3)*cos(θ),
            (5/8)*(9r - 8R_O - R_I^4/r^3)*sin(θ), 5sin(π*(r-R_I))*sin(2θ))
        for c in eachindex(err)
            err[c] = max(err[c], abs(actual[c]-expected[c]))
        end
    end
    @test maximum(MPI.Allreduce(err, MPI.MAX, G.get_comm())) < 1e-6
    # MagIC's degree-16, nr=33 Case 1 reference. Columns 2 and 3 sum to
    # shell-integrated energy. Times and values below use the paper's units.
    # https://github.com/magic-sph/magic/tree/ec661ed4fc8412c2cfbb756e4856226a72f882bc/samples/dynamo_benchmark
    initial = case1_energies(state)
    @test initial.Ekin == 0
    @test initial.Emag ≈ 1215.40266 rtol=1e-7
    for _ in 1:200
        G.solver_step!(state)
    end
    @test state.time * PM_CASE1 ≈ 0.02
    transient = case1_energies(state)
    @test transient.Ekin ≈ 36.02483 rtol=0.01
    @test transient.Emag ≈ 1065.03794 rtol=0.003
    @test all(isfinite, case1_point(state))
    @test_throws ArgumentError run_case1(mode=:full, steps=1)
end
end
