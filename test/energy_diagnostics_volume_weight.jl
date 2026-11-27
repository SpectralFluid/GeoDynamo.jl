using Test
using GeoDynamo
using MPI

MPI.Initialized() || MPI.Init()

# The solver energy diagnostic (compute_total_energy! → report_energy_conservation)
# must report the physical volume-integral energy E = ½∫|f|² dV, NOT a raw
# count-weighted sum over grid points. The verified per-field reference is
# compute_kinetic_energy / compute_magnetic_energy (spectral: angular integral via
# l(l+1) Parseval, radial via r²·integration_weights). The buggy version summed
# the physical arrays with uniform (==1) weight.
#
# Contract: with temperature and composition zeroed, the recorded total energy
# must equal compute_kinetic_energy + compute_magnetic_energy.

function _seed_smooth!(field)
    sr = parent(field.data_real)
    nr = size(sr, 3)
    cfg = field.config
    for lm in 1:cfg.nlm
        slot = GeoDynamo.local_spectral_storage_slot(cfg, lm)
        slot === nothing && continue
        for r in 1:nr
            GeoDynamo.set_local_spectral_value!(sr, slot, r,
                sin(pi * (r - 1) / (nr - 1)) * 1e-3 / lm)
        end
    end
    return field
end

@testset "solver energy diagnostic is the volume integral (matches verified energies)" begin
    params = GeoDynamo.SolverParameters(
        geometry = :shell, lmax = 4, mmax = 4, nlat = 10, nlon = 20, nr = 12,
        nr_inner = 4, radial_bandwidth = 3, radius_ratio = 0.35,
        Ek = 1e-3, Ra = 1e4, Pm = 1.0, Pr = 1.0, timestep = 1e-4,
        include_magnetic = true, include_composition = true,
        timestepper = GeoDynamo.CNAB2(),
    )
    st = GeoDynamo.initialize_solver_state(Float64; params)
    GeoDynamo.initialize_solver_fields!(st)

    # Zero temperature + composition so total = kinetic + magnetic only.
    for f in (st.fields.temperature.spectral, st.fields.composition.spectral)
        parent(f.data_real) .= 0.0
        parent(f.data_imag) .= 0.0
    end
    # Seed nonzero, non-uniform velocity + magnetic so the weighting matters.
    _seed_smooth!(st.fields.velocity.toroidal)
    _seed_smooth!(st.fields.velocity.poloidal)
    _seed_smooth!(st.fields.magnetic.toroidal)
    _seed_smooth!(st.fields.magnetic.poloidal)

    dom = st.backend.outer_core_domain
    expected = GeoDynamo.compute_kinetic_energy(st.fields.velocity, dom) +
               GeoDynamo.compute_magnetic_energy(st.fields.magnetic, dom)

    GeoDynamo.compute_total_energy!(st)
    @test expected > 0
    if MPI.Comm_rank(GeoDynamo.get_comm()) == 0
        @test last(st.energy_tracker.total_energy) ≈ expected rtol = 1e-10
    else
        @test isempty(st.energy_tracker.total_energy)
    end
end

@testset "Poloidal energy equals the physical volume integral" begin
    g = SphericalShellGrid(lmax = 4, nr = 24, nlat = 12, nlon = 16, nr_inner = 6)
    m = GeodynamoModel(g; include_magnetic = true)
    set!(m; magnetic = AnalyticIC(:uniform_field; direction = :z, amplitude = 1.0))
    dom = m.state.backend.outer_core_domain
    cfg = m.state.backend.shtns_config
    energy = GeoDynamo.compute_magnetic_energy(m.magnetic, dom)
    @test energy ≈ (2π / 3) * (dom.r[end, 4]^3 - dom.r[1, 4]^3) rtol = 1e-11

    set!(m; velocity = RandomPerturbation(amplitude = 0.001, lmax = 4, seed = 43))
    v = m.velocity.velocity
    GeoDynamo.vector_spectral_to_physical!(m.velocity.toroidal, m.velocity.poloidal, v; domain = dom)
    vr, vt, vp = map(f -> parent(f.data), (v.r_component, v.θ_component, v.φ_component))
    tr, pr, rr = v.r_component.pencil.axes_local
    integral = sum((abs2(vr[i,j,k]) + abs2(vt[i,j,k]) + abs2(vp[i,j,k])) *
        cfg.gauss_weights[t] * (π / cfg.nlon) * dom.r[r, 4]^2 * dom.integration_weights[r]
        for (k,r) in enumerate(rr), j in eachindex(pr), (i,t) in enumerate(tr))
    @test GeoDynamo.compute_kinetic_energy(m.velocity, dom) ≈
        MPI.Allreduce(integral, MPI.SUM, GeoDynamo.get_comm()) rtol = 1e-10
end
