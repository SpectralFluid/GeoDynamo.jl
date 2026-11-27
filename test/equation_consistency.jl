module EquationConsistencyTests
using GeoDynamo, LinearAlgebra, MPI, Test
const G = GeoDynamo
MPI.Initialized() || MPI.Init()

radii(model) = view(model.state.runtime.outer_core_domain.r, :, 4)
function local_profile(field, l, m, imag=false)
    slot = G.local_spectral_storage_slot(field.config, G.get_mode_index(field.config, l, m))
    isnothing(slot) && return nothing
    return view(parent(imag ? field.data_imag : field.data_real), slot, :)
end
function set_profile!(field, l, m, values; imag=false)
    p = local_profile(field, l, m, imag)
    isnothing(p) || (p .= values)
end
function profile(field, l, m=0; imag=false)
    p = local_profile(field, l, m, imag)
    return MPI.Allreduce(isnothing(p) ? zeros(size(field.data_real, 3)) : collect(p), +, G.get_comm())
end

function shell(; lmax=5, wall=FixedTemperature(0.0), kwargs...)
    model = GeodynamoModel(SphericalShellGrid(; lmax, nr=20, nr_inner=6);
        Ek=0.01, Pm=5, Pr=2, Sc=4, Ra=1, RaC=0,
        temperature_bcs=BoundaryConditions(inner=wall, outer=wall), kwargs...)
    set!(model; velocity=ZeroIC(), temperature=ZeroIC())
    isnothing(model.magnetic) || set!(model; magnetic=ZeroIC())
    isnothing(model.composition) || set!(model; composition=ZeroIC())
    return model
end

@testset "Momentum mass, diffusivities and Coriolis acceleration" begin
    for scheme in (CNAB2(), ExponentialRungeKutta2(), RungeKutta3())
        m = shell(include_magnetic=true, include_composition=true)
        r = radii(m)
        a, b = extrema(r)
        h = @. (r-a)*(b-r)
        dh = @. a+b-2r
        f = h.^2
        # Degree-one radial Laplacian of f. Double zeros satisfy all scalar walls.
        lap = @. 2dh^2 - 4h + 4h*dh/r - 2f/r^2
        fields = (m.velocity.toroidal, m.magnetic.toroidal, m.temperature.spectral, m.composition.spectral)
        for field in fields
            set_profile!(field, 1, 0, f)
        end
        dt = 2e-7
        time_step!(Simulation(m; Δt=dt, timestepper=scheme, gpu=false))
        k = 5:length(r)-4
        for (field, diffusivity) in zip(fields, (5.0, 1.0, 2.5, 1.25))
            derivative = (profile(field, 1) .- f) ./ dt
            @test dot(derivative[k], lap[k])/sum(abs2, lap[k]) ≈ diffusivity rtol=5e-4
        end

        m = shell()
        P = 0.01 .* f
        dP = @. 0.02*h*dh
        set_profile!(m.velocity.poloidal, 1, 0, P)
        # The toroidal l=2 force from an axisymmetric meridional l=1 flow is purely Coriolis.
        force = @. -sqrt(3/5)/3 * (dP/r - 2P/r^2)
        dt = 1e-8
        time_step!(Simulation(m; Δt=dt, timestepper=scheme, gpu=false))
        acceleration = profile(m.velocity.toroidal, 2) ./ dt
        @test dot(acceleration[k], force[k])/sum(abs2, force[k]) ≈ 5/0.01 rtol=2e-4
    end
end

@testset "Analytic forces and public nonlinear routines" begin
    m = shell(include_magnetic=true, include_composition=true, compositional_source=2)
    r = radii(m)
    dom = m.state.runtime.outer_core_domain
    n1, n2 = sqrt(3/(4π)), sqrt(5/(4π))
    k = 4:length(r)-3
    # B = s*z e_φ in cylindrical coordinates. Its Lorentz force has curl -2s*z e_φ.
    set_profile!(m.magnetic.toroidal, 2, 0, @. -r^2/(3n2))
    G.compute_solver_nonlinear_terms!(m.state)
    @test profile(m.velocity.nl_poloidal, 2)[k] ≈ (2 .* r.^3 ./ (3n2))[k] rtol=1e-9
    set!(m; magnetic=ZeroIC())
    set_profile!(m.velocity.toroidal, 2, 0, @. -r^2/(3n2))
    G.compute_solver_nonlinear_terms!(m.state)
    @test profile(m.velocity.nl_poloidal, 2)[k] ≈ (-2 .* r.^3 .* (0.01/5) ./ (3n2))[k] rtol=1e-9

    # Rigid rotation of an axial field yields zero induction and a pure-gradient momentum force.
    set!(m; velocity=ZeroIC())
    set_profile!(m.velocity.toroidal, 1, 0, -r ./ n1)
    set_profile!(m.magnetic.poloidal, 1, 0, r.^2 ./ (2n1))
    set_profile!(m.composition.spectral, 2, 0, 1)   # RaC=0 makes this tracer passive
    G.compute_solver_nonlinear_terms!(m.state)
    @test maximum(abs, profile(m.velocity.nl_poloidal, 2)[k]) < 1e-10
    @test maximum(abs, profile(m.magnetic.nl_toroidal, 2)[k]) < 1e-10
    G.compute_magnetic_nonlinear!(m.magnetic, m.velocity, dom, m.state.runtime.inner_core_domain; geometry=:shell)
    G.compute_velocity_nonlinear!(m.velocity, nothing, nothing, nothing, dom; geometry=:shell)
    @test maximum(abs, profile(m.magnetic.nl_toroidal, 2)[k]) < 1e-10
    @test maximum(abs, profile(m.velocity.nl_poloidal, 2)[k]) < 1e-10
    # Change the spectral velocity directly. Differential rotation winds the
    # uniform axial field into -r Ω′/(3 n₂) in the toroidal degree-two mode.
    a, b = extrema(r)
    set_profile!(m.velocity.toroidal, 1, 0, @. -r*(r-a)*(b-r)/n1)
    G.compute_magnetic_nonlinear!(m.magnetic, m.velocity, dom, m.state.runtime.inner_core_domain; geometry=:shell)
    @test profile(m.magnetic.nl_toroidal, 2)[k] ≈ (-r .* (a+b .- 2r) ./ (3n2))[k] rtol=1e-8
    G.compute_magnetic_nonlinear!(m.magnetic, nothing, dom, m.state.runtime.inner_core_domain; geometry=:shell)
    @test iszero(profile(m.magnetic.nl_toroidal, 2))
    ws = G.create_gradient_workspace(Float64, m.state.runtime.shtns_config, dom)
    G.compute_composition_nonlinear!(m.composition, m.velocity, dom, ws; geometry=:shell)
    @test profile(m.composition.nonlinear, 0) ≈ fill(2sqrt(4π), length(r))
    ball = GeodynamoModel(SphericalBallGrid(lmax=4, nr=16); RaC=7)
    @test ball.state.parameters.RaC == 7
end

@testset "CNAB2 integrates a linear source across a timestep change" begin
    m = shell(wall=FixedFlux(0.0), internal_heating=0.0)
    time_step!(m, 0.1)
    m.temperature.internal_sources .= m.clock.time
    time_step!(m, 0.2)
    @test profile(m.temperature.spectral, 0) ./ sqrt(4π) ≈ fill(0.04, length(radii(m)))
end

@testset "Default angular grids de-alias quadratic advection" begin
    L = 4
    m = shell(lmax=L)
    shape(θ, φ) = sin(θ)^L * cos(L*φ)
    set!(m; temperature=(r, θ, φ) -> shape(θ, φ))
    r = radii(m)
    a, b = extrema(r)
    k = length(r)÷2
    r0 = r[k]
    envelope(r) = ((r-a)*(b-r)/((r0-a)*(b-r0)))^2
    for imag in (false, true)
        z = profile(m.temperature.spectral, L, L; imag)[k]
        set_profile!(m.velocity.poloidal, L, L, r0^2*z/(L*(L+1)) .* envelope.(r); imag)
    end
    set!(m; temperature=(r, θ, φ) -> (r-r0)*envelope(r)*shape(θ, φ))
    G.compute_solver_nonlinear_terms!(m.state)
    # At r0, -u⋅∇T = -shape², with azimuthal orders 0 and 2L only.
    out = m.temperature.nonlinear
    @test abs(profile(out, 0)[k]) > 0.1
    for l in 1:L, ord in 1:l
        @test abs(complex(profile(out, l, ord)[k], profile(out, l, ord; imag=true)[k])) < 1e-12
    end
    for grid in (m.grid, SphericalBallGrid(lmax=5, nr=16))
        @test 2grid.nlat-1 >= 3grid.lmax && grid.nlon > 3grid.mmax
    end
end
end
