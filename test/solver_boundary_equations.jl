module SolverBoundaryEquations
using GeoDynamo, MPI, Test
const G = GeoDynamo
const B = G.bcs
const Topo = B.topography
const zero_walls = BoundaryConditions(inner = FixedTemperature(0.0), outer = FixedTemperature(0.0))

function mode_profile(field, l, m)
    spec = field.spectral
    slot = G.local_spectral_storage_slot(spec.config, G.get_mode_index(spec.config, l, m))
    re, im = zeros(field.domain.N), zeros(field.domain.N)
    if slot !== nothing
        G.gather_local_radial_profile!(re, im, parent(spec.data_real), parent(spec.data_imag),
            slot, spec.pencil.axes_local[3])
    end
    return MPI.Allreduce(complex.(re, im), +, G.mpi_comm())
end

function prescribe!(field, kind, inner, outer; time = 0.0)
    @test B.validate_boundary_compatibility(inner, outer, inner.field_type)
    set = B.BoundaryConditionSet(inner, outer, inner.field_type, kind, 0.0)
    walls = B.ProgrammaticBoundarySet(set, B.DIRICHLET, B.DIRICHLET)
    apply! = kind == G.TEMPERATURE ? B.apply_temperature_boundaries! : B.apply_composition_boundaries!
    apply!(field, walls; time)
end

@testset "Time-dependent temperature and composition on the evolved fields" begin
    for ts in (CNAB2(), ExponentialRungeKutta2(), RungeKutta3())
        model = GeodynamoModel(SphericalShellGrid(lmax = 4, nr = 17); Ek = 0.1, Ra = 1,
            RaC = 0, include_magnetic = false, include_composition = true,
            temperature_bcs = zero_walls, composition_bcs = zero_walls)
        set!(model; temperature = ZeroIC(), composition = ZeroIC(), velocity = ZeroIC())
        cfg = model.temperature.config
        dt = 1e-4
        pattern = [1 + sin(θ) * sin(φ) for θ in cfg.theta_grid, φ in cfg.phi_grid]
        z = zero(pattern)
        # A static inner wall and a changing outer wall exercise independent sampling.
        for (field, kind, name, scale) in ((model.temperature, G.TEMPERATURE, "temperature", 1),
                (model.composition, G.COMPOSITION, "composition", -2))
            inner = B.create_boundary_data(z, name)
            outer = B.create_boundary_data(cat(z, scale * pattern, scale * pattern / 2; dims = 3),
                name; time = [0.0, dt, 2dt])
            prescribe!(field, kind, inner, outer)
        end
        sim = Simulation(model; Δt = dt, stop_iteration = 3, timestepper = ts)
        # The orthonormal Y₁¹ convention gives sin(θ)sin(φ) a purely imaginary coefficient.
        spec = B.shtns_physical_to_spectral(pattern, cfg; return_complex = true)
        i11 = G.get_mode_index(cfg, 1, 1)
        @test abs(imag(spec[i11])) > 1
        for amplitude in (1.0, 0.5, 0.5)
            time_step!(sim)
            for (field, scale) in ((model.temperature, 1), (model.composition, -2))
                mean_mode = mode_profile(field, 0, 0)
                sine_mode = mode_profile(field, 1, 1)
                @test mean_mode[1] ≈ 0 atol=1e-12
                @test sine_mode[1] ≈ 0 atol=1e-12
                @test mean_mode[end] ≈ scale * amplitude * sqrt(4π) atol=1e-11
                @test sine_mode[end] ≈ scale * amplitude * spec[i11] atol=1e-11
            end
        end
    end
end

@testset "Mixed scalar walls enforce a complex prescribed flux" begin
    dt = 1e-5
    for ts in (CNAB2(), ExponentialRungeKutta2(), RungeKutta3())
        model = GeodynamoModel(SphericalShellGrid(lmax = 4, nr = 17); Ek = 0.1, Ra = 1,
            include_composition = true, Pr = 2, Sc = 3,
            temperature_bcs = BoundaryConditions(inner = FixedFlux(0.0), outer = FixedTemperature(0.0)),
            composition_bcs = BoundaryConditions(inner = FixedTemperature(0.0), outer = FixedFlux(0.0)))
        set!(model; temperature = ZeroIC(), composition = ZeroIC(), velocity = ZeroIC())
        sim = Simulation(model; Δt = dt, timestepper = ts)
        cases = ((model.temperature, 1, 0.3 - 0.2im), (model.composition, 2, -0.4 + 0.1im))
        for (field, side, target) in cases
            mode = G.get_mode_index(field.config, 2, 1)
            re, im = B.scalar_boundary_rows(field)
            re[side, mode], im[side, mode] = real(target), imag(target)
        end
        time_step!(sim)
        for (field, side, target) in cases
            profile = mode_profile(field, 2, 1)
            endpoints = (firstindex(profile), lastindex(profile))
            flux_row, value_row = endpoints[side], endpoints[3 - side]
            derivative = complex.(field.∂r * real.(profile), field.∂r * imag.(profile))
            @test derivative[flux_row] ≈ target atol=1e-10
            @test abs(profile[value_row]) < 1e-12
        end
    end
end

@testset "ERK2 midpoint wall forces the interior" begin
    model = GeodynamoModel(SphericalShellGrid(lmax = 4, nr = 17); Ek = 0.1, Ra = 1,
        include_magnetic = false, temperature_bcs = zero_walls)
    set!(model; temperature = ZeroIC(), velocity = ZeroIC())
    cfg = model.temperature.config
    z = zeros(cfg.nlat, cfg.nlon)
    dt = 1e-4
    inner = B.create_boundary_data(z, "temperature")
    outer = B.create_boundary_data(cat(z, z .+ 1, z; dims = 3), "temperature";
        time = [0.0, dt / 2, dt])
    prescribe!(model.temperature, G.TEMPERATURE, inner, outer)
    time_step!(Simulation(model; Δt = dt, stop_iteration = 1, timestepper = ExponentialRungeKutta2()))
    profile = mode_profile(model.temperature, 0, 0)
    @test real(profile[end-1]) > 1e-5
    @test abs(profile[end]) < 1e-12
end

@testset "Thermal topography uses complex phase and shell radii" begin
    mktempdir() do dir
        path = joinpath(dir, "surface.nc")
        surface = Topo.create_spherical_harmonic_topography(2, -1, 1.0, 1.0, OUTER_BOUNDARY; lmax = 2)
        surface.coeffs_real[Topo.lm_to_index(2, 1, 2)] = 0.75
        Topo.save_topography_to_file(surface, path)
        ε = 0.01
        for T in (Float64, Float32)
            model = GeodynamoModel(SphericalShellGrid(lmax = 4, nr = 17); T, Ra = 1, Ek = 0.1,
                include_magnetic = false, temperature_bcs = zero_walls, topography_enabled = true,
                topography_epsilon = ε, topography_degree = 2, icb_topography_file = path,
                ocb_topography_file = path, include_topography_velocity = false,
                include_topography_magnetic = false)
            ri, ro = extrema(model.state.runtime.outer_core_domain.r[:, 4])
            @test model.state.topography.data.icb.radius ≈ ri
            @test model.state.topography.data.cmb.radius ≈ ro
            set!(model; temperature = (r, θ, φ) -> r - ro, velocity = ZeroIC())
            field = model.temperature
            i = G.get_mode_index(field.config, 2, 1)
            correction = -ε * Topo.get_coefficient(surface, 2, 1)
            expected = correction
            if T === Float64
                # Loaded spectral walls have a separate pair of solver-owned rows.
                base = 0.02 - 0.03im
                base_real = zeros(2, field.config.nlm)
                base_imag = zero(base_real)
                base_real[:, i] .= real(base)
                base_imag[:, i] .= imag(base)
                B.store_bc_in_field!(field, B.SpectralBoundaryCoefficients(
                    base_real, base_imag, field.config.nlm, "", :spectral))
                expected += base
            end
            # The one-sided derivative subtracts adjacent radial samples in field precision.
            rtol = T === Float32 ? 5e-5 : 1e-11
            for repeat in 1:2
                G.apply_solver_topography!(model.state)
                bc = G.get_bc_vectors(field)
                @test complex(bc.inner_real[i], bc.inner_imag[i]) ≈ expected rtol=rtol
                @test complex(bc.outer_real[i], bc.outer_imag[i]) ≈ expected rtol=rtol
            end
            time_step!(Simulation(model; Δt = 1e-5, stop_iteration = 1, timestepper = CNAB2()))
            @test mode_profile(field, 2, 1)[end] ≈ expected rtol=rtol

            if T === Float64
                # Replace the base after the first correction, keeping the same surface.
                set!(model; temperature = (r, θ, φ) -> r - ro)
                cfg = field.config
                z = zeros(cfg.nlat, cfg.nlon)
                inner = B.create_boundary_data(z, "temperature")
                outer = B.create_boundary_data(cat(z, z .+ 2; dims = 3), "temperature"; time = [0.0, 1.0])
                prescribe!(field, G.TEMPERATURE, inner, outer)
                G.prepare_solver_boundaries!(model.state, 1.0)
                bc = G.get_bc_vectors(field)
                i00 = G.get_mode_index(cfg, 0, 0)
                @test bc.outer_real[i00] ≈ 2sqrt(4π)
                sample = field.boundary_interpolation_cache.outer_sample
                G.prepare_solver_boundaries!(model.state, 1.0)
                @test field.boundary_interpolation_cache.outer_sample === sample
                outer.values[:, :, 2] .= 3
                G.prepare_solver_boundaries!(model.state, 1.0)
                @test bc.outer_real[i00] ≈ 3sqrt(4π)
                @test complex(bc.outer_real[i], bc.outer_imag[i]) ≈ correction rtol=rtol
            end
        end

        # h = T = Y₁⁰. Integration by parts gives ∫ |∇ΩY₁⁰|² dΩ = 2.
        dipole = Topo.create_spherical_harmonic_topography(1, 0, 1.0, 1.0, OUTER_BOUNDARY; lmax = 1)
        Topo.save_topography_to_file(dipole, path)
        model = GeodynamoModel(SphericalShellGrid(lmax = 4, nr = 17); Ek = 0.1, Ra = 1,
            include_magnetic = false, topography_enabled = true, topography_epsilon = ε,
            topography_degree = 1, ocb_topography_file = path, include_topography_velocity = false,
            include_topography_magnetic = false, include_topography_shift_terms = false,
            temperature_bcs = BoundaryConditions(inner = FixedTemperature(0.0), outer = FixedFlux(0.0)))
        set!(model; temperature = (r, θ, φ) -> sqrt(3 / (4π)) * cos(θ))
        G.apply_solver_topography!(model.state)
        rb = model.state.runtime.outer_core_domain.r[end, 4]
        i = G.get_mode_index(model.temperature.config, 0, 0)
        expected_flux = 2ε / (sqrt(4π) * rb^2)
        @test G.get_bc_vectors(model.temperature).outer_real[i] ≈ expected_flux rtol=1e-10
        time_step!(Simulation(model; Δt = 1e-5, stop_iteration = 1, timestepper = CNAB2()))
        gradient = model.temperature.∂r * real.(mode_profile(model.temperature, 0, 0))
        @test gradient[end] ≈ expected_flux rtol=1e-9
    end
end
end
