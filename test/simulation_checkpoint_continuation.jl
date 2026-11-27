using Test, GeoDynamo, MPI, NCDatasets

@testset "Field initialization, implicit precision and weight" begin
    gridopts = (; lmax = 4, mmax = 4, nlat = 12, nlon = 16, nr = 16)
    for grid in (SphericalShellGrid(; gridopts..., nr_inner = 6), SphericalBallGrid(; gridopts...))
        m = GeodynamoModel(grid; T = Float32, Ek = 0.01, Ra = 10,
            include_magnetic = true, include_composition = true, internal_heating = 3)
        set!(m; velocity = RandomPerturbation(amplitude = 0.001, lmax = 3, seed = 7))
        set!(m; velocity = ZeroIC(), magnetic = ZeroIC(), composition = 2)
        @test all(iszero, parent(m.velocity.toroidal.data_real))
        @test MPI.Allreduce(any(!iszero, parent(m.temperature.spectral.data_real)), |, GeoDynamo.get_comm())
        @test all(iszero, parent(m.magnetic.poloidal.data_real))
        set!(m; temperature = ZeroIC(), composition = ZeroIC())
        @test all(iszero, parent(m.temperature.temperature.data))
        @test all(iszero, parent(m.composition.spectral.data_real))
        @test all(==(3f0), m.temperature.internal_sources)
        sim = Simulation(m; Δt = m.state.parameters.timestep, implicit_theta = 1, gpu = false)
        for mat in values(m.state.implicit_matrices)
            @test mat.theta == 1.0
            @test eltype(first(mat.system_matrices).data) == Float32
        end
        time_step!(sim)
        @test m.clock.iteration == 1
        @test m.clock.last_dt == Float32(sim.dt)
        @test all(isfinite, parent(m.temperature.spectral.data_real))
    end
end

@testset "Checkpoint continuity and shared schedules" begin
    for schedule in (TimeInterval(1.0), WallTimeInterval(1.0))
        ctx = GeoDynamo._ScheduleContext(1.0, 1, 1.0)
        @test GeoDynamo._scheduled(schedule, ctx)
        @test GeoDynamo._scheduled(schedule, ctx)
        @test !GeoDynamo._scheduled(schedule, GeoDynamo._ScheduleContext(1.1, 2, 1.1))
    end
    comm = GeoDynamo.output_comm()
    rank = MPI.Comm_rank(comm)
    grid = SphericalShellGrid(lmax = 4, mmax = 4, nlat = 12, nlon = 16, nr = 16, nr_inner = 6)
    model() = GeodynamoModel(grid; Ek = 0.01, Ra = 100, include_magnetic = true,
        magnetic_inner_bc = :conducting_inner_core, include_composition = true,
        internal_heating = r -> 1 + r, compositional_source = 2)
    if isnothing(GeoDynamo.parallel_netcdf_probe(comm))
        dir = MPI.bcast(rank == 0 ? mktempdir() : "", comm; root = 0)
        dt = 1e-5
        # Exercise both the pencil solver and the dense device path on CPU arrays.
        for gpu in (MPI.Comm_size(comm) == 1 ? (false, true) : (false,))
            path = joinpath(dir, "checkpoint-$gpu")
            m = model()
            set!(m; velocity = RandomPerturbation(amplitude = 1e-3, lmax = 3, seed = 42))
            m.temperature.internal_sources .+= 0.25  # live source differs from configuration
            shared = SpecifiedTimes(2dt, 3dt)
            calls = Int[]
            checkpoint = CheckpointWriter(path; schedule = shared)
            sim = Simulation(m; Δt = dt, gpu, gpu_sync = :output, callbacks = (
                    a = Callback(_ -> push!(calls, 1), shared),
                    b = Callback(_ -> push!(calls, 2), shared)),
                output_writers = (checkpoint,))
            for _ in 1:3
                time_step!(sim)
            end
            @test calls == [1, 2, 1, 2]
            @test checkpoint._tracker[].restart_count == 2
            resumed = Simulation(model(); Δt = dt, restart_from = path, gpu, gpu_sync = :output)
            @test resumed.model.clock.last_dt == dt
            @test resumed.model.clock.iteration == m.clock.iteration
            snapshot(s) = GeoDynamo.extract_all_fields(s.model.state)
            before = snapshot(sim)
            @test snapshot(resumed) == before
            damaged = merge(before, Dict("composition_sources" => zeros(2),
                "temperature_sources" => zero(before["temperature_sources"])))
            @test_throws DimensionMismatch GeoDynamo.restore_fields_from_restart!(resumed.model.state, damaged)
            @test snapshot(resumed) == before
            @test MPI.Allreduce(maximum(abs, before["magnetic_poloidal_ic"]["real"]), MPI.MAX, comm) > 0
            @test !before["needs_ab2_bootstrap"]
            @test before["last_timestep"] == dt
            # Resume the same checkpoint at a different step size. Both dense and
            # pencil paths must use the old interval for their first AB2 update.
            changed = Simulation(model(); Δt = 1.5dt, restart_from = path, gpu, gpu_sync = :output)
            changed_reference = Simulation(model(); Δt = dt, restart_from = path, gpu, gpu_sync = :output)
            changed_reference.dt = 1.5dt
            time_step!(changed)
            time_step!(changed_reference)
            if gpu
                GeoDynamo._gpu_sync_host!(changed)
                GeoDynamo._gpu_sync_host!(changed_reference)
            end
            @test snapshot(changed) == snapshot(changed_reference)
            @test snapshot(changed)["last_timestep"] == 1.5dt
            time_step!(sim)
            time_step!(resumed)
            if gpu
                GeoDynamo._gpu_sync_host!(sim)
                GeoDynamo._gpu_sync_host!(resumed)
            end
            @test snapshot(resumed) == snapshot(sim)
        end

        # The previous schema stored only the main fields. Read a real file
        # with that schema and verify the configured source and AB2 fallback.
        m = model()
        GeoDynamo.initialize_fields!(m.state)
        cfg = GeoDynamo.default_config()
        path = joinpath(dir, "legacy")
        cfg = GeoDynamo.OutputConfig(GeoDynamo.PHYSICAL_ONLY, path, "geodynamo",
            false, false, false, Float32, -1, false, 0., 0., Inf, 1e-10)
        tracker = GeoDynamo.create_time_tracker(cfg)
        md = Dict{String, Any}("current_time" => 0.1, "current_step" => 20)
        sht = m.state.runtime.shtns_config
        fields = GeoDynamo.extract_all_fields(m.state; include_restart = false)
        write_legacy() = GeoDynamo.write_restart!(fields, tracker, md, cfg, sht.pencils; shtns_config = sht)
        info = GeoDynamo.extract_field_info(fields, sht, sht.pencils)
        @test length(info.r) == info.nr == grid.nr
        write_legacy()
        @test_throws Exception write_legacy()  # same restart number, no clobber
        sim = Simulation(model(); Δt = dt, restart_from = path)
        @test sim.model.clock.iteration == 20
        @test sim.model.state.runtime.timestep_state.needs_ab2_bootstrap
        @test sim.model.temperature.internal_sources == m.temperature.internal_sources
        @test sim.model.composition.internal_sources == m.composition.internal_sources
        @test GeoDynamo.extract_all_fields(sim.model.state; include_restart = false) == fields

        # Existing numbered histories and grids survive a refused write, byte for byte.
        cfg = GeoDynamo.OutputConfig(GeoDynamo.MIXED_FIELDS, path, "geodynamo",
            true, true, false, Float64, -1, false, 0., Inf, Inf, 1e-10)
        for kind in ("grid", "hist_1")
            target = joinpath(path, "geodynamo_shell_$(kind).nc")
            rank == 0 && write(target, "preserve me")
            MPI.Barrier(comm)
            tracker = GeoDynamo.create_time_tracker(cfg)
            tracker.grid_file_written = kind == "hist_1"
            @test_throws Exception GeoDynamo.write_fields!(fields, tracker, md, cfg, sht, sht.pencils)
            @test read(target, String) == "preserve me"
            @test tracker.output_count == 0
        end
    end
end
