# Compare the public drivers on the same backend, including the inputs a resumed
# step will consume. Each call to make_model must return an independent model.
function test_gpu_entry_points(make_model, arch)
    dt = 2.0^-17
    for ts in (CNAB2(), ExponentialRungeKutta2(), RungeKutta3())
        @testset "Simulation and gpu_run! with $(typeof(ts))" begin
            simulation() = Simulation(make_model(); Δt = dt, timestepper = ts,
                stop_iteration = 4, gpu = true, gpu_sync = :output)
            sim = simulation()
            direct = simulation().model.state
            for steps in (4, 2)
                for _ in 1:steps
                    time_step!(sim)
                end
                sync_gpu_host!(sim)
                gpu_run!(direct, steps; arch)
                st = sim.model.state
                @test st.step == direct.step == sim.model.clock.iteration
                @test st.time == direct.time == sim.model.clock.time
                @test st.runtime.timestep_state.step == direct.runtime.timestep_state.step
                @test st.runtime.timestep_state.time == direct.runtime.timestep_state.time
                @test st.runtime.timestep_state.previous_dt == direct.runtime.timestep_state.previous_dt == dt
                for (name, components) in (
                        (:temperature, (:spectral, :prev_nonlinear)),
                        (:composition, (:spectral, :prev_nonlinear)),
                        (:velocity, (:toroidal, :poloidal, :prev_nl_toroidal, :prev_nl_poloidal)),
                        (:magnetic, (:toroidal, :poloidal, :prev_nl_toroidal, :prev_nl_poloidal)))
                    left, right = getproperty(st.fields, name), getproperty(direct.fields, name)
                    for key in components
                        a, b = getproperty(left, key), getproperty(right, key)
                        @test parent(a.data_real) == parent(b.data_real)
                        @test parent(a.data_imag) == parent(b.data_imag)
                    end
                end
                for name in (:temperature, :composition)
                    a = getproperty(getproperty(st.fields, name), name)
                    b = getproperty(getproperty(direct.fields, name), name)
                    @test parent(a.data) == parent(b.data)
                end
                for key in (:magnetic, :current), axis in (:r_component, :θ_component, :φ_component)
                    a = getproperty(getproperty(st.fields.magnetic, key), axis)
                    b = getproperty(getproperty(direct.fields.magnetic, key), axis)
                    @test parent(a.data) == parent(b.data)
                end
            end
        end
    end
end
