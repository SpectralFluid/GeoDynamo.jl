# Selection and construction are shared by Simulation and gpu_run!(::SolverState).
_gpu_step_function(::CNAB2, erk) = gpu_solver_step!
_gpu_step_function(::RungeKutta3, erk) = gpu_cb3_solver_step!
_gpu_step_function(::ExponentialRungeKutta2, erk) = state -> gpu_erk2_solver_step!(state, erk)
_gpu_step_function(ts, erk) = nothing

function _gpu_device_step(ts, erk)
    step! = _gpu_step_function(ts, erk)
    isnothing(step!) && error("No GPU step is implemented for $(typeof(ts)).")
    return step!
end

"""
    _gpu_field_has_time_dependent_bc(field) -> Bool

Whether `field` carries a loaded `BoundaryConditionSet` whose inner or outer data
varies in time. `nothing` (disabled field) and fields without boundary-file support
are both `false`.
"""
function _gpu_field_has_time_dependent_bc(field)
    field === nothing && return false
    hasproperty(field, :boundary_condition_set) || return false
    set = field.boundary_condition_set
    set === nothing && return false
    return set.inner_boundary.is_time_dependent || set.outer_boundary.is_time_dependent
end

function _gpu_support_reason(st, ts = st.parameters.timestepper)
    isnothing(_gpu_step_function(ts, nothing)) && return "No GPU step is implemented for $(typeof(ts))."
    ranks = get_nprocs()
    ranks == 1 || return "The dense GPU solver is single-rank only (got $ranks MPI ranks)."
    p = st.parameters
    p.geometry === :shell || return "The GPU solver supports only :shell geometry (got $(p.geometry))."
    st.topography.config.enabled && return "Topography coupling requires CPU stepping."
    for name in (:temperature, :composition, :velocity, :magnetic)
        if _gpu_field_has_time_dependent_bc(getproperty(st.fields, name))
            return "Time-dependent boundary conditions on $name require CPU stepping."
        end
    end
    if st.fields.magnetic !== nothing
        if p.magnetic_inner_bc === :conducting_inner_core || st.magnetic_ic_admittance !== nothing
            ts isa CNAB2 || return "A conducting inner core requires CNAB2 on the GPU."
        elseif p.magnetic_inner_bc !== :insulating
            return "Unsupported GPU magnetic inner boundary $(p.magnetic_inner_bc)."
        end
    end
    return nothing
end

function _validate_gpu_solver_state(st)
    reason = _gpu_support_reason(st)
    isnothing(reason) || error(reason)
    return nothing
end

function _gpu_history_ready(state, dt)
    ts = state.runtime.timestep_state
    return state.is_initialized && state.step > 0 && dt == state.parameters.timestep &&
        (!_solver_uses_two_step_history(state.parameters.timestepper) ||
         (!ts.needs_ab2_bootstrap && ts.previous_dt == dt))
end

function _prepare_gpu_step(st, arch, host_bundle = build_gpu_solver_state(st))
    ts = st.parameters.timestepper
    erk = ts isa ExponentialRungeKutta2 ? build_gpu_erk2_state(st) : nothing
    bundle = host_bundle
    if !(arch isa CPU)
        bundle = gpu_to_device(host_bundle, arch)
        isnothing(erk) || (erk = gpu_to_device(erk, arch))
    end
    return bundle, _gpu_device_step(ts, erk)
end

# A simulation replaces this object as a unit when rebuilding timestep-dependent
# operators. Dispatch on the concrete execution type before entering the solver.
mutable struct GPUExecution{B,F,TS,I}
    bundle::B
    step!::F
    timestepper::TS
    inputs::I
    dt::Float64
    sync::Symbol
    dirty::Bool
end

GPUExecution(sync::Symbol) = GPUExecution(nothing, nothing, nothing, nothing, 0.0, sync, false)

_gpu_wall_snapshot(field) = map(copy, bcs.scalar_boundary_rows(field))
_gpu_scalar_snapshot(::Nothing) = nothing
_gpu_scalar_snapshot(field) = (source = copy(field.internal_sources), walls = _gpu_wall_snapshot(field))

function GPUExecution(st, sync::Symbol)
    bundle, step! = _prepare_gpu_step(st, st.backend.architecture)
    ts = st.parameters.timestepper
    fields = st.fields
    inputs = (temperature = _gpu_scalar_snapshot(fields.temperature),
        composition = _gpu_scalar_snapshot(fields.composition),
        toroidal_walls = ts isa ExponentialRungeKutta2 ? _gpu_wall_snapshot(fields.velocity.toroidal) : nothing)
    return GPUExecution(bundle, step!, ts, inputs, st.parameters.timestep, sync, false)
end

function _check_gpu_walls(field, walls, name)
    bcs.scalar_boundary_rows(field) == walls || error(
        "GPU solver path: the $name boundary endpoint values changed after the device bundle was built. Rebuild the Simulation to apply them.")
end

_check_gpu_scalar(::Nothing, ::Nothing, name) = nothing
function _check_gpu_scalar(field, snapshot, name)
    field.internal_sources == snapshot.source || error(
        "GPU solver path: the $name internal-source profile changed after the device bundle was built. Rebuild the Simulation to apply it.")
    _check_gpu_walls(field, snapshot.walls, name)
end

function _advance_gpu!(execution::GPUExecution, st)
    _validate_gpu_solver_state(st)
    st.parameters.timestepper == execution.timestepper || error(
        "The timestepper changed after the device bundle was built. Rebuild the Simulation to select it.")
    _check_gpu_scalar(st.fields.temperature, execution.inputs.temperature, :temperature)
    _check_gpu_scalar(st.fields.composition, execution.inputs.composition, :composition)
    walls = execution.inputs.toroidal_walls
    isnothing(walls) || _check_gpu_walls(st.fields.velocity.toroidal, walls, :velocity_toroidal)
    st.runtime.timestep_state.step = st.step + 1
    execution.step!(execution.bundle)
    execution.dirty = true
    return nothing
end

function _sync_gpu_execution!(execution::GPUExecution, st)
    if execution.dirty
        sync_gpu_state_to_cpu!(st, execution.bundle)
        execution.dirty = false
    end
    return nothing
end
