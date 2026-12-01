# GPU programming

For a simulation on Apple Metal or NVIDIA CUDA, load the vendor package, construct a `GPU()` grid, and use the usual `Simulation` and `run!` interface. The configuration guide lists supported geometries, boundary conditions, timesteppers and device precisions. [GPU setup](@ref gpu-backend) · [Timestep timings](@ref case1-performance)

## Selecting and synchronizing a device

`gpu_functional` checks whether a vendor backend is ready. `gpu_synchronize` waits for queued work to finish, which is needed when timing kernels. `sync_gpu_host!` copies the simulation fields back to the host for inspection between steps.

```@docs
GeoDynamo.GPU
GeoDynamo.gpu_functional
GeoDynamo.gpu_synchronize
GeoDynamo.sync_gpu_host!
GeoDynamo.arch_zeros
GeoDynamo.on_architecture
```

## Lower-level timestepping

`Simulation` builds and caches its device state automatically. The functions below expose the same packed state, individual integration steps, and transfer operations to callers that manage their own time loop.

Both `Simulation` and `gpu_run!(solver_state, nsteps)` select the device step from the configured timestepper. A simulation retains the packed operators and tracks whether the host fields need synchronization. The lower-level driver synchronizes the evolved fields before returning. Direct calls with an unsupported configuration raise an error before the first step.

```@docs
GeoDynamo.build_gpu_solver_state
GeoDynamo.gpu_to_device
GeoDynamo.gpu_solver_step!
GeoDynamo.gpu_cb3_solver_step!
GeoDynamo.build_gpu_erk2_state
GeoDynamo.gpu_erk2_solver_step!
GeoDynamo.sync_gpu_state_to_cpu!
GeoDynamo.gpu_run!
```
