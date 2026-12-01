#!/usr/bin/env julia
# julia --project=test/metal scripts/bench_step.jl metal 32 49
# julia --project=. scripts/bench_step.jl cpu 32 49
using Printf, Statistics
import LinearAlgebra, FFTW
include(joinpath(@__DIR__, "christensen_benchmark_case1.jl"))

function advance_benchmark_steps!(sim, steps)
    for _ in 1:steps
        time_step!(sim)
    end
    sim.gpu && gpu_synchronize()
    return nothing
end

function benchmark_case1_steps(device; lmax=32, nr=49, steps=5, samples=7)
    steps > 0 && samples > 0 || throw(ArgumentError("steps and samples must be positive"))
    architecture = device == "cpu" ? :cpu : :gpu
    if architecture === :gpu && G.gpu_backend_device() !== Symbol(device)
        error("requested $device backend is unavailable")
    end
    params = case1_parameters(; architecture, lmax, nr, dt=1e-5)
    state = initialize_case1(params)
    sim = case1_simulation(state)
    sim.gpu == (architecture === :gpu) || error("requested device timestepper is unavailable")

    advance_benchmark_steps!(sim, 6)
    times = Float64[]
    host_bytes = Float64[]
    GC.gc()
    for _ in 1:samples
        sample = @timed advance_benchmark_steps!(sim, steps)
        push!(times, 1000 * sample.time / steps)
        push!(host_bytes, sample.bytes / steps)
    end
    sync_gpu_host!(sim)
    energy = case1_energies(state)
    all(isfinite, energy) || error("nonfinite Case 1 energy")
    @printf("%s  lmax=%d  nr=%d  Julia threads=%d  %d samples × %d steps\n",
        device, lmax, nr, Threads.nthreads(), samples, steps)
    @printf("Median %.3f ms/step  range %.3f–%.3f ms/step\n",
        median(times), minimum(times), maximum(times))
    @printf("Median Julia heap allocation %.0f bytes/step\n", median(host_bytes))
    @printf("Kinetic energy %.9g  magnetic energy %.9g\n", energy.Ekin, energy.Emag)
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) <= 5 || error("usage: bench_step.jl [cpu|metal|cuda] [lmax] [nr] [steps] [samples]")
    device = get(ARGS, 1, "cpu")
    if device == "metal"
        import Metal
    elseif device == "cuda"
        import CUDA
    elseif device != "cpu"
        throw(ArgumentError("unknown device $device (use cpu, metal or cuda)"))
    end
    FFTW.set_num_threads(1)
    LinearAlgebra.BLAS.set_num_threads(1)
    benchmark_case1_steps(device; lmax=parse(Int, get(ARGS, 2, "32")),
        nr=parse(Int, get(ARGS, 3, "49")), steps=parse(Int, get(ARGS, 4, "5")),
        samples=parse(Int, get(ARGS, 5, "7")))
end
