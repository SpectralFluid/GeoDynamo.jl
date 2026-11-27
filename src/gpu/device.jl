# =============================================================================
# GPU Phase 0 — device capability gate + constructor (core-side interface).
# CUDA-specific behaviour is provided by ext/GeoDynamoCUDAExt.jl when CUDA loads.
# =============================================================================

"""
    gpu_functional() -> Bool

`true` only when a CUDA-capable GPU is present AND the `GeoDynamoCUDAExt`
extension is loaded (i.e. `CUDA.functional()`).  `false` otherwise, including on
machines with no GPU.  Use this to gate GPU code paths and tests.
"""
gpu_functional() = _gpu_default_backend() !== nothing

"""
    gpu_synchronize()

Block until all queued GPU work completes.  No-op when no GPU backend is active.
"""
function gpu_synchronize()
    backend = _gpu_default_backend()
    isnothing(backend) || KernelAbstractions.synchronize(backend)
    return nothing
end

"""
    GPU() -> GPU

Construct a `GPU` architecture bound to the default functional GPU backend.
Errors if no GPU backend is available (CUDA extension not loaded / no device).
"""
function GPU()
    backend = _gpu_default_backend()
    isnothing(backend) && error(
        "GPU() requires a functional CUDA GPU and the GeoDynamoCUDAExt extension " *
        "(load CUDA.jl on a machine with a CUDA device).")
    return GPU(backend)
end

function _gpu_default_backend()
    ext = Base.get_extension(@__MODULE__, :GeoDynamoCUDAExt)
    return isnothing(ext) ? nothing : ext.default_backend()
end
