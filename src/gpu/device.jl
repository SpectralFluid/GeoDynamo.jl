# =============================================================================
# GPU Phase 0 — device capability gate + constructor (core-side interface).
# Each vendor extension supplies its device allocator and default backend.
# =============================================================================

"""
    gpu_functional([vendor]) -> Bool

Return whether a loaded GPU backend is functional. Pass `:cuda` or `:metal`
to check a particular vendor. Metal requires SHTnsKit 3.
"""
gpu_functional() = _gpu_default_backend() !== nothing
gpu_functional(vendor::Symbol) = _gpu_backend(vendor) !== nothing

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

Construct a GPU architecture using a loaded, functional CUDA or Metal backend.
Metal uses single precision on the device and requires SHTnsKit 3.
"""
function GPU()
    backend = _gpu_default_backend()
    isnothing(backend) && error(
        "GPU() requires a functional GPU backend. Load CUDA on NVIDIA hardware " *
        "or Metal with SHTnsKit 3 on Apple silicon.")
    return GPU(backend)
end

function _gpu_backend(vendor::Symbol)
    name = vendor === :cuda ? :GeoDynamoCUDAExt :
           vendor === :metal ? :GeoDynamoMetalExt :
           throw(ArgumentError("unknown GPU vendor $vendor (use :cuda or :metal)"))
    ext = Base.get_extension(@__MODULE__, name)
    return isnothing(ext) ? nothing : ext.default_backend()
end

function _gpu_default_backend()
    cuda = _gpu_backend(:cuda)
    return isnothing(cuda) ? _gpu_backend(:metal) : cuda
end
