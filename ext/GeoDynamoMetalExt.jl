module GeoDynamoMetalExt

import GeoDynamo as G
import KernelAbstractions
import Metal
import SHTnsKit

const MetalGPU = G.GPU{Metal.MetalBackend}

default_backend() = pkgversion(SHTnsKit) >= v"3" && Metal.functional() ? Metal.MetalBackend() : nothing

G.arch_zeros(g::MetalGPU, ::Type{T}, dims...) where {T} =
    KernelAbstractions.zeros(g.backend, T, dims...)
G.on_architecture(::MetalGPU, a) = Metal.MtlArray(a)
G._gpu_batch_sht(::Metal.MtlArray{Float32,3}) = true

const MetalBatch = Metal.MtlArray{Float32,3}

G._gpu_fft_scratch(ws::G.GPUWorkspace, field::MetalBatch) =
    G.gpu_scratch_complex!(ws, :sht_fft, field, size(field))

function vector_batch_plan(ws, sht)
    plan = get(ws.pool, :sht_vector_plan, nothing)
    if plan === nothing || plan.cfg !== sht
        plan = ws.pool[:sht_vector_plan] = SHTnsKit.SHTPlan(sht; use_rfft = true)
    end
    return plan
end

function G._gpu_vector_batch_synthesis!(vt::MetalBatch, vp::MetalBatch, sht, s, t, ws::G.GPUWorkspace)
    SHTnsKit.synthesis_sphtor_batch!(vector_batch_plan(ws, sht), vt, vp, s, t)
    return nothing
end

function G._gpu_vector_batch_analysis(sht, vt::MetalBatch, vp::MetalBatch, ref, ws::G.GPUWorkspace)
    s = G.gpu_scratch_complex!(ws, :sht_coefficients, ref, size(ref))
    t = G.gpu_scratch_complex!(ws, :sht_toroidal, ref, size(ref))
    return SHTnsKit.analysis_sphtor_batch!(vector_batch_plan(ws, sht), s, t, vt, vp)
end

# Private Metal buffers need a shared staging buffer for CPU reads. Keep its
# owner beside the host view for the lifetime of the solver workspace.
function G._host_mirror(src::Metal.MtlArray{T,N}, ws::G.GPUWorkspace, key) where {T,N}
    shared, host = get!(ws.pool, key) do
        shared = Metal.MtlArray{T,N,Metal.SharedStorage}(undef, size(src))
        (shared, unsafe_wrap(Array, shared))
    end
    size(host) == size(src) || throw(DimensionMismatch("host mirror shape changed"))
    copyto!(shared, src)
    return host::Array{T,N}
end

# Host radial factorizations and model fields may be double precision. Narrow
# only the packed solver operands at the device boundary, including scalars
# passed to broadcasts. Ordinary array transfers preserve their element type.
G._to_device(x::Float64, ::MetalGPU) = Float32(x)
G._to_device(a::AbstractArray{Float64}, ::MetalGPU) = Metal.MtlArray{Float32}(a)
G._to_device(a::AbstractArray{ComplexF64}, ::MetalGPU) = Metal.MtlArray{ComplexF32}(a)

function __init__()
    isnothing(default_backend()) && return
    G.gpu_backend_device() === :cuda && return
    G.register_gpu_backend!(;
        available = true, device = :metal,
        scalar_synthesis = (cfg, a; real_output = true) ->
            SHTnsKit.synthesis(cfg, Metal.mtl(a); real_output),
        scalar_analysis = (cfg, f; real_output = true) ->
            SHTnsKit.analysis(cfg, Metal.mtl(f)),
        vector_synthesis = (cfg, s, t; real_output = true) ->
            SHTnsKit.synthesis_sphtor(cfg, Metal.mtl(s), Metal.mtl(t); real_output),
        vector_analysis = (cfg, vt, vp) ->
            SHTnsKit.analysis_sphtor(cfg, Metal.mtl(vt), Metal.mtl(vp)))
end

end
