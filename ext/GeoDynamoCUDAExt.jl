module GeoDynamoCUDAExt

using GeoDynamo
using CUDA
using GPUArrays
using GPUArraysCore
using KernelAbstractions
import Adapt
import SHTnsKit

GeoDynamo.arch_zeros(g::GeoDynamo.GPU{CUDA.CUDABackend}, ::Type{T}, dims...) where {T} =
    KernelAbstractions.zeros(g.backend, T, dims...)

GeoDynamo.on_architecture(::GeoDynamo.GPU{CUDA.CUDABackend}, a) = Adapt.adapt(CUDA.CuArray, a)
GeoDynamo._gpu_batch_sht(::CUDA.CuArray{T,3}) where {T<:Union{Float32,Float64}} = true

default_backend() = CUDA.functional() ? CUDA.CUDABackend() : nothing

function __init__()
    available = CUDA.functional()
    !available && GeoDynamo.gpu_backend_available() && return
    GeoDynamo.register_gpu_backend!(
        available=available,
        device=:cuda,
        scalar_synthesis=(cfg, coeffs; real_output::Bool=true) ->
            SHTnsKit.gpu_synthesis_safe(
                cfg,
                coeffs;
                device=SHTnsKit.GPU(),
                real_output=real_output,
            ),
        scalar_analysis=(cfg, spatial; real_output::Bool=true) ->
            SHTnsKit.gpu_analysis_safe(
                cfg,
                spatial;
                device=SHTnsKit.GPU(),
            ),
        vector_synthesis=(cfg, sph_coeffs, tor_coeffs; real_output::Bool=true) ->
            SHTnsKit.gpu_synthesis_sphtor(
                cfg,
                sph_coeffs,
                tor_coeffs;
                device=SHTnsKit.GPU(),
                real_output=real_output,
            ),
        vector_analysis=(cfg, vtheta, vphi) ->
            SHTnsKit.gpu_analysis_sphtor(
                cfg,
                vtheta,
                vphi;
                device=SHTnsKit.GPU(),
            ),
    )

    return nothing
end

end
