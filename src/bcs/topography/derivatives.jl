# ================================================================================
# Boundary Derivative Cache Utilities
# ================================================================================

"""
    BoundaryDerivativeCache{T}

Cache of boundary values and radial derivatives for a spectral field.
All values are stored for m >= 0 (SHTnsKit triangular indexing) and
are expanded to negative m using conjugate symmetry.

`config` is retained for compatibility with the field that produced the cache.
Reads use the cache's canonical m-major layout directly.
"""
struct BoundaryDerivativeCache{T <: AbstractFloat, C, V <: AbstractVector{Complex{T}}}
    lmax::Int
    mmax::Int
    nlm::Int
    config::C
    value_inner::V
    value_outer::V
    d1_inner::V
    d1_outer::V
    d2_inner::Union{V, Nothing}
    d2_outer::Union{V, Nothing}
end


function BoundaryDerivativeCache{T}(lmax::Int, mmax::Int, nlm::Int, config::C,
        value_inner, value_outer, d1_inner, d1_outer, d2_inner, d2_outer) where {T, C}
    return BoundaryDerivativeCache{T, C, typeof(value_inner)}(
        lmax, mmax, nlm, config,
        value_inner, value_outer, d1_inner, d1_outer, d2_inner, d2_outer)
end

function _boundary_derivative_workspace(config, ::Type{T}, second) where {T}
    traces = zeros(Complex{T}, config.nlm, second ? 6 : 4)
    cache = BoundaryDerivativeCache{T}(config.lmax, config.mmax, config.nlm, config,
        view(traces, :, 1), view(traces, :, 2), view(traces, :, 3), view(traces, :, 4),
        second ? view(traces, :, 5) : nothing, second ? view(traces, :, 6) : nothing)
    return (traces, cache)
end

"""
    compute_boundary_derivative_cache(field, ∂r, ∂²r, domain; workspaces=nothing)

Compute the two boundary values and endpoint stencil derivatives. Each rank
contributes its owned radial samples and modes to a single reduction.
"""
function compute_boundary_derivative_cache(field, ∂r, ∂²r, domain; workspaces = nothing)
    T = eltype(parent(field.data_real))
    second = ∂²r !== nothing
    work = if workspaces === nothing
        _boundary_derivative_workspace(field.config, T, second)
    else
        w = get(workspaces, field, nothing)
        if w === nothing || size(w[1]) != (field.config.nlm, second ? 6 : 4) || w[2].config !== field.config
            w = workspaces[field] = _boundary_derivative_workspace(field.config, T, second)
        end
        w
    end
    return _fill_boundary_traces!(work, field, ∂r, ∂²r, domain.N)
end

@inline function _endpoint_derivative(re, im, slot, radial, row, op)
    bw = op.bandwidth
    value::Complex{eltype(re)} = 0
    @inbounds for j in max(first(radial), row - bw):min(last(radial), row + bw)
        k = j - first(radial) + 1
        value += op.data[bw + 1 + row - j, j] * complex(re[slot, k], im[slot, k])
    end
    return value
end

function _fill_boundary_traces!(work, field, ∂r, ∂²r, nr)
    traces, cache = work
    fill!(traces, 0)
    re, im = parent(field.data_real), parent(field.data_imag)
    owned = field.pencil.axes_local[3]
    local_nr = min(length(owned), size(re, 3), size(im, 3))
    radial = first(owned):min(nr, first(owned) + local_nr - 1)
    @inbounds for mode in 1:cache.nlm
        slot = local_spectral_storage_slot(field.config, mode)
        slot === nothing && continue
        for (side, row) in enumerate((1, nr))
            if row in radial
                k = row - first(radial) + 1
                traces[mode, side] = complex(re[slot, k], im[slot, k])
            end
            traces[mode, 2 + side] = _endpoint_derivative(re, im, slot, radial, row, ∂r)
            if ∂²r !== nothing
                traces[mode, 4 + side] = _endpoint_derivative(re, im, slot, radial, row, ∂²r)
            end
        end
    end
    comm = get_comm()
    MPI.Comm_size(comm) > 1 && MPI.Allreduce!(traces, MPI.SUM, comm)
    return cache
end

# Canonical m-major mode index of (l, m) for a full triangular layout
# (m in 0:mmax, l in m:lmax) — matches the SHTnsKit config's mode ordering. Used as
# cache reads without consulting the global config-to-index lookup table.
@inline function _canonical_mode_index(l::Int, m::Int, lmax::Int)
    return m * (lmax + 1) - (m * (m - 1)) ÷ 2 + (l - m + 1)
end

@inline function _cache_index(cache::BoundaryDerivativeCache, l::Int, m::Int)
    if l > cache.lmax || abs(m) > l || abs(m) > cache.mmax
        return 0
    end
    # The cache is FILLED in canonical m-major order (compute_boundary_derivative_cache
    # writes values_inner[lm_idx] for lm_idx in 1:nlm via local_spectral_storage_slot).
    # Read with the matching canonical index — lm_to_index is l-major and would scramble
    # modes (e.g. lmax=4: (l=2,m=1) is canonical index 7 but lm_to_index gives 5).
    return _canonical_mode_index(l, abs(m), cache.lmax)
end

function _apply_m_conjugate(val::Complex{T}, m::Int) where {T}
    if m >= 0
        return val
    end
    phase = iseven(-m) ? one(T) : -one(T)
    return phase * conj(val)
end

function get_cache_value(cache::BoundaryDerivativeCache{T},
        l::Int, m::Int,
        location::BoundaryLocation) where {T}
    idx = _cache_index(cache, l, m)
    if idx <= 0 || idx > cache.nlm
        return zero(Complex{T})
    end
    val = location == INNER_BOUNDARY ? cache.value_inner[idx] : cache.value_outer[idx]
    return _apply_m_conjugate(val, m)
end

function get_cache_d1(cache::BoundaryDerivativeCache{T},
        l::Int, m::Int,
        location::BoundaryLocation) where {T}
    idx = _cache_index(cache, l, m)
    if idx <= 0 || idx > cache.nlm
        return zero(Complex{T})
    end
    val = location == INNER_BOUNDARY ? cache.d1_inner[idx] : cache.d1_outer[idx]
    return _apply_m_conjugate(val, m)
end

function get_cache_d2(cache::BoundaryDerivativeCache{T},
        l::Int, m::Int,
        location::BoundaryLocation) where {T}
    cache.d2_inner === nothing && return zero(Complex{T})
    idx = _cache_index(cache, l, m)
    if idx <= 0 || idx > cache.nlm
        return zero(Complex{T})
    end
    val = location == INNER_BOUNDARY ? cache.d2_inner[idx] : cache.d2_outer[idx]
    return _apply_m_conjugate(val, m)
end
