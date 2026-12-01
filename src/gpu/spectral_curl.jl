# =============================================================================
# GPU Phase 5a — batched banded radial mat-vec + spectral curl (vorticity ω=∇×u,
# current J=∇×B; the SAME operator on velocity vs magnetic (T,P)).  The derivative
# matrices d1=∂/∂r, d2=∂²/∂r² are banded (2bw+1,nr), l-independent.  A KA kernel
# applies one to each mode's radial profile (mirrors apply_radial_derivative!,
# numerics.jl:1026-1045); the curl is then a second-derivative mat-vec plus
# element-wise radius factors.
# Runs on Array (locally testable) and CuArray.  Curl is real-linear → real/imag
# handled independently.
# =============================================================================

# One workitem per (l,m). Y[li,mi,i] = Σ_{j∈[max(1,i-bw),min(nr,i+bw)]} mat[bw+1+i-j,j]·X[li,mi,j].
# Same ascending-j accumulation as apply_radial_derivative! (so exact == on CPU). Y ≠ X.
@inline function _radial_band_entry(::Type{T}, X, mat, li, mi, i, bw, nr) where {T}
    s = zero(T)
    @inbounds for j in max(1, i - bw):min(nr, i + bw)
        s += mat[bw + 1 + i - j, j] * X[li, mi, j]
    end
    return T(s)
end

@kernel function _banded_matvec_kernel!(Y, @Const(X), @Const(mat), bw::Int, nr::Int)
    li, mi = @index(Global, NTuple)
    @inbounds for i in 1:nr
        Y[li, mi, i] = _radial_band_entry(eltype(Y), X, mat, li, mi, i, bw, nr)
    end
end

"""
    gpu_batched_banded_matvec!(Y, X, mat, bw) -> Y

Apply the banded radial operator `mat` (`(2bw+1,nr)`) to every mode's radial
profile: `Y[l,m,:] = mat · X[l,m,:]`.  `Y`/`X` are `(nl,nm,nr)`.  `Y` must NOT
alias `X` (an output point reads input points at other radii).  Backend inferred
from `Y`.
"""
function gpu_batched_banded_matvec!(Y, X, mat, bw::Int)
    nl, nm, nr = size(Y)
    backend = KernelAbstractions.get_backend(Y)
    _banded_matvec_kernel!(backend)(Y, X, mat, bw, nr; ndrange = (nl, nm))
    KernelAbstractions.synchronize(backend)
    return Y
end

@kernel function _spectral_curl_kernel!(otr, oti, opr, opi, tr, ti, pr, pi_,
        d2, lfac, rinv, rinv2, radius, bw)
    l, m, k = @index(Global, NTuple)
    nr = size(pr, 3)
    d2r = _radial_band_entry(eltype(pr), pr, d2, l, m, k, bw, nr)
    d2i = _radial_band_entry(eltype(pi_), pi_, d2, l, m, k, bw, nr)
    @inbounds begin
        factor = lfac[l] * rinv2[k]
        otr[l,m,k] = rinv[k] * (d2r - factor * pr[l,m,k])
        oti[l,m,k] = rinv[k] * (d2i - factor * pi_[l,m,k])
        opr[l,m,k] = -radius[k] * tr[l,m,k]
        opi[l,m,k] = -radius[k] * ti[l,m,k]
    end
end

"""
    gpu_spectral_curl!(dst_tor_r, dst_tor_i, dst_pol_r, dst_pol_i,
                       src_tor_r, src_tor_i, src_pol_r, src_pol_i,
                       d1, d2, lfac, rinv, rinv2, r_vec, bw) -> nothing

Spectral curl of a toroidal–poloidal field (vorticity `∇×u` from velocity, or
current `∇×B` from magnetic — the same operator):
  `dst_tor = rinv·(d2·P − lfac·rinv2·P)`,  `dst_pol = −r·T`,
with `P`=`src_pol`, `T`=`src_tor`.  `lfac[l+1]=l(l+1)` (length `nl`); `rinv`/`rinv2`
length `nr`; `r_vec` is `r`; `d1`/`d2` are banded `(2bw+1,nr)`. `d1` is retained
in the signature for operator-bundle symmetry but is not used by the Stage-2
formula.  All arrays on the same backend.  Real/imag handled independently
(curl is real-linear).  The `dst_*` arrays must NOT alias any `src_*` array.
"""
function gpu_spectral_curl!(dst_tor_r, dst_tor_i, dst_pol_r, dst_pol_i,
        src_tor_r, src_tor_i, src_pol_r, src_pol_i, d1, d2, lfac, rinv, rinv2, r_vec, bw::Int;
        ws = nothing, tag::Symbol = :curl)
    backend = KernelAbstractions.get_backend(dst_tor_r)
    _spectral_curl_kernel!(backend)(dst_tor_r, dst_tor_i, dst_pol_r, dst_pol_i,
        src_tor_r, src_tor_i, src_pol_r, src_pol_i, d2, lfac, rinv, rinv2, r_vec, bw;
        ndrange = size(dst_tor_r))
    return nothing
end
