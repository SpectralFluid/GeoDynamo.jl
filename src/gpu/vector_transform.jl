# =============================================================================
# GPU Phase 3 — vector (velocity/magnetic, toroidal-poloidal) transform,
# Stage-2 SOLENOIDAL convention. Mirrors the CPU per-level vector transform
# (numerics.jl `vector_spectral_to_physical_disttranspose!` /
# `vector_physical_to_spectral!`):
#   synthesis:  tangential (v_θ,v_φ) = synthesis_sphtor(S, T) with S = (∂_r P)/r
#               radial     v_r       = scalar_synth(P · l(l+1)/r²)
#   analysis:   per-level analysis_sphtor → raw (S, T); toroidal ← T; poloidal ←
#               Q-based recovery P = r²·Q/λ with Q = scalar_anal(v_r), λ=l(l+1)
#               (l=0 slot zeroed) — the exact inverse of the synthesis.
# `raw_spheroidal = true` is the tangential-basis primitive: synthesis feeds the
# stored coefficients verbatim as S; analysis stores the raw sphtor S in the
# poloidal slot (used by the Stage-4 force/induction projections).
# SHTnsKit dispatches tangential transforms on the matrix storage. v_r reuses
# Phase 1's _scalar_synth/_scalar_anal; the radial coupling reuses Phase 5a's
# gpu_batched_banded_matvec!.
# =============================================================================

# Returns (vt, vp) / (S, T) on the input device.
_vector_synth_sphtor(cfg_sht, S::AbstractMatrix, T::AbstractMatrix) =
    SHTnsKit.synthesis_sphtor(cfg_sht, S, T; real_output = true)
_vector_anal_sphtor(cfg_sht, vt::AbstractMatrix, vp::AbstractMatrix) =
    SHTnsKit.analysis_sphtor(cfg_sht, vt, vp)

# ── In-place per-level transforms (Array backend) ───────────────────────────
# The host (Array) path routes through a pooled SHTPlan → allocation-free and
# numerically equivalent to the functional calls (sub-ulp: different FP
# association inside SHTnsKit, ~1e-15 over a few steps). Metal and CUDA use
# native batch transforms. Other storage and calls without a workspace can
# use the functional per-level transforms below.

_get_sht_plan!(ws::GPUWorkspace, sht) =
    get!(() -> SHTnsKit.SHTPlan(sht), ws.pool, :sht_plan)

function _scalar_synth_into!(out, ws, sht, alm)
    if ws isa GPUWorkspace && out isa Matrix
        SHTnsKit.synthesis!(_get_sht_plan!(ws, sht), out, alm)
    else
        out .= _scalar_synth(sht, alm)
    end
    return out
end

function _scalar_anal_into!(alm_out, ws, sht, f)
    if ws isa GPUWorkspace && f isa Matrix
        SHTnsKit.analysis!(_get_sht_plan!(ws, sht), alm_out, f)
    else
        alm_out .= _scalar_anal(sht, f)
    end
    return alm_out
end

function _vector_synth_sphtor_into!(vt, vp, ws, sht, S, T)
    if ws isa GPUWorkspace && vt isa Matrix
        SHTnsKit.synthesis_sphtor!(_get_sht_plan!(ws, sht), vt, vp, S, T)
    else
        vt2, vp2 = _vector_synth_sphtor(sht, S, T)
        vt .= vt2; vp .= vp2
    end
    return vt, vp
end

function _vector_anal_sphtor_into!(S, T, ws, sht, vt, vp)
    if ws isa GPUWorkspace && vt isa Matrix
        SHTnsKit.analysis_sphtor!(_get_sht_plan!(ws, sht), S, T, vt, vp)
    else
        S2, T2 = _vector_anal_sphtor(sht, vt, vp)
        S .= S2; T .= T2
    end
    return S, T
end

function _gpu_vector_batch_synthesis!(vt, vp, sht, s, t, ws)
    theta, phi = SHTnsKit.synthesis_sphtor_batch(sht, s, t)
    copyto!(vt, theta)
    copyto!(vp, phi)
    return nothing
end

_gpu_vector_batch_analysis(sht, vt, vp, ref, ws) = SHTnsKit.analysis_sphtor_batch(sht, vt, vp)

# Prepare all three inputs to the angular transforms while the source
# coefficients are in registers. A missing derivative selects raw S.
@kernel function _pack_vector_synthesis_kernel!(s, t, q, tr, ti, pr, pi_,
        d1, rinv, lfac, rscale, bw)
    l, m, k = @index(Global, NTuple)
    @inbounds begin
        p = complex(pr[l,m,k], pi_[l,m,k])
        t[l,m,k] = complex(tr[l,m,k], ti[l,m,k])
        q[l,m,k] = p * (lfac[l] * rscale[k])
        if d1 === nothing
            s[l,m,k] = p
        else
            nr = size(pr, 3)
            dr = _radial_band_entry(eltype(pr), pr, d1, l, m, k, bw, nr)
            di = _radial_band_entry(eltype(pi_), pi_, d1, l, m, k, bw, nr)
            s[l,m,k] = complex(dr, di) * rinv[k]
        end
    end
end

# A missing toroidal input represents a scalar's angular gradient.
function _synthesize_tangential!(vt, vp, sr, si, tr, ti, sht, ws, tag)
    if _gpu_batch_sht(vt)
        s = _pack_sht_coefficients!(ws, :sht_coefficients, sr, si)
        t = gpu_scratch_complex!(ws, :sht_toroidal, sr, size(sr))
        if tr === nothing
            fill!(t, zero(eltype(t)))
        else
            @. t = complex(tr, ti)
        end
        _gpu_vector_batch_synthesis!(vt, vp, sht, s, t, ws)
        return nothing
    end

    modes = (size(sr, 1), size(sr, 2))
    grid = (size(vt, 1), size(vt, 2))
    s = gpu_scratch_complex!(ws, Symbol(tag, :_Sk), sr, modes)
    t = gpu_scratch_complex!(ws, Symbol(tag, :_Tk), sr, modes)
    theta = gpu_scratch!(ws, Symbol(tag, :_vt), vt, grid)
    phi = gpu_scratch!(ws, Symbol(tag, :_vp), vp, grid)
    tr === nothing && fill!(t, zero(eltype(t)))
    @views for k in axes(sr, 3)
        s .= complex.(sr[:, :, k], si[:, :, k])
        if tr !== nothing
            t .= complex.(tr[:, :, k], ti[:, :, k])
        end
        _vector_synth_sphtor_into!(theta, phi, ws, sht, s, t)
        vt[:, :, k] .= theta
        vp[:, :, k] .= phi
    end
    return nothing
end

function _analyze_tangential_levels!(tor, pol, vθ, vφ, sht, ws, tag)
    nr = pol.nr
    nlat, nlon = size(vθ.data, 1), size(vθ.data, 2)
    # The per-level transform dispatches on concrete dense matrices.
    vt_k = gpu_scratch!(ws, Symbol(tag, :_vt), vθ.data, (nlat, nlon))
    vp_k = gpu_scratch!(ws, Symbol(tag, :_vp), vφ.data, (nlat, nlon))
    nl_, nm_ = size(pol.data_real, 1), size(pol.data_real, 2)
    S_k = gpu_scratch_complex!(ws, Symbol(tag, :_So), pol.data_real, (nl_, nm_))
    T_k = gpu_scratch_complex!(ws, Symbol(tag, :_To), pol.data_real, (nl_, nm_))
    for k in 1:nr
        vt_k .= @view vθ.data[:, :, k]
        vp_k .= @view vφ.data[:, :, k]
        _vector_anal_sphtor_into!(S_k, T_k, ws, sht, vt_k, vp_k)
        pol.data_real[:, :, k] .= real.(S_k)
        pol.data_imag[:, :, k] .= imag.(S_k)
        tor.data_real[:, :, k] .= real.(T_k)
        tor.data_imag[:, :, k] .= imag.(T_k)
    end
    return nothing
end

"""
    gpu_vr_scale!(vr_alm_r, vr_alm_i, pol_r, pol_i, lfac, rscale) -> nothing

Scale the (split-complex) poloidal coefficients into the v_r source coefficients:
`vr_alm[l,m,r] = pol[l,m,r] · lfac[l] · rscale[r]`.  `lfac[l+1]=l(l+1)` (length
`lmax+1`); `rscale` is `1/r²` (the Stage-2 solenoidal convention u_r = l(l+1)·P/r²),
length `nr`.  `lfac`/`rscale` must reside on the same backend as the coefficient
arrays — mixing host and device arrays errors at broadcast time (use
`on_architecture`).
"""
function gpu_vr_scale!(vr_alm_r, vr_alm_i, pol_r, pol_i, lfac, rscale)
    lf = reshape(lfac, :, 1, 1)
    rs = reshape(rscale, 1, 1, :)
    # Fused: the `(lf * rs)` sub-broadcast is evaluated lazily inside the kernel
    # (no materialized (lmax+1,1,nr) temporary) and the parens keep the ORIGINAL
    # `pol * (lf*rs)` multiply association → bit-identical to `pol * fac`.
    @. vr_alm_r = pol_r * (lf * rs)
    @. vr_alm_i = pol_i * (lf * rs)
    return nothing
end

"""
    gpu_vector_spectral_to_physical!(vr, vθ, vφ, tor, pol, config, lfac, rscale,
                                     d1, rinv, bw; raw_spheroidal=false) -> nothing

Stage-2 solenoidal synthesis: tangential `(vθ, vφ)` per level via
`synthesis_sphtor(S, T)` with `S = (d1·P)·(1/r)`; `raw_spheroidal=true` passes
the stored poloidal coefficients directly as `S` (the tangential-basis
primitive).  Radial `v_r` per level via scalar synthesis of `P·lfac·rscale`
with `rscale = 1/r²` (`u_r = l(l+1)·P/r²`).  `d1` is the banded ∂r operator
(`(2bw+1, nr)`), `rinv = 1/r`.  Mirrors the CPU
`vector_spectral_to_physical_disttranspose!` convention.  All operator arrays
must be on the same backend as the fields (use `on_architecture`).
"""
function gpu_vector_spectral_to_physical!(vr::GPUPhysicalField, vθ::GPUPhysicalField,
        vφ::GPUPhysicalField, tor::GPUSpectralField, pol::GPUSpectralField, config,
        lfac, rscale, d1, rinv, bw::Int; raw_spheroidal::Bool = false,
        ws = nothing, tag::Symbol = :v_s2p)
    sht = config.sht_config
    if _gpu_batch_sht(vθ.data)
        pr, pi_ = pol.data_real, pol.data_imag
        s = gpu_scratch_complex!(ws, :sht_coefficients, pr, size(pr))
        t = gpu_scratch_complex!(ws, :sht_toroidal, pr, size(pr))
        q = gpu_scratch_complex!(ws, :sht_radial, pr, size(pr))
        backend = KernelAbstractions.get_backend(pr)
        _pack_vector_synthesis_kernel!(backend)(s, t, q, tor.data_real, tor.data_imag,
            pr, pi_, raw_spheroidal ? nothing : d1, rinv, lfac, rscale, bw; ndrange = size(pr))
        _gpu_vector_batch_synthesis!(vθ.data, vφ.data, sht, s, t, ws)
        SHTnsKit.synthesis_batch!(sht, vr.data, q; fft_batch = _gpu_fft_scratch(ws, vr.data))
        return nothing
    end
    nr = pol.nr
    # Spheroidal scalar S: raw mode = the stored coefficients; solenoidal mode
    # = (∂_r P)/r — batched banded d1 + 1/r broadcast (NOT in place: P is
    # still needed for v_r).
    S_r = gpu_scratch!(ws, Symbol(tag, :_Sr), pol.data_real)
    S_i = gpu_scratch!(ws, Symbol(tag, :_Si), pol.data_imag)
    if raw_spheroidal
        S_r .= pol.data_real; S_i .= pol.data_imag
    else
        gpu_batched_banded_matvec!(S_r, pol.data_real, d1, bw)
        gpu_batched_banded_matvec!(S_i, pol.data_imag, d1, bw)
        ri = reshape(rinv, 1, 1, :)
        @. S_r *= ri
        @. S_i *= ri
    end
    # The radial scalar synthesis uses P itself, including in raw spheroidal mode.
    vr_alm_r = gpu_scratch!(ws, Symbol(tag, :_vrar), pol.data_real)
    vr_alm_i = gpu_scratch!(ws, Symbol(tag, :_vrai), pol.data_imag)
    gpu_vr_scale!(vr_alm_r, vr_alm_i, pol.data_real, pol.data_imag, lfac, rscale)
    _synthesize_tangential!(vθ.data, vφ.data, S_r, S_i, tor.data_real, tor.data_imag,
        sht, ws, tag)
    radial = GPUSpectralField{eltype(vr_alm_r), typeof(vr_alm_r)}(
        config, pol.nl, pol.nm, nr, vr_alm_r, vr_alm_i)
    gpu_scalar_spectral_to_physical!(vr, radial, config; ws, tag)
    return nothing
end

"""
    gpu_vector_physical_to_spectral!(tor, pol, vθ, vφ, config;
                                     vr=nothing, lfac=nothing, r2=nothing,
                                     raw_spheroidal=false) -> nothing

Stage-2 analysis: per level `analysis_sphtor(vθ, vφ)` → raw `(S, T)`; toroidal
← `T`.  `raw_spheroidal=true` stores the raw `S` in the poloidal slot (the
tangential-basis primitive).  The default mode does the Q-based poloidal
recovery (requires `vr`, `lfac`, `r2`): `Q` = scalar analysis of `v_r`;
`P = r²·Q/λ` with `λ = l(l+1)` (`l=0` slot zeroed) — the exact inverse of the
solenoidal synthesis.  Mirrors CPU `vector_physical_to_spectral!` +
`_poloidal_from_radial_q!`.
"""
function gpu_vector_physical_to_spectral!(tor::GPUSpectralField, pol::GPUSpectralField,
        vθ::GPUPhysicalField, vφ::GPUPhysicalField, config;
        vr = nothing, lfac = nothing, r2 = nothing, raw_spheroidal::Bool = false,
        ws = nothing, tag::Symbol = :v_p2s)
    sht = config.sht_config
    if _gpu_batch_sht(vθ.data)
        s, t = _gpu_vector_batch_analysis(sht, vθ.data, vφ.data, pol.data_real, ws)
        pol.data_real .= real.(s)
        pol.data_imag .= imag.(s)
        tor.data_real .= real.(t)
        tor.data_imag .= imag.(t)
    else
        _analyze_tangential_levels!(tor, pol, vθ, vφ, sht, ws, tag)
    end
    raw_spheroidal && return nothing
    (vr === nothing || lfac === nothing || r2 === nothing) && throw(ArgumentError(
        "gpu_vector_physical_to_spectral!: default (solenoidal) mode requires vr, lfac, r2"))
    # Q-based poloidal recovery: Q = scalar analysis of v_r, then P = r²·Q/λ
    # (λ = l(l+1); the l=0 slot carries no poloidal content → zeroed via inv_lfac).
    gpu_scalar_physical_to_spectral!(pol, vr, config; ws, tag)
    inv_lfac = gpu_scratch!(ws, :vector_inv_lfac, lfac)
    @. inv_lfac = ifelse(lfac > 0, 1 / lfac, zero(eltype(lfac)))
    lf = reshape(inv_lfac, :, 1, 1)
    rr2 = reshape(r2, 1, 1, :)
    @. pol.data_real *= lf * rr2
    @. pol.data_imag *= lf * rr2
    return nothing
end

"""
    gpu_vector_physical_to_spectral!(tor, pol, vr, vθ, vφ, config, lfac, rinv2) -> nothing

Analyze a solenoidal physical vector field under the Stage-2 convention.
Toroidal coefficients come from raw tangential sphtor analysis; poloidal
coefficients are recovered from radial scalar analysis,
`P = Q / (l(l+1)/r²)`.
"""
function gpu_vector_physical_to_spectral!(tor::GPUSpectralField, pol::GPUSpectralField,
        vr::GPUPhysicalField, vθ::GPUPhysicalField, vφ::GPUPhysicalField,
        config, lfac, rinv2; ws = nothing, tag::Symbol = :v_p2s)
    gpu_vector_physical_to_spectral!(tor, pol, vθ, vφ, config;
        vr = vr, lfac = lfac, r2 = inv.(rinv2), ws = ws, tag = tag)
    return nothing
end
