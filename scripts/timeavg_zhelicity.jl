#!/usr/bin/env julia

# Time-average z-helicity (u_z * ω_z) separated into positive and negative contributions.
#
# - Reads a sequence of NetCDF outputs (one per time) with velocity spectral coefficients
#   `velocity_toroidal_real/imag` and `velocity_poloidal_real/imag`, plus `theta, phi, r`.
# - Uses SHTnsKit to synthesize tangential components (u_θ, u_φ) on the stored grid and
#   reconstructs u_r from poloidal coefficients via u_r = l(l+1)/r² * P_lm (orthonormal Ylm).
# - Computes vorticity ω = ∇ × u in spherical coordinates, then u_z = u_r cosθ - u_θ sinθ,
#   ω_z = ω_r cosθ - ω_θ sinθ, and z-helicity h_z = u_z * ω_z.
# - Accumulates time-averages separately for h_z > 0 and h_z < 0 at each grid cell.
# - Writes a JLD2 file with fields: `avg_pos`, `avg_neg`, `count_pos`, `count_neg`, and axes.
#
# Usage:
#   # Average all files in a directory (prefers rank_0000) and write JLD2
#   julia --project=. scripts/timeavg_zhelicity.jl outdir --out zhel_timeavg.jld2
#   # Restrict to time range
#   julia --project=. scripts/timeavg_zhelicity.jl outdir --tmin 1.0 --tmax 5.0 --out zhel_1_5.jld2

using NCDatasets
using JLD2
include("helicity_transforms.jl")

mutable struct Opts
    dir::String
    out::String
    tmin::Union{Nothing,Float64}
    tmax::Union{Nothing,Float64}
end

function parse_args(args)
    dir = get(args, 1, "")
    dir != "" || error("Provide directory containing NetCDF outputs as first argument")
    opts = Opts(dir, "zhelicity_timeavg.jld2", nothing, nothing)
    i = 2
    while i <= length(args)
        a = args[i]
        if a == "--out" && i+1 <= length(args)
            opts.out = args[i+1]; i += 2
        elseif a == "--tmin" && i+1 <= length(args)
            opts.tmin = parse(Float64, args[i+1]); i += 2
        elseif a == "--tmax" && i+1 <= length(args)
            opts.tmax = parse(Float64, args[i+1]); i += 2
        else
            error("Unknown option $a. Use --out FILE --tmin T --tmax T")
        end
    end
    return opts
end

function main(args = ARGS)
    opts = parse_args(args)
    files_times = helicity_snapshots(opts.dir; tmin = something(opts.tmin, -Inf),
        tmax = something(opts.tmax, Inf))
    isempty(files_times) && error("No velocity snapshots found matching the time range")
    grid = NCDataset(helicity_grid, first(files_times)[1])
    theta, phi, rvals, sht = grid.theta, grid.phi, grid.r, grid.sht

    nθ, nφ, nr = length(theta), length(phi), length(rvals)
    sum_pos = zeros(Float64, nθ, nφ, nr)
    sum_neg = zeros(Float64, nθ, nφ, nr)
    cnt_pos = zeros(Int, nθ, nφ, nr)
    cnt_neg = zeros(Int, nθ, nφ, nr)

    Cos = reshape(cos.(theta), nθ, 1, 1)
    Sin = reshape(sin.(theta), nθ, 1, 1)
    for (path, _) in files_times
        # Use spectral vorticity pipeline consistent with time_average_helicity.jl
        θf, φf, rf, u_r, u_θ, u_φ, ω_r, ω_θ, ω_φ = synthesize_vel_and_vort_from_nc(path)
        (θf == theta && φf == phi && rf == rvals) || error("Grid changed in $path")
        # z-components and z-helicity
        u_z = u_r .* Cos .- u_θ .* Sin
        ω_z = ω_r .* Cos .- ω_θ .* Sin
        h = u_z .* ω_z
        # Accumulate conditional time averages
        posmask = h .> 0
        negmask = h .< 0
        sum_pos .+= h .* posmask
        sum_neg .+= h .* negmask
        cnt_pos .+= posmask
        cnt_neg .+= negmask
    end

    avg_pos = Array{Float64}(undef, nθ, nφ, nr)
    avg_neg = Array{Float64}(undef, nθ, nφ, nr)
    @inbounds for k in 1:nr, j in 1:nφ, i in 1:nθ
        cp = cnt_pos[i,j,k]; cn = cnt_neg[i,j,k]
        avg_pos[i,j,k] = cp>0 ? sum_pos[i,j,k]/cp : NaN
        avg_neg[i,j,k] = cn>0 ? sum_neg[i,j,k]/cn : NaN
    end

    # Also produce theta-aggregated time-averages, both unweighted and volume-weighted
    sum_pos_theta = sum(sum_pos; dims=(2,3))[:,1,1]
    sum_neg_theta = sum(sum_neg; dims=(2,3))[:,1,1]
    cnt_pos_theta = sum(cnt_pos; dims=(2,3))[:,1,1]
    cnt_neg_theta = sum(cnt_neg; dims=(2,3))[:,1,1]
    avg_pos_theta = [cnt_pos_theta[i]>0 ? sum_pos_theta[i]/cnt_pos_theta[i] : NaN for i in 1:nθ]
    avg_neg_theta = [cnt_neg_theta[i]>0 ? sum_neg_theta[i]/cnt_neg_theta[i] : NaN for i in 1:nθ]

    # Volume-weighted theta profiles using Gauss weights (wθ) and radial Δr and r^2 factors
    wθ = sht.w
    Δφ = nφ > 1 ? (phi[2]-phi[1]) : 2π
    Δr = radial_trapezoid_weights(rvals)
    num_pos_wθ = zeros(Float64, nθ); den_pos_wθ = zeros(Float64, nθ)
    num_neg_wθ = zeros(Float64, nθ); den_neg_wθ = zeros(Float64, nθ)
    @inbounds for i in 1:nθ, j in 1:nφ, k in 1:nr
        w = wθ[i] * Δφ * (rvals[k]^2) * Δr[k]
        if cnt_pos[i,j,k] > 0
            num_pos_wθ[i] += sum_pos[i,j,k] * w
            den_pos_wθ[i] += cnt_pos[i,j,k] * w
        end
        if cnt_neg[i,j,k] > 0
            num_neg_wθ[i] += sum_neg[i,j,k] * w
            den_neg_wθ[i] += cnt_neg[i,j,k] * w
        end
    end
    avg_pos_theta_weighted = [den_pos_wθ[i]>0 ? num_pos_wθ[i]/den_pos_wθ[i] : NaN for i in 1:nθ]
    avg_neg_theta_weighted = [den_neg_wθ[i]>0 ? num_neg_wθ[i]/den_neg_wθ[i] : NaN for i in 1:nθ]

    jldsave(opts.out;
        theta=theta, phi=phi, r=rvals,
        avg_pos=avg_pos, avg_neg=avg_neg,
        count_pos=cnt_pos, count_neg=cnt_neg,
        avg_pos_theta=avg_pos_theta, avg_neg_theta=avg_neg_theta,
        count_pos_theta=cnt_pos_theta, count_neg_theta=cnt_neg_theta,
        avg_pos_theta_weighted=avg_pos_theta_weighted, avg_neg_theta_weighted=avg_neg_theta_weighted,
        description="Time-averaged z-helicity (u_z*ω_z) separated by sign")
    println("Saved ", opts.out)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
