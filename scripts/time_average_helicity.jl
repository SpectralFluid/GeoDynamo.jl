#!/usr/bin/env julia

"""
Compute kinetic helicity h = u · (∇×u) from each merged NetCDF file in a time range
and save the time-averaged helicity field to a compressed JLD2 file.

Assumptions:
- Inputs are merged global NetCDF outputs (contain spectral velocity coefficients and coordinates).
- Velocity is provided in spectral toroidal/poloidal form: velocity_toroidal_{real,imag}, velocity_poloidal_{real,imag}

Usage:
  julia --project=. scripts/time_average_helicity.jl <output_dir> --start=<t0> --end=<t1> [--prefix=<name>] [--out=<file.jld2>] [--mode=avg|abs|rms]

Saves:
  - helicity: time-averaged helicity field (nlat, nlon, nr)
  - count: number of snapshots accumulated
  - times: times used for averaging
  - metadata: Dict with basic info (geometry if available)
  - coords: Dict with theta, phi, r (if available)
"""

using Printf
using JLD2
using MPI
include("helicity_transforms.jl")

function usage()
    println("Usage: time_average_helicity.jl <output_dir> --start=<t0> --end=<t1> [--prefix=name] [--out=path.jld2]")
end

function parse_args(args)
    isempty(args) && (usage(); error("missing arguments"))
    outdir = abspath(args[1])
    t0 = nothing
    t1 = nothing
    prefix = ""
    outpath = ""
    mode = "avg"  # avg | abs | rms
    for a in args[2:end]
        if startswith(a, "--start="); t0 = parse(Float64, split(a, "=", limit=2)[2])
        elseif startswith(a, "--end="); t1 = parse(Float64, split(a, "=", limit=2)[2])
        elseif startswith(a, "--prefix="); prefix = String(split(a, "=", limit=2)[2])
        elseif startswith(a, "--out="); outpath = split(a, "=", limit=2)[2]
        elseif startswith(a, "--mode=")
            mode = lowercase(split(a, "=", limit=2)[2])
            mode in ("avg","abs","rms") || error("--mode must be one of avg|abs|rms")
        else
            @warn "Unknown argument $a (ignored)"
        end
    end
    (t0 === nothing || t1 === nothing) && (usage(); error("--start and --end required"))
    return outdir, t0, t1, prefix, outpath, mode
end

function volume_average_helicity(h, cfg, r)
    wr = radial_trapezoid_weights(r) .* r.^2
    integral = sum(h[i, j, k] * cfg.w[i] * wr[k]
        for k in axes(h, 3), j in axes(h, 2), i in axes(h, 1))
    return integral / (size(h, 2) * sum(cfg.w) * sum(wr))
end

function helicity_sums(snapshots, grid, mode)
    mode in ("avg", "abs", "rms") || throw(ArgumentError("Unknown helicity mode $mode"))
    sums = ntuple(_ -> zeros(length(grid.theta), length(grid.phi), length(grid.r)), 5)
    cosθ = reshape(cos.(grid.theta), :, 1, 1)
    sinθ = reshape(sin.(grid.theta), :, 1, 1)
    for (path, _) in snapshots
        NCDataset(path) do ds
            g = helicity_grid(ds)
            (g.theta == grid.theta && g.phi == grid.phi && g.r == grid.r) ||
                error("Grid changed in $path")
            (ur, uθ, uφ), (ωr, ωθ, ωφ) = helicity_vectors(ds, g)
            hr, hθ, hφ = ur .* ωr, uθ .* ωθ, uφ .* ωφ
            hz = @. (ur * cosθ - uθ * sinθ) * (ωr * cosθ - ωθ * sinθ)
            for (acc, h) in zip(sums, (hr .+ hθ .+ hφ, hr, hθ, hφ, hz))
                if mode == "rms"
                    acc .+= abs2.(h)
                elseif mode == "abs"
                    acc .+= abs.(h)
                else
                    acc .+= h
                end
            end
        end
    end
    return sums
end

function finish_helicity!(sums, count, mode)
    for a in sums
        a ./= count
        mode == "rms" && (a .= sqrt.(a))
    end
    return sums
end

function helicity_metadata(path)
    NCDataset(path) do ds
        grid = helicity_grid(ds)
        coords = Dict("theta" => grid.theta, "phi" => grid.phi, "r" => grid.r)
        meta = Dict{String, Any}()
        haskey(ds.attrib, "geometry") && (meta["geometry"] = ds.attrib["geometry"])
        return grid, coords, meta
    end
end

function time_average_helicity(dir::String, t0::Float64, t1::Float64, prefix::String; mode::String = "avg")
    snapshots = helicity_snapshots(dir; prefix, tmin = t0, tmax = t1)
    isempty(snapshots) && error("No velocity snapshots in $dir for the requested time range")
    grid, coords, meta = helicity_metadata(first(snapshots)[1])
    sums = helicity_sums(snapshots, grid, mode)
    return finish_helicity!(sums, length(snapshots), mode), length(snapshots),
        last.(snapshots), coords, meta, grid.sht
end

# Report rank-local read failures to all participants before the array reductions.
function _collective_read(f, comm)
    value = nothing
    failure = nothing
    try
        value = f()
    catch e
        failure = sprint(showerror, e)
    end
    rank = MPI.Comm_rank(comm)
    failed_rank = MPI.Allreduce(isnothing(failure) ? typemax(Int) : rank, MPI.MIN, comm)
    failed_rank == typemax(Int) || error(MPI.bcast(failure, comm; root = failed_rank))
    return value
end

function main(args = ARGS)
    MPI.Initialized() || MPI.Init()
    comm = MPI.COMM_WORLD
    rank, nprocs = MPI.Comm_rank(comm), MPI.Comm_size(comm)
    outdir, t0, t1, prefix, outpath, mode = parse_args(args)
    files = _collective_read(comm) do
        rank == 0 ? helicity_snapshots(outdir; prefix, tmin = t0, tmax = t1) : nothing
    end
    snapshots = MPI.bcast(files, comm; root = 0)
    isempty(snapshots) && error("No velocity snapshots in $outdir for the requested time range")
    grid, coords, meta, sums = _collective_read(comm) do
        g, c, m = helicity_metadata(first(snapshots)[1])
        g, c, m, helicity_sums(snapshots[rank+1:nprocs:end], g, mode)
    end
    totals = map(a -> MPI.Reduce(a, MPI.SUM, 0, comm), sums)
    if rank == 0
        count = length(snapshots)
        h, hr, hθ, hφ, hz = finish_helicity!(totals, count, mode)
        if isempty(outpath)
            tag = replace(@sprintf("%.6f_%.6f", t0, t1), "." => "p")
            outpath = joinpath(outdir, "timeavg_helicity_$(isempty(prefix) ? "geodynamo" : prefix)_$(tag).jld2")
        end
        mkpath(dirname(abspath(outpath)))
        jldsave(outpath, true; helicity = h, helicity_r = hr, helicity_theta = hθ,
            helicity_phi = hφ, helicity_z = hz, count, times = last.(snapshots), coords,
            metadata = meta, time_range = (t0, t1), prefix, avg_mode = mode,
            volume_avg_helicity = volume_average_helicity(h, grid.sht, grid.r))
        println("Saved time-averaged helicity to $outpath ($count samples)")
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
