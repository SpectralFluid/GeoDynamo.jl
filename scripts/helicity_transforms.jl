using GeoDynamo
using NCDatasets
using SHTnsKit

const VELOCITY_POTENTIALS = ("velocity_toroidal", "velocity_poloidal")

function _snapshot_time(ds, name)
    haskey(ds, "time") && return Float64(ds["time"][1])
    haskey(ds.attrib, "current_time") && return Float64(ds.attrib["current_time"])
    m = match(r"_time_([0-9]+(?:[p.][0-9]+)?)", name)
    return isnothing(m) ? NaN : parse(Float64, replace(m.captures[1], 'p' => '.'))
end

# A numbered history and a restart can represent the same instant. Prefer
# history files, and retain the merged/rank-zero convention of older outputs.
function helicity_snapshots(dir; prefix = "", tmin = -Inf, tmax = Inf)
    names = filter(readdir(dir)) do name
        endswith(name, ".nc") && occursin(prefix, name) &&
            (!occursin(r"_rank_\d+", name) || occursin("_rank_0000", name))
    end
    sort!(names; by = name -> (occursin("_restart_", name), !occursin("_rank_0000", name), name))
    paths = Dict{Float64, String}()
    for name in names
        path = joinpath(dir, name)
        NCDataset(path) do ds
            all(haskey(ds, "$(component)_$part") for component in VELOCITY_POTENTIALS
                for part in ("real", "imag")) || return
            t = _snapshot_time(ds, name)
            tmin <= t <= tmax && get!(paths, t, path)
        end
    end
    return [(paths[t], t) for t in sort!(collect(keys(paths)))]
end

function helicity_grid(ds)
    l = Int.(ds["l_values"][:])
    m = Int.(ds["m_values"][:])
    nr = size(ds["velocity_toroidal_real"], 2)
    nlat = haskey(ds, "theta") ? length(ds["theta"]) : maximum(l) + 2
    nlon = haskey(ds, "phi") ? length(ds["phi"]) : max(2maximum(l) + 1, 4)
    sht = SHTnsKit.create_gauss_config(maximum(l), nlat; mmax = maximum(m), nlon, norm = :orthonormal)
    theta = haskey(ds, "theta") ? Float64.(ds["theta"][:]) : sht.θ
    phi = haskey(ds, "phi") ? Float64.(ds["phi"][:]) : sht.φ
    r = haskey(ds, "r") ? Float64.(ds["r"][:]) : GeoDynamo.create_radial_domain(nr).r[:, 4]
    # Older files omit the stencil width. Four is the solver default.
    bw = Int(get(ds.attrib, "radial_bandwidth", 4))
    return (; sht, l, m, theta, phi, r, bw)
end

# Each MPI rank may be working on a different snapshot. Use the same dense
# spectral curl and synthesis as the solver on ordinary CPU arrays, with no
# pencil transposes or collectives between ranks.
function helicity_vectors(ds, grid)
    (; sht, l, m, r, bw) = grid
    cfg = (; sht_config = sht, sht.lmax, sht.mmax, sht.nlat, sht.nlon)
    nr = length(r)
    spectral() = GeoDynamo.allocate_gpu_spectral_field(ComplexF64, GeoDynamo.CPU(), cfg, nr)
    tor, pol, curl_tor, curl_pol = ntuple(_ -> spectral(), 4)
    for (field, name) in zip((tor, pol), VELOCITY_POTENTIALS)
        for (dst, part) in ((field.data_real, "real"), (field.data_imag, "imag"))
            src = Array(ds["$(name)_$part"])
            size(src) == (length(l), nr) || throw(DimensionMismatch("Invalid shape for $(name)_$part"))
            for i in eachindex(l, m)
                @views dst[l[i]+1, m[i]+1, :] .= src[i, :]
            end
        end
    end
    d1 = GeoDynamo.create_derivative_matrix(Float64, 1, r, bw).data
    d2 = GeoDynamo.create_derivative_matrix(Float64, 2, r, bw).data
    λ = [degree * (degree + 1) for degree in 0:sht.lmax]
    rinv = inv.(r)
    rinv2 = abs2.(rinv)
    GeoDynamo.gpu_spectral_curl!(curl_tor.data_real, curl_tor.data_imag,
        curl_pol.data_real, curl_pol.data_imag, tor.data_real, tor.data_imag,
        pol.data_real, pol.data_imag, d1, d2, λ, rinv, rinv2, r, bw)
    function synthesize(toroidal, poloidal)
        v = ntuple(_ -> GeoDynamo.allocate_gpu_physical_field(Float64, GeoDynamo.CPU(), cfg, nr), 3)
        GeoDynamo.gpu_vector_spectral_to_physical!(v..., toroidal, poloidal, cfg, λ, rinv2, d1, rinv, bw)
        return map(f -> f.data, v)
    end
    return synthesize(tor, pol), synthesize(curl_tor, curl_pol)
end

function synthesize_vel_and_vort_from_nc(path::AbstractString)
    NCDataset(path) do ds
        grid = helicity_grid(ds)
        u, ω = helicity_vectors(ds, grid)
        return grid.theta, grid.phi, grid.r, u..., ω...
    end
end

function radial_trapezoid_weights(r)
    widths = diff(r) ./ 2
    return [widths[1]; widths[1:end-1] .+ widths[2:end]; widths[end]]
end
