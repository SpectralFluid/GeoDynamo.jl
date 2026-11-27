module HelicitySnapshotsTest
using Test, GeoDynamo, NCDatasets, SHTnsKit, JLD2, MPI
module FullHelicity
include(joinpath(@__DIR__, "..", "scripts", "time_average_helicity.jl"))
end
module AxialHelicity
include(joinpath(@__DIR__, "..", "scripts", "timeavg_zhelicity.jl"))
end

@testset "Helicity scripts reconstruct all spherical harmonic orders" begin
    comm = GeoDynamo.output_comm()
    rank = MPI.Comm_rank(comm)
    dir = MPI.bcast(rank == 0 ? mktempdir() : "", comm; root = 0)
    sht = SHTnsKit.create_gauss_config(2, 8; mmax = 1, nlon = 12)
    r = 0.32 .+ range(0.0, 1.0; length = 9).^1.5
    # Translation plus solid rotation along a tilted axis. With Y = a⋅r̂,
    # P = r² Y/2 and T = -r Y give a constant helicity of 2|a|².
    l = Int32[2, 1, 0, 2, 1]
    m = Int32[1, 1, 0, 0, 0]
    a = ComplexF64[0, 0.6 + 0.3im, 0, 0, 0.4]
    if rank == 0
        for scale in (1, 2)
            path = joinpath(dir, "geodynamo_shell_hist_$scale.nc")
            NCDataset(path, "c") do ds
                for (name, values) in (("theta", sht.θ), ("phi", sht.φ), ("r", r))
                    defDim(ds, name, length(values))
                    defVar(ds, name, Float64, (name,))[:] = values
                end
                defDim(ds, "spectral_mode", length(l))
                for (name, values) in (("l_values", l), ("m_values", m))
                    defVar(ds, name, Int32, ("spectral_mode",))[:] = values
                end
                for (name, potential) in (("toroidal", -a * r'), ("poloidal", a * (r.^2)' / 2))
                    for (part, f) in (("real", real), ("imag", imag))
                        defVar(ds, "velocity_$(name)_$part", Float64, ("spectral_mode", "r"))[:, :] =
                            scale .* f.(potential)
                    end
                end
                ds.attrib["current_time"] = Float64(scale)
                ds.attrib["radial_bandwidth"] = Int32(3)
            end
        end
        NCDataset(joinpath(dir, "geodynamo_shell_grid.nc"), "c") do ds
            ds.attrib["current_time"] = 1.0
        end
    end
    MPI.Barrier(comm)
    expected = 3 / (2π) * (abs2(a[end]) + 2abs2(a[2]))
    out = joinpath(dir, "full.jld2")
    FullHelicity.main([dir, "--start=1", "--end=2", "--out=$out", "--mode=rms"])
    if rank == 0
        result = JLD2.load(out)
        @test result["count"] == 2
        @test result["times"] == [1.0, 2.0]
        @test all(x -> isapprox(x, expected * sqrt(17/2); rtol = 1e-10), result["helicity"])
        @test result["volume_avg_helicity"] ≈ expected * sqrt(17/2) rtol = 1e-10

        axial = joinpath(dir, "axial.jld2")
        AxialHelicity.main([dir, "--out", axial, "--tmin", "1", "--tmax", "2"])
        z = JLD2.load(axial)
        @test z["r"] == r
        @test all(z["count_pos"] .+ z["count_neg"] .== 2)
        # Recover the signed mean from the conditional means and compare to the
        # independently accumulated axial RMS (the two snapshots differ by 4x).
        mean_z = ifelse.(z["count_pos"] .> 0, z["avg_pos"], z["avg_neg"])
        @test abs.(mean_z) .* (sqrt(17/2) / 2.5) ≈ result["helicity_z"] rtol = 1e-10
    end
    MPI.Barrier(comm)
end
end
