# Timing of the hierarchical LU for the EFIE on a PEC sphere, low frequency:
# λ = 4 × diameter on every mesh.
#
#   julia -t 16 --project=$HOME/Documents/workspace example/efie_lu_lowfrequency.jl

using LinearAlgebra
using CompScienceMeshes
using BEAST
using ParallelKMeans
using H2Trees
using AdaptiveCrossApproximation
using AdaptiveCrossApproximation: CombinedConvCrit, CombinedPivStrat
using AdaptiveCrossApproximation: RandomSampling, RandomSamplingPivoting
using AdaptiveCrossApproximation: LUWorkspace, SolveWorkspace

BLAS.set_num_threads(1)

tol = 1e-3
# As the default for the double-layer operators in the BEAST extension.
compressor = ACA(;
    rowpivoting=CombinedPivStrat([MaximumValue(), RandomSamplingPivoting(1)]),
    convergence=CombinedConvCrit([FNormEstimator(tol), RandomSampling(; tol=tol)]),
)

radius = 1.0
λ = 4 * 2radius
κ = 2π / λ

results = joinpath(@__DIR__, "efie_lu_lowfrequency.txt")
open(results, "w") do io
    return println(io, "N ntasks tassembly tws_lu tlu tws_solve tsolve")
end

# Icosphere with subdivision frequency ν: N = 30ν² RWG functions (up to ~500k).
for ν in [26, 37, 52, 73, 103, 129]
    Γ = meshicosphere(ν, radius)
    X = raviartthomas(Γ)
    N = numfunctions(X)
    t = Maxwell3D.singlelayer(; wavenumber=κ)
    E = Maxwell3D.planewave(; direction=ẑ, polarization=x̂, wavenumber=κ)
    e = assemble((n × E) × n, X)

    # One cluster tree on both axes: the LU requires the same tree object.
    tassembly = @elapsed begin
        builder = KMeansTreeBuilder(; numberofclusters=2, minvalues=128)
        cluster = KMeansTree(X; builder=builder)
        tree = BlockTree(cluster, cluster)
        H = HMatrix(
            t,
            X,
            X,
            tree;
            tol=tol,
            maxrank=50,
            compressor=compressor,
            ntasks=32,
            verbose=false,
        )
    end

    # The LU runs on ntasks tasks and overwrites H; the solve is serial.
    for ntasks in [16]
        tws_lu = @elapsed ws = LUWorkspace(H; ntasks=ntasks)
        tlu = @elapsed F = lu!(H, ws)
        tws_solve = @elapsed S = SolveWorkspace(F)
        tsolve = @elapsed u = S \ e

        @info "low frequency" N ntasks tassembly tws_lu tlu tws_solve tsolve
        open(results, "a") do io
            row = (
                N,
                ntasks,
                tassembly,
                tws_lu,
                tlu,
                tws_solve,
                tsolve,
            )
            return println(io, join(row, " "))
        end
    end
end
