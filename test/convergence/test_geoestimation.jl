using AdaptiveCrossApproximation
using LinearAlgebra
using Random
using StaticArrays
using Test

# Reference cluster in the unit cube and sampled positions around its centroid, at
# radii in [3, 8], or all at radius 5 (equal weights).
function _geogeometry(nref, nsampled; equidistant)
    refpos = [@SVector rand(3) for _ in 1:nref]
    centroid = sum(refpos) / nref
    pos = map(1:nsampled) do _
        radius = equidistant ? 5.0 : 3.0 + 5.0 * rand()
        return centroid + radius * normalize(@SVector randn(3))
    end
    return refpos, pos
end

_geokernel(::Type{Float64}, x, y) = inv(norm(x - y))
_geokernel(::Type{ComplexF64}, x, y) = cis(2 * norm(x - y)) / norm(x - y)

# Distance weights d^3 of the sampled positions from the reference centroid.
_geoweights(refpos, pos) = [norm(p - sum(refpos) / length(refpos))^3 for p in pos]

@testset "geoestimation.jl" begin
    @testset "Fully pivoted ACA, T=$T" for T in (Float64, ComplexF64)
        Random.seed!(1)
        for equidistant in (false, true)
            refpos, pos = _geogeometry(30, 25; equidistant)
            A = T[_geokernel(T, x, y) for x in refpos, y in pos]
            rows, cols = collect(1:30), collect(1:25)
            criterion = GeoFNormEstimator(1e-4, refpos, pos)

            w = _geoweights(refpos, pos)
            reference² = 25 * sum(w[j] * sum(abs2, A[:, j]) for j in 1:25) / sum(w)
            convcrit = AdaptiveCrossApproximation._buildconvcrit(
                criterion, A, rows, cols, 25
            )
            AdaptiveCrossApproximation.normF!(convcrit, A)
            @test convcrit.normUV^2 ≈ reference²
            equidistant && @test reference² ≈ sum(abs2, A)

            if equidistant
                weighted = FullPivotingACA(FullPivoting(), criterion)
                ordinary = FullPivotingACA(FullPivoting(), FNormEstimator(1e-4))
                for sampled in (false, true)
                    @test weighted(copy(A); sampled, rowidcs=rows, colidcs=cols) ==
                        ordinary(copy(A); sampled)
                end
            end
        end

        # The weighted reference changes only the stopping scale: the dominant first
        # pivot stays the same, but the tail of the far column is kept. Rows 2 and 3 of
        # refpos have their centroid at the origin; the block's columns pos[3] and
        # pos[1] lie at distances 0.01 and 1.
        refpos = [SVector(5.0, 0.0, 0.0), SVector(-1.0, 0.0, 0.0), SVector(1.0, 0.0, 0.0)]
        pos = [SVector(0.0, 1.0, 0.0), SVector(0.0, 10.0, 0.0), SVector(0.0, 0.01, 0.0)]
        rowidcs, colidcs = [2, 3], [3, 1]
        B = T[10 0; 0 1]
        weighted = FullPivotingACA(FullPivoting(), GeoFNormEstimator(0.2, refpos, pos))
        ordinary = FullPivotingACA(FullPivoting(), FNormEstimator(0.2))
        for sampled in (false, true)
            ordinaryresult = ordinary(copy(B), 2; sampled)
            weightedresult = weighted(copy(B), 2; sampled, rowidcs, colidcs)
            @test first(ordinaryresult) == 1
            @test first(weightedresult) == 2
            @test weightedresult[2][1] == ordinaryresult[2][1]
            @test weightedresult[3][1] == ordinaryresult[3][1]
        end
        @test_throws DimensionMismatch weighted(copy(B), 2; rowidcs, colidcs=[3])
    end

    @testset "ACA, T=$T" for T in (Float64, ComplexF64)
        Random.seed!(2)
        m, n, r = 30, 25, 6
        rows, cols = collect(1:m), collect(1:n)
        for equidistant in (false, true)
            refpos, pos = _geogeometry(m, n; equidistant)
            w = _geoweights(refpos, pos)

            # Exact rank r: the accumulated reference converges to the weighted norm of
            # the block and the approximation stays exact.
            A = randn(T, m, r) * randn(T, r, n)
            reference = sqrt(n * sum(w[j] * sum(abs2, A[:, j]) for j in 1:n) / sum(w))
            for criterion in (
                GeoFNormEstimator(1e-12, refpos, pos),
                FNormExtrapolator(GeoFNormEstimator(1e-12, refpos, pos)),
            )
                aca = ACA(MaximumValue(), MaximumValue(), criterion)
                compressor = aca(A, rows, cols, n)
                colbuffer, rowbuffer = zeros(T, m, n), zeros(T, n, n)
                npivot = compressor(
                    A, colbuffer, rowbuffer, zeros(Int, n), zeros(Int, n), rows, cols, n
                )
                estimator = criterion isa GeoFNormEstimator ? compressor.convergence :
                    compressor.convergence.estimator
                @test estimator.normUV ≈ reference rtol = 1e-8
                @test norm(colbuffer[:, 1:npivot] * rowbuffer[1:npivot, :] - A) <=
                    1e-10 * norm(A)
            end

            # Equal distances reproduce FNormEstimator.
            if equidistant
                K = T[_geokernel(T, x, y) for x in refpos, y in pos]
                results = map((
                    GeoFNormEstimator(1e-4, refpos, pos), FNormEstimator(1e-4)
                )) do criterion
                    compressor = ACA(MaximumValue(), MaximumValue(), criterion)(
                        K, rows, cols, n
                    )
                    rowsel, colsel = zeros(Int, n), zeros(Int, n)
                    npivot = compressor(
                        K, zeros(T, m, n), zeros(T, n, n), rowsel, colsel, rows, cols, n
                    )
                    return npivot, rowsel[1:npivot], colsel[1:npivot],
                    compressor.convergence.normUV
                end
                @test results[1][1:3] == results[2][1:3]
                @test results[1][4] ≈ results[2][4]
            end
        end
    end

    @testset "IACA, T=$T" for T in (Float64, ComplexF64)
        Random.seed!(3)
        m, n, maxrank, tol = 30, 25, 20, 1e-4
        for equidistant in (false, true)
            refpos, pos = _geogeometry(m, n; equidistant)
            w = _geoweights(refpos, pos)
            K = T[_geokernel(T, x, y) for x in refpos, y in pos]

            # Geometric columns sample the columns of K, geometric rows the rows of its
            # transpose; either way the reference side is the cluster of `refpos`.
            for geometriccolumns in (true, false)
                A = geometriccolumns ? K : transpose(K)
                rows, cols = collect(1:size(A, 1)), collect(1:size(A, 2))
                (geonorm, geosamples), (fnorm, fsamples) = map((
                    GeoFNormEstimator(tol, refpos, pos), FNormEstimator(tol)
                )) do estimator
                    iaca = if geometriccolumns
                        IACA(
                            MaximumValue(),
                            MimicryPivoting(refpos, pos),
                            FNormExtrapolator(estimator),
                        )
                    else
                        IACA(
                            MimicryPivoting(refpos, pos),
                            MaximumValue(),
                            FNormExtrapolator(estimator),
                        )
                    end
                    compressor = iaca(rows, cols, maxrank)
                    npivot, rowsel, colsel = compressor(
                        A,
                        zeros(T, size(A, 1), maxrank),
                        zeros(T, maxrank, size(A, 2)),
                        zeros(Int, maxrank),
                        zeros(Int, maxrank),
                        rows,
                        cols,
                        maxrank,
                    )
                    samples = geometriccolumns ? colsel : rowsel
                    return compressor.convergence.estimator.normUV, samples
                end

                samplenorms = [
                    geometriccolumns ? norm(A[:, j]) : norm(A[j, :]) for j in geosamples
                ]
                @test geonorm ≈
                    sum(w[geosamples] .* samplenorms) / sum(w[geosamples])
                if equidistant
                    @test geosamples == fsamples
                    @test geonorm ≈ fnorm
                end
            end
        end
    end
end
