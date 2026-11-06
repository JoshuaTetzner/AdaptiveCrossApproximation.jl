using AdaptiveCrossApproximation
using LinearAlgebra
using Random
using Test

# Leave-one-out estimate by refitting without each column j.
function _leaveoneout_reference(S, rows)
    η² = 0.0
    for j in axes(S, 2)
        cols = setdiff(axes(S, 2), j)
        prediction = S[:, cols] * pinv(S[rows, cols]) * S[rows, j]
        η² += sum(abs2, S[:, j] - prediction)
    end
    return η²
end

@testset "leaveoneoutaca.jl" begin
    extended = 0
    @testset "Sampled blocks, T=$T, $m x $n" for T in (Float64, ComplexF64), (m, n) in ((60, 25), (20, 25))
        tol = 1e-3
        for seed in 1:20
            Random.seed!(seed)
            σ = exp10.(-range(0, 6; length=min(m, n)))
            X = Matrix(qr(randn(T, m, min(m, n))).Q)
            Y = Matrix(qr(randn(T, n, min(m, n))).Q)
            S = X * Diagonal(σ) * Y' .+ 1e-7 .* randn(T, m, n)
            k0, _, _ = FullPivotingACA(FullPivoting(), FNormEstimator(tol))(copy(S); sampled=true)
            L, Ifull, Jfull = FullPivotingACA(FullPivoting(), FNormEstimator(0.0))(copy(S))

            A = copy(S)
            criterion = LeaveOneOutEstimator(FNormEstimator(tol))
            aca = FullPivotingACA(FullPivoting(), criterion)
            rank, rows, cols = aca(A; sampled=true)
            @test A != S  # works in place
            @test rank >= k0
            @test rows == Ifull[1:rank] && cols == Jfull[1:rank]
            if rank < min(m, n)
                @test _leaveoneout_reference(S, rows) <= tol^2 * sum(abs2, S) * (1 + 1e-8)
            end
            if rank > k0
                extended += 1
                @test _leaveoneout_reference(S, Ifull[1:(rank - 1)]) > tol^2 * sum(abs2, S)
            end
        end
    end
    @test extended > 0  # the leave-one-out check added pivots in some blocks

    @testset "Exact low rank, T=$T" for T in (Float64, ComplexF64)
        Random.seed!(7)
        S = randn(T, 45, 4) * randn(T, 4, 25)
        criterion = LeaveOneOutEstimator(FNormEstimator(1e-8))
        aca = FullPivotingACA(FullPivoting(), criterion)
        rank, rows, _ = aca(copy(S); sampled=true)
        @test rank == 4
        @test norm(S - S * pinv(S[rows, :]) * S[rows, :]) <= 1e-10 * norm(S)
    end

    @testset "maxrank and exhausted rank" begin
        Random.seed!(11)
        S = randn(ComplexF64, 30, 12)
        criterion = LeaveOneOutEstimator(FNormEstimator(1e-3))
        aca = FullPivotingACA(FullPivoting(), criterion)
        @test first(aca(copy(S), 5; sampled=true)) == 5
        @test first(aca(copy(S); sampled=true)) == 12  # random block: all columns needed
        rank, rows, cols = aca(zeros(ComplexF64, 6, 4); sampled=true)
        @test rank == 0 && isempty(rows) && isempty(cols)
    end
end
