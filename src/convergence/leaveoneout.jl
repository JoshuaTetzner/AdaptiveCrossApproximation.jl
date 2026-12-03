"""
    LeaveOneOutEstimator{E} <: ConvCrit

Leave-one-out stopping criterion for the fully pivoted ACA of a block of sampled
columns, `FullPivotingACA(FullPivoting(), LeaveOneOutEstimator(estimator))` with
`estimator` a [`FNormEstimator`](@ref) or [`WeightedFNormEstimator`](@ref).

The inner `estimator` proposes a first rank with its usual rule (use `sampled=true`)
and provides the reference norm. From there on a rank is accepted only if the
leave-one-out estimate

    sum_j norm(E[:, j])^2 / (1 - h_j)^2 <= tol^2 * reference^2

holds, otherwise the ACA continues by one pivot. `E` is the residual of interpolating
all sampled columns from the pivot rows by least squares and `h_j` the leverage of
column `j`; `E[:, j] / (1 - h_j)` is the error of column `j` when the interpolation is
fitted without it. This stands in for the error on unsampled columns. With
[`WeightedFNormEstimator`](@ref) every term of the sum carries the weight of its column,
as the reference norm does.

Everything is computed from the overwritten block: its pivot rows span the original
pivot rows and its trailing Schur complement is the ACA residual `R`, so that
`E = R (I - Q Q^H)` with `Q` an orthonormal basis of the pivot rows' adjoint.
Supported for full pivoting on the CPU only.

# Fields

  - `estimator::E`: inner criterion for the first rank and the reference norm
"""
struct LeaveOneOutEstimator{E<:AbstractFNormEstimator} <: ConvCrit
    estimator::E
end

# Buffers for blocks up to m×n, valid for the block's leading part (see the loop below).
mutable struct LeaveOneOutEstimatorFunctor{T,R<:Real,C<:AbstractFNormEstimatorFunctor} <:
               ConvCritFunctor
    estimator::C
    checkedrank::Int # last checked rank, 0 until the inner rule accepts one in this block
    zrank::Int       # rank of the first check, for which Z is valid
    E::Matrix{T}     # least-squares residual
    Q::Matrix{T}     # orthonormal basis of the pivot rows' adjoint, valid up to checkedrank
    Rq::Matrix{T}    # pivot rows' adjoint = Q Rq
    Z::Matrix{T}     # R Q at the first check
    h::Vector{R}     # leverages
    x::Vector{T}     # E v of the update
end

function _leaveoneoutbuffers(::Type{T}, m::Int, n::Int) where {T}
    r = min(m, n)
    return Matrix{T}(undef, m, n),
    zeros(T, n, r), zeros(T, r, r), zeros(T, m, r), zeros(real(T), n),
    zeros(T, m)
end

function _leaveoneoutfunctor(estimator, ::Type{T}, m::Int, n::Int) where {T}
    return LeaveOneOutEstimatorFunctor(estimator, 0, 0, _leaveoneoutbuffers(T, m, n)...)
end

function _buildconvcrit(cc::LeaveOneOutEstimator, A, rowidcs, colidcs, maxrank)
    estimator = _buildconvcrit(cc.estimator, A, rowidcs, colidcs, maxrank)
    return _leaveoneoutfunctor(estimator, eltype(A), length(rowidcs), length(colidcs))
end

function _buildconvcrit(cc::LeaveOneOutEstimator, A, nrows::Int, ncols::Int, maxrank)
    estimator = _buildconvcrit(cc.estimator, A, nrows, ncols, maxrank)
    return _leaveoneoutfunctor(estimator, eltype(A), nrows, ncols)
end

function reset!(
    convcrit::LeaveOneOutEstimatorFunctor{T},
    rowidcs::AbstractVector{<:Integer},
    colidcs::AbstractVector{<:Integer},
) where {T}
    reset!(convcrit.estimator, rowidcs, colidcs)
    m, n = length(rowidcs), length(colidcs)
    if size(convcrit.E, 1) < m || size(convcrit.E, 2) < n
        convcrit.E, convcrit.Q, convcrit.Rq, convcrit.Z, convcrit.h, convcrit.x =
            _leaveoneoutbuffers(T, max(m, size(convcrit.E, 1)), max(n, size(convcrit.E, 2)))
    end
    convcrit.checkedrank = 0
    convcrit.zrank = 0
    return nothing
end

tolerance(cc::LeaveOneOutEstimator) = tolerance(cc.estimator)
tolerance(cc::LeaveOneOutEstimatorFunctor) = tolerance(cc.estimator)

normF!(convcrit::LeaveOneOutEstimatorFunctor, A::AbstractMatrix) =
    normF!(convcrit.estimator, A)

usescolumnweights(cc::LeaveOneOutEstimator) = usescolumnweights(cc.estimator)
setcolumnweights!(convcrit::LeaveOneOutEstimatorFunctor, weights) =
    setcolumnweights!(convcrit.estimator, weights)

# Before the inner estimator accepts a rank, follow it; then check the leave-one-out
# estimate at that rank and, as the ACA continues, at every further rank. E, Q and h
# follow the ACA's row and column swaps of step `npivot`.
function (convcrit::LeaveOneOutEstimatorFunctor)(
    A::AbstractMatrix,
    norm²::Real,
    npivot::Int,
    nextrow::Int,
    nextcolumn::Int;
    sampled::Bool=false,
)
    m, n = size(A)
    E = view(convcrit.E, 1:m, 1:n)
    Q = view(convcrit.Q, 1:n, :)
    h = view(convcrit.h, 1:n)
    if iszero(convcrit.checkedrank)
        # The inner estimator follows the column swap of its weights itself.
        npivot, conv = convcrit.estimator(A, norm², npivot, nextrow, nextcolumn; sampled)
        conv && return npivot, conv
        w = _looweights(convcrit.estimator)
        for l in 1:npivot
            _pivotrowdirection!(Q, convcrit.Rq, A, l)
        end
        η² = _initleaveoneout!(E, view(convcrit.Z, 1:m, :), h, A, Q, npivot, w)
        convcrit.zrank = npivot
    else
        _followcolumnswap!(convcrit.estimator, npivot, nextcolumn)
        w = _looweights(convcrit.estimator)
        _followswaps!(E, Q, h, npivot, nextrow, nextcolumn)
        _pivotrowdirection!(Q, convcrit.Rq, A, npivot)
        η² = _updateleaveoneout!(E, h, view(convcrit.x, 1:m), Q, npivot, w)
    end
    convcrit.checkedrank = npivot
    estimator = convcrit.estimator
    return npivot, !(η² <= estimator.tol^2 * estimator.normUV^2)
end

function _followswaps!(E, Q, h, k, pivotrow, pivotcol)
    m, n = size(E)
    @inbounds if pivotrow != k
        for j in 1:n
            E[k, j], E[pivotrow, j] = E[pivotrow, j], E[k, j]
        end
    end
    @inbounds if pivotcol != k
        for i in k:m
            E[i, k], E[i, pivotcol] = E[i, pivotcol], E[i, k]
        end
        for l in 1:(k - 1)
            Q[k, l], Q[pivotcol, l] = Q[pivotcol, l], Q[k, l]
        end
        h[k], h[pivotcol] = h[pivotcol], h[k]
    end
    return nothing
end

# Column l of Q and Rq from pivot row l of the overwritten block (zero in the earlier
# pivot columns): modified Gram-Schmidt, applied twice.
function _pivotrowdirection!(Q::AbstractMatrix{T}, Rq, A, l) where {T}
    n = size(Q, 1)
    @inbounds for j in 1:n
        Q[j, l] = j < l ? zero(T) : conj(A[l, j])
    end
    @inbounds for pass in 1:2, p in 1:(l - 1)
        d = zero(T)
        @simd for j in 1:n
            d += conj(Q[j, p]) * Q[j, l]
        end
        Rq[p, l] = pass == 1 ? d : Rq[p, l] + d
        @simd for j in 1:n
            Q[j, l] -= d * Q[j, p]
        end
    end
    ρ² = zero(real(T))
    @inbounds @simd for j in 1:n
        ρ² += abs2(Q[j, l])
    end
    ρ = sqrt(ρ²)
    Rq[l, l] = ρ
    @inbounds @simd for j in 1:n
        Q[j, l] /= ρ
    end
    return nothing
end

# Weight of column j in the leave-one-out sum; `nothing` for equal weights.
@inline _looweight(::Nothing, j) = true
@inline _looweight(w::AbstractVector, j) = @inbounds w[j]

# First check at rank k: Z = R Q, E = R (I - Q Q^H) = [0; [0 T] - Z Q^H] with the trailing
# block T of A, leverages h; returns the leave-one-out estimate with column weights w.
function _initleaveoneout!(E::AbstractMatrix{T}, Z, h, A, Q, k, w=nothing) where {T}
    m, n = size(A)
    rows = (k + 1):m
    Zk = view(Z, rows, 1:k)
    mul!(Zk, view(A, rows, (k + 1):n), view(Q, (k + 1):n, 1:k))
    fill!(view(E, rows, 1:k), zero(T))
    copyto!(view(E, rows, (k + 1):n), view(A, rows, (k + 1):n))
    mul!(view(E, rows, :), Zk, adjoint(view(Q, :, 1:k)), -1, 1)
    fill!(h, zero(eltype(h)))
    @inbounds for l in 1:k, j in 1:n
        h[j] += abs2(Q[j, l])
    end
    η² = zero(eltype(h))
    @inbounds for j in 1:n
        c = zero(eltype(h))
        @simd for i in rows
            c += abs2(E[i, j])
        end
        η² += _looweight(w, j) * c / max(1 - h[j], 1e-12)^2
    end
    return η²
end

# New direction v = Q[:, k] at rank k: E -= (E v) v^H, h += |v|^2 and the leave-one-out
# estimate in one pass. Rows before k are pivot rows, where E vanishes.
function _updateleaveoneout!(E::AbstractMatrix{T}, h, x, Q, k, w=nothing) where {T}
    m, n = size(E)
    rows = k:m
    v = view(Q, :, k)
    @inbounds begin
        for i in rows
            x[i] = zero(T)
        end
        for j in 1:n
            vj = v[j]
            @simd for i in rows
                x[i] += E[i, j] * vj
            end
        end
        η² = zero(eltype(h))
        for j in 1:n
            vj = conj(v[j])
            hj = h[j] + abs2(vj)
            h[j] = hj
            c = zero(eltype(h))
            @simd for i in rows
                e = E[i, j] - x[i] * vj
                E[i, j] = e
                c += abs2(e)
            end
            η² += _looweight(w, j) * c / max(1 - hj, 1e-12)^2
        end
    end
    return η²
end
