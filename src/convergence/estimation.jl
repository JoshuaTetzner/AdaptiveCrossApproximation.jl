"""
    FNormEstimator{F} <: ConvCrit

Frobenius norm-based convergence criterion for ACA and IACA.

Dispatches on input type: matrix arguments follow the ACA path (accumulated Frobenius
norm), vector arguments follow the IACA path (moving-average norm).

# Fields

  - `tol::F`: Relative tolerance threshold
"""
# Supertypes of FNormEstimator and WeightedFNormEstimator, which differ only in how the
# reference norm `normUV` is accumulated; the stopping decisions are shared.
abstract type AbstractFNormEstimator <: ConvCrit end
abstract type AbstractFNormEstimatorFunctor <: ConvCritFunctor end

mutable struct FNormEstimator{F} <: AbstractFNormEstimator
    tol::F
end

mutable struct FNormEstimatorFunctor{F} <: AbstractFNormEstimatorFunctor
    normUV::F
    tol::F
end

function (cc::FNormEstimator{F})() where {F}
    return FNormEstimatorFunctor(F(0.0), cc.tol)
end

_buildconvcrit(cc::FNormEstimator, A, rowidcs, colidcs, maxrank) = cc()

function reset!(convcrit::FNormEstimatorFunctor)
    convcrit.normUV = zero(convcrit.normUV)
    return nothing
end

tolerance(cc::FNormEstimator) = cc.tol
tolerance(cc::FNormEstimatorFunctor) = cc.tol

function normF!(
    convcrit::FNormEstimatorFunctor, rcbuffer::AbstractVector{K}, npivot::Int
) where {K}
    convcrit.normUV = ((npivot - 1) * convcrit.normUV + norm(rcbuffer)) / npivot
    return nothing
end

# IACA passes the global index of the sample, which only weighted estimators use.
function normF!(
    convcrit::FNormEstimatorFunctor, rcbuffer::AbstractVector, npivot::Int, _::Integer
)
    return normF!(convcrit, rcbuffer, npivot)
end

function (convcrit::AbstractFNormEstimatorFunctor)(
    rowbuffer::AbstractMatrix{K},
    colbuffer::AbstractMatrix{K},
    npivot::Int,
    maxrows::Int,
    maxcolumns::Int,
) where {K}
    @views rnorm = norm(rowbuffer[npivot, 1:maxcolumns])
    @views cnorm = norm(colbuffer[1:maxrows, npivot])
    # The row is scaled by the pivot, so only the update norm `rnorm * cnorm`
    # carries the matrix scale. A one-sided zero first pivot retries another row.
    if rnorm * cnorm <= _zeroresidualtol(convcrit, K)
        return npivot - 1, npivot == 1 && !(iszero(rnorm) && iszero(cnorm))
    end
    normF!(convcrit, rowbuffer, colbuffer, npivot, maxrows, maxcolumns)
    return npivot, rnorm * cnorm > convcrit.tol * convcrit.normUV
end

function (convcrit::AbstractFNormEstimatorFunctor)(
    rcbuffer::AbstractVector{K}, npivot::Int
) where {K}
    rcnorm = norm(rcbuffer)
    (rcnorm <= _zeroresidualtol(convcrit, K)) && (return npivot - 1, false)
    return npivot, rcnorm > convcrit.tol * convcrit.normUV
end

# Fully pivoted ACA: reference norm of the block before it is overwritten.
function normF!(convcrit::FNormEstimatorFunctor, A::AbstractMatrix)
    convcrit.normUV = sqrt(sum(abs2, A))
    return nothing
end

# Fully pivoted ACA: `norm²` is the squared norm of the residual block A[k+1:m, k+1:n]
# after pivot `npivot`; with `sampled`, rescaled for the `n` sampled columns.
function (convcrit::AbstractFNormEstimatorFunctor)(
    A::AbstractMatrix{K}, norm²::Real, npivot::Int, ::Int, ::Int; sampled::Bool=false
) where {K}
    n = size(A, 2)
    correction² = sampled ? real(K)(n) / real(K)(n - npivot) : one(real(K))
    return npivot, !(norm² * correction² <= convcrit.tol^2 * convcrit.normUV^2)
end
