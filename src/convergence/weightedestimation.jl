"""
    WeightedFNormEstimator{F} <: ConvCrit

Frobenius norm criterion for the fully pivoted ACA of a block of sampled columns, where
column `j` of the block stands for `W_j` columns of the full block. Use it inside
[`LeaveOneOutEstimator`](@ref).

The weights are passed per block (`colweights` of the [`FullPivotingACA`](@ref) call),
e.g. the stratified weights of [`stratifiedweights`](@ref); without them all columns
weigh the same. With `w_j = n W_j / sum(W)`, normalized to mean one over the `n` sampled
columns, the reference norm is

    normUV^2 = sum_j w_j * norm(A[:, j])^2

from the original block. The residual is weighted the same way,
`sum_j w_j norm(R[:, j])^2` over the non-pivot columns, and with `sampled=true`
rescaled by `sum(w) / sum_{j non-pivot} w_j`, the weighted form of the `n / (n - k)` of
[`FNormEstimator`](@ref); equal weights give exactly the `FNormEstimator` decisions.
The leave-one-out estimate weights the error of column `j` by `w_j` as well. The
relative error estimate of the leave-one-out check is therefore

    sqrt(sum_j W_j norm(E[:, j])^2 / (1 - h_j)^2 / sum_j W_j norm(A[:, j])^2).

If the weights are the numbers of columns that each sample represents, the reference
norm is the Frobenius norm of the full block when every column is sampled. The basis
of the block is not affected by the weights. Supported for full pivoting on the CPU only.

# Fields

  - `tol::F`: relative tolerance threshold
"""
struct WeightedFNormEstimator{F} <: AbstractFNormEstimator
    tol::F
end

mutable struct WeightedFNormEstimatorFunctor{F} <: AbstractFNormEstimatorFunctor
    normUV::F
    tol::F
    weights::Vector{F}   # mean one, follow the column swaps of the ACA
end

function (cc::WeightedFNormEstimator{F})(nidcs::Int) where {F}
    return WeightedFNormEstimatorFunctor(zero(F), cc.tol, ones(F, nidcs))
end

_buildconvcrit(cc::WeightedFNormEstimator, A, rowidcs, colidcs, maxrank) =
    cc(length(colidcs))
_buildconvcrit(cc::WeightedFNormEstimator, A, nrefidcs::Int, nidcs::Int, maxrank) = cc(nidcs)

function reset!(
    convcrit::WeightedFNormEstimatorFunctor{F},
    ::AbstractVector{<:Integer},
    idcs::AbstractVector{<:Integer},
) where {F}
    resize!(convcrit.weights, length(idcs))
    fill!(convcrit.weights, one(F))
    convcrit.normUV = zero(F)
    return nothing
end

tolerance(cc::WeightedFNormEstimator) = cc.tol
tolerance(cc::WeightedFNormEstimatorFunctor) = cc.tol

"""
    usescolumnweights(convcrit) -> Bool

Whether the convergence criterion `convcrit` (a [`ConvCrit`](@ref)) uses the column
weights passed to the [`FullPivotingACA`](@ref) call.
"""
usescolumnweights(::ConvCrit) = false
usescolumnweights(::WeightedFNormEstimator) = true

# Column weights of the next block (after `reset!`), normalized to mean one. Criteria
# without weights ignore them.
setcolumnweights!(::ConvCritFunctor, _) = nothing
function setcolumnweights!(convcrit::WeightedFNormEstimatorFunctor{F}, weights) where {F}
    n = length(convcrit.weights)
    length(weights) == n ||
        throw(DimensionMismatch("one column weight is required per column"))
    scale = F(n) / F(sum(weights))
    isfinite(scale) && scale > 0 ||
        throw(ArgumentError("column weights must have a positive finite sum"))
    @inbounds for j in 1:n
        convcrit.weights[j] = F(weights[j]) * scale
    end
    return nothing
end

# The weights follow the column swap of ACA step `k`; criteria without weights ignore it.
_followcolumnswap!(::ConvCritFunctor, _, _) = nothing
function _followcolumnswap!(convcrit::WeightedFNormEstimatorFunctor, k, pivotcol)
    w = convcrit.weights
    @inbounds w[k], w[pivotcol] = w[pivotcol], w[k]
    return nothing
end

# Weights of the leave-one-out sum in the current column order, `nothing` for equal ones.
_looweights(::ConvCritFunctor) = nothing
_looweights(convcrit::WeightedFNormEstimatorFunctor) = convcrit.weights

# Fully pivoted ACA: reference norm of the block before it is overwritten.
function normF!(convcrit::WeightedFNormEstimatorFunctor{F}, A::AbstractMatrix) where {F}
    m, n = size(A)
    length(convcrit.weights) == n ||
        throw(DimensionMismatch("one column weight is required per column"))
    weightedenergy = zero(promote_type(real(eltype(A)), F))
    @inbounds for j in 1:n
        columnenergy = zero(real(eltype(A)))
        for i in 1:m
            columnenergy += abs2(A[i, j])
        end
        weightedenergy += convcrit.weights[j] * columnenergy
    end
    convcrit.normUV = sqrt(weightedenergy)
    return nothing
end

# Fully pivoted ACA after pivot `npivot`: the weights follow the column swap of this
# step, then the weighted residual sum_j w_j norm(R[:, j])^2 of the residual block
# A[npivot+1:m, npivot+1:n] is compared with the weighted reference norm. With `sampled`,
# it is rescaled by sum(w) / sum_{j > npivot} w_j, the weighted form of n / (n - npivot):
# the pivot columns have no residual.
function (convcrit::WeightedFNormEstimatorFunctor)(
    A::AbstractMatrix{K}, ::Real, npivot::Int, ::Int, nextcolumn::Int; sampled::Bool=false
) where {K}
    _followcolumnswap!(convcrit, npivot, nextcolumn)
    m, n = size(A)
    w = convcrit.weights
    residual² = restweight = zero(promote_type(real(K), eltype(w)))
    @inbounds for j in (npivot + 1):n
        columnenergy = zero(real(K))
        @simd for i in (npivot + 1):m
            columnenergy += abs2(A[i, j])
        end
        residual² += w[j] * columnenergy
        restweight += w[j]
    end
    correction² = sampled && restweight > 0 ? n / restweight : one(restweight)
    return npivot, !(residual² * correction² <= convcrit.tol^2 * convcrit.normUV^2)
end
