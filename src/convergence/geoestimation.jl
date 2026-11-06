"""
    GeoFNormEstimator{F,D,P} <: ConvCrit

Frobenius norm criterion with a distance-weighted reference norm, for blocks whose
columns (or IACA samples) are geometrically sampled.

Stops like [`FNormEstimator`](@ref), but every sample `j` enters the reference norm
`normUV` with the weight `d_j^3`, the cubed distance of its basis function `pos[j]`
from the centroid of the reference basis functions `refpos[refidcs]`. With equal
distances it reduces to `FNormEstimator`:

  - fully pivoted ACA (sampled columns):
    `normUV^2 = n * sum(d_j^3 * norm(A[:, j])^2) / sum(d_j^3)` from the original block
    of `n` columns;
  - ACA: `normUV^2 = n * norm(U * V * Diagonal(d.^3))^2 / sum(d.^3)` over the columns,
    accumulated pivot by pivot;
  - IACA: `normUV = sum(d_i^3 * norm(rc_i)) / sum(d_i^3)` over the sampled rows or
    columns `rc_i`, accumulated pivot by pivot.

The reference side is the rows for the (fully pivoted) ACA and the side opposite the
geometric pivoting for IACA; use the positions of the geometric pivoting there. Wrap
it in [`FNormExtrapolator`](@ref) or [`PhaseExtrapolator`](@ref) for IACA. Not
supported by the CUDA callable.

# Fields

  - `tol::F`: relative tolerance threshold
  - `refpos::Vector{SVector{D,P}}`: positions of the reference basis functions
  - `pos::Vector{SVector{D,P}}`: positions of the sampled basis functions
"""
struct GeoFNormEstimator{F,D,P<:Real} <: AbstractFNormEstimator
    tol::F
    refpos::Vector{SVector{D,P}}
    pos::Vector{SVector{D,P}}
end

mutable struct GeoFNormEstimatorFunctor{F,D,P<:Real} <: AbstractFNormEstimatorFunctor
    convergence::GeoFNormEstimator{F,D,P}
    normUV::F
    tol::F
    refcentroid::SVector{D,P}
    largestdistance²::P   # weights are scaled by it to stay finite
    weights::Vector{F}    # of the sampled indices `idcs` of the block
    totalweight::F        # sum of `weights`
    sampleweight::F       # sum of the weights of the IACA samples so far
end

function (cc::GeoFNormEstimator{F,D,P})(nidcs::Int) where {F,D,P}
    return GeoFNormEstimatorFunctor(
        cc, zero(F), cc.tol, zero(SVector{D,P}), one(P), zeros(F, nidcs), zero(F), zero(F)
    )
end

function (cc::GeoFNormEstimator)(
    refidcs::AbstractVector{<:Integer}, idcs::AbstractVector{<:Integer}
)
    convcrit = cc(length(idcs))
    reset!(convcrit, refidcs, idcs)
    return convcrit
end

_buildconvcrit(cc::GeoFNormEstimator, A, refidcs, idcs, maxrank) = cc(refidcs, idcs)
_buildconvcrit(cc::GeoFNormEstimator, A, nrefidcs::Int, nidcs::Int, maxrank) = cc(nidcs)

function reset!(
    convcrit::GeoFNormEstimatorFunctor{F,D,P},
    refidcs::AbstractVector{<:Integer},
    idcs::AbstractVector{<:Integer},
) where {F,D,P}
    pos = convcrit.convergence.pos
    convcrit.refcentroid = _centroid(convcrit.convergence.refpos, refidcs)
    largestdistance², smallestdistance² = zero(P), P(Inf)
    for idx in idcs
        distance² = sum(abs2, pos[idx] - convcrit.refcentroid)
        largestdistance² = max(largestdistance², distance²)
        smallestdistance² = min(smallestdistance², distance²)
    end
    isfinite(largestdistance²) && smallestdistance² > 0 || throw(
        ArgumentError(
            "sampled basis functions must have a positive distance from the " *
            "reference centroid",
        ),
    )
    convcrit.largestdistance² = largestdistance²
    resize!(convcrit.weights, length(idcs))
    convcrit.totalweight = zero(F)
    for (j, idx) in enumerate(idcs)
        convcrit.weights[j] = _geoweight(convcrit, idx)
        convcrit.totalweight += convcrit.weights[j]
    end
    convcrit.sampleweight = zero(F)
    convcrit.normUV = zero(F)
    return nothing
end

tolerance(cc::GeoFNormEstimator) = cc.tol
tolerance(cc::GeoFNormEstimatorFunctor) = cc.tol

@inline function _geoweight(convcrit::GeoFNormEstimatorFunctor{F}, idx::Integer) where {F}
    distance² =
        sum(abs2, convcrit.convergence.pos[idx] - convcrit.refcentroid) /
        convcrit.largestdistance²
    return F(distance² * sqrt(distance²))
end

# ACA: the recurrence of `normF!` for norm(U * V) with column-weighted row products.
function normF!(
    convcrit::GeoFNormEstimatorFunctor,
    rowbuffer::AbstractMatrix{K},
    colbuffer::AbstractMatrix{K},
    npivot::Int,
    maxrows::Int,
    maxcolumns::Int,
) where {K}
    weights = convcrit.weights
    rnorm² = zero(real(K))
    @inbounds for c in 1:maxcolumns
        rnorm² += weights[c] * abs2(rowbuffer[npivot, c])
    end
    @views delta_sq = sum(abs2, colbuffer[1:maxrows, npivot]) * rnorm²
    for j in 1:(npivot - 1)
        rdot = zero(K)
        @inbounds for c in 1:maxcolumns
            rdot += weights[c] * conj(rowbuffer[npivot, c]) * rowbuffer[j, c]
        end
        @views delta_sq +=
            2 * real(dot(colbuffer[1:maxrows, npivot], colbuffer[1:maxrows, j]) * rdot)
    end
    convcrit.normUV = sqrt(convcrit.normUV^2 + maxcolumns / convcrit.totalweight * delta_sq)
    return nothing
end

# IACA: weighted moving average of the sample norms; `idx` is the sample's global index.
function normF!(
    convcrit::GeoFNormEstimatorFunctor, rcbuffer::AbstractVector, npivot::Int, idx::Integer
)
    weight = _geoweight(convcrit, idx)
    sampleweight = convcrit.sampleweight + weight
    convcrit.normUV =
        (convcrit.sampleweight * convcrit.normUV + weight * norm(rcbuffer)) / sampleweight
    convcrit.sampleweight = sampleweight
    return nothing
end

# Fully pivoted ACA: reference norm of the block before it is overwritten.
function normF!(convcrit::GeoFNormEstimatorFunctor{F}, A::AbstractMatrix) where {F}
    m, n = size(A)
    length(convcrit.weights) == n ||
        throw(DimensionMismatch("one sampled index is required per column"))
    weightedenergy = zero(promote_type(real(eltype(A)), F))
    @inbounds for j in 1:n
        columnenergy = zero(real(eltype(A)))
        for i in 1:m
            columnenergy += abs2(A[i, j])
        end
        weightedenergy += convcrit.weights[j] * columnenergy
    end
    convcrit.normUV = sqrt(n * weightedenergy / convcrit.totalweight)
    return nothing
end
