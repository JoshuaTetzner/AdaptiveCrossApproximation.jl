"""
    PivStrat

Abstract base type for pivoting strategies in cross approximation algorithms.

Pivoting strategies determine which row or column to select at each iteration of the
ACA algorithm. Concrete subtypes are typically stateless and callable, creating
stateful [`PivStratFunctor`](@ref) instances when invoked with index information.

# Subtypes by Category

  - [`GeoPivStrat`](@ref): Geometric strategies (e.g., fill distance, Leja points)
  - [`ValuePivStrat`](@ref): Value-based strategies (e.g., maximum absolute value)
  - [`ConvPivStrat`](@ref): Convergence-driven strategies (e.g., random sampling)
  - [`FullPivStrat`](@ref): Strategies on the complete residual block, for
    [`FullPivotingACA`](@ref) (e.g., full pivoting)

# Interface

Concrete subtypes should implement:

  - `(strategy::MyPivStrat)(len::Int)`: Create functor for `len` indices
  - `(strategy::MyPivStrat)(idcs::AbstractArray{Int})`: Create functor for index array
"""
abstract type PivStrat end

"""
    PivStratFunctor

Abstract base type for stateful pivoting functors.

Functors maintain state during the pivot selection process (e.g., tracking which
indices have been used). Created by calling a [`PivStrat`](@ref) instance with
index information.

# Interface

Concrete subtypes should implement:

  - `(functor::MyPivStratFunctor)()`: Select initial pivot (no data available)
  - `(functor::MyPivStratFunctor)(rc::AbstractArray)`: Select next pivot based on
    row/column data
"""
abstract type PivStratFunctor end

"""
    GeoPivStrat <: PivStrat

Abstract type for geometric/spatial pivoting strategies.

These strategies select pivots based on spatial/geometric properties rather than
matrix values. Useful when geometric information about rows/columns is available.

# Concrete Types

  - [`FillDistance`](@ref): Maximizes minimum distance to already selected points
  - [`Leja2`](@ref): Selects the point farthest from the current pivot set
"""
abstract type GeoPivStrat <: PivStrat end

"""
    ValuePivStrat <: PivStrat

Abstract type for value-based pivoting strategies.

These strategies select pivots based on matrix element values sampled during the
ACA algorithm. Most common approach for general matrices.

# Concrete Types

  - [`MaximumValue`](@ref): Selects index with maximum absolute value (standard ACA)
"""
abstract type ValuePivStrat <: PivStrat end

"""
    ConvPivStrat <: PivStrat

Abstract type for convergence-driven pivoting strategies.

These strategies adapt their behavior based on convergence information or use
randomization to improve robustness.

# Concrete Types

  - [`AdaptiveCrossApproximation.RandomSamplingPivoting`](@ref): Selects pivots from
    convergence samples
"""
abstract type ConvPivStrat <: PivStrat end

"""
    FullPivStrat <: PivStrat

Abstract type for pivoting strategies of [`FullPivotingACA`](@ref), which select the
row and the column of each pivot together from the complete residual block.

# Concrete Types

  - [`FullPivoting`](@ref): Selects the largest residual entry

# Interface

Concrete subtypes should implement:

  - `(strategy::MyFullPivStrat)(nrows::Int, ncols::Int)`: Create functor for blocks up
    to `nrows × ncols`
  - `reset!(functor, rowidcs, colidcs)`: Prepare the functor for a new block
  - `(functor::MyFullPivStratFunctor)(A::AbstractMatrix, k::Int)`: Select the pivot
    `(row, column)` of step `k` from the residual block `A[k:end, k:end]` and record it
"""
abstract type FullPivStrat <: PivStrat end

"""
    GeoPivStratFunctor <: PivStratFunctor

Abstract type for stateful geometric pivoting functors.
"""
abstract type GeoPivStratFunctor <: PivStratFunctor end

"""
    ConvPivStratFunctor <: PivStratFunctor

Abstract type for stateful convergence-driven pivoting functors.
"""
abstract type ConvPivStratFunctor <: PivStratFunctor end

"""
    ValuePivStratFunctor <: PivStratFunctor

Abstract type for stateful value-based pivoting functors.
"""
abstract type ValuePivStratFunctor <: PivStratFunctor end

"""
    FullPivStratFunctor <: PivStratFunctor

Abstract type for stateful pivoting functors of [`FullPivotingACA`](@ref).
"""
abstract type FullPivStratFunctor <: PivStratFunctor end

_buildpivstrat(strat::PivStrat, _, idcs) = strat(idcs)

function Base.resize!(functor::PivStratFunctor, args...)
    return throw(ArgumentError("resize! is not implemented for $(typeof(functor))."))
end

function reset!(functor::PivStratFunctor, args...)
    return throw(ArgumentError("reset! is not implemented for $(typeof(functor))."))
end

# A strategy builds its functor for the algorithms it supports, e.g. `(idcs)` for ACA or
# `(nrows, ncols)` for FullPivotingACA.
function (strat::PivStrat)(args...)
    return throw(
        ArgumentError("$(typeof(strat)) is not implemented for arguments $(typeof(args)).")
    )
end

@inline function _centroid(
    refpos::Vector{SVector{D,F}}, refidcs::AbstractVector{<:Integer}
) where {D,F<:Real}
    c = zero(SVector{D,F})
    @inbounds for i in eachindex(refidcs)
        c += refpos[Int(refidcs[i])]
    end
    return c / length(refidcs)
end

"""
    update_refcentroid!(functor::PivStratFunctor, refidcs)

Update the stored reference-domain centroid in pivoting functors that track it.
The default implementation is a no-op; concrete subtypes override as needed.
"""
function update_refcentroid!(functor::PivStratFunctor, _::AbstractVector{<:Integer})
    return functor
end
