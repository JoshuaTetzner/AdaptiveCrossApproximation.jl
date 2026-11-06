"""
    FullPivoting <: FullPivStrat

Pivoting strategy of [`FullPivotingACA`](@ref) that selects the entry of maximum
absolute value across the entire remaining (unfactored) submatrix; among equal
magnitudes the first in column-major order wins.

Unlike [`MaximumValue`](@ref), which only searches a single sampled row or column,
full pivoting requires the whole matrix to be available up front. The batched GPU
counterpart in the `ACACUDA` extension selects the same pivots.
"""
struct FullPivoting <: FullPivStrat end

# Selects row and column of each pivot in one search and holds both permutations of the
# fully pivoted ACA; their first `rank` entries are the pivots in selection order.
struct FullPivotingFunctor <: FullPivStratFunctor
    rowpivots::Vector{Int}
    colpivots::Vector{Int}
end

(::FullPivoting)(nrows::Int, ncols::Int) =
    FullPivotingFunctor(collect(1:nrows), collect(1:ncols))

function reset!(
    pivstrat::FullPivotingFunctor,
    rowidcs::AbstractVector{<:Integer},
    colidcs::AbstractVector{<:Integer},
)
    _resetpermutation!(pivstrat.rowpivots, length(rowidcs))
    _resetpermutation!(pivstrat.colpivots, length(colidcs))
    return nothing
end

function _resetpermutation!(pivots::Vector{Int}, n::Int)
    length(pivots) < n && resize!(pivots, n)
    for i in 1:n
        pivots[i] = i
    end
    return nothing
end

# Pivot of step k: the largest entry of the remaining block A[k:m, k:n] (first in
# column-major order); records the swaps with row and column k.
function (pivstrat::FullPivotingFunctor)(A::AbstractMatrix, k::Int)
    m, n = size(A)
    pivotvalue² = zero(real(eltype(A)))
    pivotrow = k
    pivotcol = k
    @inbounds for j in k:n, i in k:m
        value² = abs2(A[i, j])
        if value² > pivotvalue²
            pivotvalue² = value²
            pivotrow = i
            pivotcol = j
        end
    end
    rowpivots = pivstrat.rowpivots
    colpivots = pivstrat.colpivots
    @inbounds rowpivots[k], rowpivots[pivotrow] = rowpivots[pivotrow], rowpivots[k]
    @inbounds colpivots[k], colpivots[pivotcol] = colpivots[pivotcol], colpivots[k]
    return pivotrow, pivotcol
end
