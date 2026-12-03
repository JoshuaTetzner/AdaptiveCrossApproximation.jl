"""
    FullPivotingACA{PivType,ConvCritType}

Fully pivoted adaptive cross approximation of a complete dense block.

Unlike [`ACA`](@ref), which samples single rows and columns, `FullPivotingACA` works on
the whole block in place: at each step its pivoting selects the row and the column of
the next pivot together from the remaining residual, the pivot is swapped onto the
diagonal and eliminated with a rank-1 Schur update. Used wherever the whole block is
available up front, e.g. as the CPU reference for the batched GPU kernel in the
`ACACUDA` extension.

# Fields

  - `pivoting::PivType`: strategy selecting row and column of each pivot, a
    [`FullPivStrat`](@ref) such as [`FullPivoting`](@ref)
  - `convergence::ConvCritType`: convergence criterion, e.g. [`FNormEstimator`](@ref)
    or [`LeaveOneOutEstimator`](@ref)
"""
struct FullPivotingACA{PivType,ConvCritType}
    pivoting::PivType
    convergence::ConvCritType
end

"""
    FullPivotingACA(; tol=1e-4, pivoting=FullPivoting(), convergence=FNormEstimator(tol))

Build a [`FullPivotingACA`](@ref) compressor from keyword arguments.

# Keyword Arguments

  - `tol::Real = 1e-4`: Tolerance used to build the default `convergence` criterion.
    Ignored if `convergence` is passed explicitly.
  - `pivoting = FullPivoting()`: Pivot selection strategy.
  - `convergence = FNormEstimator(tol)`: Convergence criterion to stop iterations.
"""
function FullPivotingACA(;
    tol=1e-4, pivoting=FullPivoting(), convergence=FNormEstimator(tol)
)
    return FullPivotingACA(pivoting, convergence)
end

function (aca::FullPivotingACA{P,C})(
    A, nrowidcs::Int, ncolidcs::Int, maxrank::Int
) where {P<:FullPivStrat,C<:ConvCrit}
    convcrit = _buildconvcrit(aca.convergence, A, nrowidcs, ncolidcs, maxrank)
    pivoting = aca.pivoting(nrowidcs, ncolidcs)
    return FullPivotingACA(pivoting, convcrit)
end

function reset!(
    aca::FullPivotingACA{P,C}, rowidcs::AbstractArray{Int}, colidcs::AbstractArray{Int}
) where {P<:FullPivStratFunctor,C<:ConvCritFunctor}
    reset!(aca.pivoting, rowidcs, colidcs)
    reset!(aca.convergence, rowidcs, colidcs)
    return nothing
end

"""
    (aca::FullPivotingACA)(A, maxrank=min(size(A)...); sampled=false, rowidcs, colidcs,
        colweights=nothing)

Compute a fully pivoted ACA of the dense matrix `A`, in place.

With [`FNormEstimator`](@ref) and `sampled=true`, stops when
`norm(residual)/norm(original) * sqrt(s/(s-rank)) <= tol`, where `s` is the
sampled column count. This estimates the full block's relative Frobenius error
assuming representative remaining residual entries and a far field much larger
than the sample. Pivot rows cancel because all rows are sampled.
The default `sampled=false` uses the ordinary relative Frobenius criterion.
With [`WeightedFNormEstimator`](@ref), `norm(original)` is replaced by its
column-weighted reference norm with the weights `colweights`.
With [`LeaveOneOutEstimator`](@ref), the rank accepted by its inner estimator is only a
first candidate, checked and extended by the leave-one-out estimate.

# Arguments

  - `A::AbstractMatrix{T}`: matrix to factor; overwritten in place with the working
    Schur-complement state.
  - `maxrank::Int`: hard cap on the number of pivots.
  - `sampled::Bool`: rescale the residual of representative column samples.
  - `rowidcs`, `colidcs`: indices of the rows and columns of `A`, passed to the
    convergence criterion (default `1:size(A, 1)`, `1:size(A, 2)`); the criteria
    defined here ignore them.
  - `colweights`: number of columns of the full block each column of `A` stands for,
    used by [`WeightedFNormEstimator`](@ref) and ignored by the other criteria
    (default `nothing`: equal weights).

# Returns

  - `rank::Int`: number of pivots selected (`≤ maxrank`).
  - `rowpivots::Vector{Int}`, `colpivots::Vector{Int}`: selected row/column indices,
    in selection order.

For many blocks, build the compressor once with `aca(A, maxrows, maxcols, maxrank)`,
which allocates the pivot and criterion buffers for blocks up to that size, and call
the result per block with the same arguments. It returns views of its pivot buffers,
valid until the next call.
"""
function (aca::FullPivotingACA{P,C})(
    A::AbstractMatrix,
    maxrank::Int=min(size(A)...);
    sampled::Bool=false,
    rowidcs::AbstractVector{Int}=1:size(A, 1),
    colidcs::AbstractVector{Int}=1:size(A, 2),
    colweights=nothing,
) where {P<:FullPivStrat,C<:ConvCrit}
    compressor = aca(A, size(A, 1), size(A, 2), maxrank)
    rank, rowpivots, colpivots = compressor(
        A, maxrank; sampled, rowidcs, colidcs, colweights
    )
    return rank, collect(rowpivots), collect(colpivots)
end

function (aca::FullPivotingACA{P,C})(
    A::AbstractMatrix{T},
    maxrank::Int=min(size(A)...);
    sampled::Bool=false,
    rowidcs::AbstractVector{Int}=1:size(A, 1),
    colidcs::AbstractVector{Int}=1:size(A, 2),
    colweights=nothing,
) where {T,P<:FullPivStratFunctor,C<:ConvCritFunctor}
    m, n = size(A)
    length(rowidcs) == m && length(colidcs) == n ||
        throw(DimensionMismatch("rowidcs and colidcs must match the size of A"))
    reset!(aca, rowidcs, colidcs)
    isnothing(colweights) || setcolumnweights!(aca.convergence, colweights)
    normF!(aca.convergence, A)

    npivot = 0
    # conv is true until convergence is reached
    conv = true
    while conv && npivot < min(maxrank, m, n)
        npivot += 1
        nextrow, nextcolumn = aca.pivoting(A, npivot)
        @inbounds if nextrow != npivot
            for j in 1:n
                A[npivot, j], A[nextrow, j] = A[nextrow, j], A[npivot, j]
            end
        end
        @inbounds if nextcolumn != npivot
            for i in 1:m
                A[i, npivot], A[i, nextcolumn] = A[i, nextcolumn], A[i, npivot]
            end
        end
        if iszero(abs2(A[npivot, npivot]))  # No residual left.
            npivot -= 1
            break
        end

        pivotinverse = inv(A[npivot, npivot])
        norm² = zero(real(T))
        @inbounds for j in (npivot + 1):n
            scale = A[npivot, j] * pivotinverse
            @simd for i in (npivot + 1):m
                A[i, j] -= A[i, npivot] * scale
                norm² += abs2(A[i, j])
            end
        end

        npivot == min(m, n) && break  # No residual entries remain; avoid 0/0.
        npivot, conv = aca.convergence(A, norm², npivot, nextrow, nextcolumn; sampled)
    end

    pivoting = aca.pivoting
    return npivot, view(pivoting.rowpivots, 1:npivot), view(pivoting.colpivots, 1:npivot)
end
