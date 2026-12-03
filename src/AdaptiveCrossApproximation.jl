"""
    AdaptiveCrossApproximation

Adaptive Cross Approximation (ACA) algorithms for hierarchical low-rank matrix compression.

Provides standard and incomplete adaptive cross approximation algorithms optimized for
boundary integral operators and other kernel-based matrices. Key features:

  - **ACA**: Standard adaptive cross approximation selecting pivots by alternating rows/columns
  - **IACA**: Incomplete variant for geometric pivoting in hierarchical matrix construction
  - **FullPivotingACA**: Fully pivoted variant for complete dense blocks
  - **HMatrix**: Hierarchical matrix representation combining dense near-field and low-rank far-field blocks
  - **Pivoting strategies**: Maximum value, geometric (Leja, Fill Distance, Mimicry), random sampling
  - **Convergence criteria**: Frobenius norm estimation, random sampling, extrapolation, combined criteria
  - **Kernel matrices**: Support for BEAST boundary integral operators and point-based kernels

# Main API

**Compressors:**

  - [`ACA`](@ref): Standard row-first variant
  - [`ACAᵀ`](@ref): Column-first variant (dual of `ACA`)
  - [`IACA`](@ref): Incomplete variant for geometric pivoting and hierarchical matrices
  - [`FullPivotingACA`](@ref): Fully pivoted variant for complete dense blocks
  - [`aca`](@ref): Convenience function for matrix compression

**Hierarchical matrices:**

  - [`HMatrix`](@ref): Hierarchical matrix type
  - [`AdaptiveCrossApproximation.assemble`](@ref): Automatic assembly with tree-based blocking
  - [`nearmatrix`](@ref), [`farmatrix`](@ref): Extract system components

**Pivoting strategies:**

  - [`MaximumValue`](@ref): Partial pivoting (largest absolute value)
  - [`Leja2`](@ref): Modified Leja point selection
  - [`FillDistance`](@ref): Geometric fill distance minimization
  - [`MimicryPivoting`](@ref): Distributional mimicry without full matrix access
  - [`TreeMimicryPivoting`](@ref): Tree-aware variant for H²-matrices

**Convergence criteria:**

  - [`FNormEstimator`](@ref): Frobenius norm-based stopping (ACA and IACA paths)
  - [`WeightedFNormEstimator`](@ref): Column-weighted reference norm and leave-one-out
    estimate, e.g. with the stratified weights of [`stratifiedweights`](@ref) (fully
    pivoted ACA)
  - [`FNormExtrapolator`](@ref): Extrapolation-enhanced convergence detection
  - [`PhaseExtrapolator`](@ref): Multi-phase extrapolation for geometric pivoting
  - [`RandomSampling`](@ref): Random sampling-based convergence
  - [`LeaveOneOutEstimator`](@ref): Leave-one-out check on top of an estimator (fully
    pivoted ACA)

**Kernel matrices:**

  - [`AbstractKernelMatrix`](@ref): Interface for lazy matrix entry evaluation
  - [`PointMatrix`](@ref): Point cloud kernel matrices
  - [`BEASTKernelMatrix`](@ref): BEAST boundary integral operator matrices

# Example

```julia
using AdaptiveCrossApproximation

# Compress a matrix with default settings
U, V = aca(M; tol=1e-4, maxrank=50)
approx = U * V

# Or build an HMatrix with automatic tree-based blocking
hmat = AdaptiveCrossApproximation.assemble(operator, testspace, trialspace)
y = hmat * x  # Matrix-vector product
```

# See also

  - BEAST.jl for boundary integral operators
  - H2Trees.jl for hierarchical clustering
  - H2Trees.jl for hierarchical block partitioning
"""
module AdaptiveCrossApproximation

using LinearAlgebra
using Polynomials
using Random: Random
using ProgressMeter
using StaticArrays

include("utils.jl")

include("hmatrix/kernelmatrix/abstractkernelmatrix.jl")
include("hmatrix/kernelmatrix/beastkernelmatrix.jl")
include("hmatrix/kernelmatrix/gpubeastkernelmatrix.jl")
include("hmatrix/kernelmatrix/pointmatrix.jl")

include("pivoting/abstractpivoting.jl")
include("convergence/abstractconvergence.jl")

include("pivoting/maxvalue.jl")
include("pivoting/fullpivoting.jl")
include("pivoting/lejapoints.jl")
include("pivoting/filldistance.jl")
include("pivoting/mimicrypivoting.jl")
include("pivoting/filters/abstractfilter.jl")
include("pivoting/treemimicrypivoting.jl")
include("pivoting/filters/orientations.jl")

include("convergence/estimation.jl")
include("convergence/weightedestimation.jl")
include("convergence/extrapolation.jl")
include("convergence/phaseextrapolation.jl")
include("convergence/randomsampling.jl")
include("convergence/combinedconvcrit.jl")
include("convergence/leaveoneout.jl")

include("pivoting/filters/efiedirectional.jl")
include("pivoting/filters/groupfilter.jl")

include("pivoting/combinedpivstrat.jl")
include("pivoting/randomsampling.jl")

"""
    nextrc!(buf, A, i, j)

Fill `buf` in place with the entries `A[i, j]` (a sampled row/column block).

Either index may be an integer for a single row or column, or an index collection
for a larger block. `buf` must retain the corresponding two-dimensional shape; for
example, a single row is written into a `1 × length(j)` buffer.

Interface method used by [`ACA`](@ref), [`ACAᵀ`](@ref) and [`IACA`](@ref) to pull the
row/column samples they pivot on, so `A` need not materialize as a dense matrix.
The fallback here covers any `AbstractArray`; kernel-matrix backends
([`AbstractKernelMatrix`](@ref) subtypes such as `BEASTKernelMatrix` or
[`PointMatrix`](@ref)) provide their own methods that evaluate entries on demand.
"""
nextrc!(buf, A::AbstractArray, i, j) = (buf .= view(A, i, j))
nextrc!(buf, A::AbstractArray, i::Integer, j) = (buf .= view(A, i:i, j))
nextrc!(buf, A::AbstractArray, i, j::Integer) = (buf .= view(A, i, j:j))
nextrc!(buf, A::AbstractArray, i::Integer, j::Integer) = (buf .= view(A, i:i, j:j))

include("aca.jl")
include("fullpivotingaca.jl")
include("acaT.jl")
include("iaca.jl")

if !isdefined(Base, :get_extension) # for julia version < 1.9
    include("../ext/ACAH2Trees/ACAH2Trees.jl")
end

include("hmatrix/abstracthmatrix.jl")

"""
    assemble(op, testspace, trialspace; tree=..., quadstrat=..., kwargs...)

Assemble a hierarchical matrix with automatic tree-based blocking.

High-level convenience function that automatically constructs a hierarchical
clustering tree and assembles the complete HMatrix with near and far-field blocks.
This is the recommended entry point for most applications.

# Arguments

  - `op`: Operator/kernel for matrix entry evaluation

  - `testspace`: Test space (row basis/points)

  - `trialspace`: Trial space (column basis/points)

  - `tree`: Hierarchical tree structure. Auto-generated from
    `AdaptiveCrossApproximation.defaulttreebackend()` if not provided: a
    `H2Trees.TwoNTree` when only H2Trees.jl is loaded, or a k-means clustered
    tree when ParallelKMeans.jl is loaded alongside it.

  - `treekwargs`: Keyword arguments forwarded to the automatic tree construction
    (e.g. `minvalues`, `numberofclusters` for the k-means backend); ignored if
    `tree` is given explicitly.

  - `quadstrat`: Quadrature strategy, matching `BEAST.assemble`'s keyword of the
    same name. Defaults like `BEAST.defaultquadstrat(op, testspace, trialspace)`
    for BEAST operators (via the `ACABEAST` extension).

  - `nearquadstrat`: Quadrature strategy for near-field (dense) blocks. Defaults
    to `quadstrat`.

  - `farquadstrat`: Quadrature strategy for far-field (compressed, admissible)
    blocks. Defaults to `tofarquadstrat(quadstrat)`, which strips singular-quadrature
    handling since far blocks are always well-separated.

  - `kwargs...`: Additional parameters passed to [`HMatrix`](@ref):

      + `tol`: Convergence tolerance (default `1e-4`); also governs every later
        recompression of the hierarchical arithmetic
      + `maxrank`: Maximum rank for compression (default `40`)
      + `compressor`: ACA-style compressor. The default is selected by
        `defaultcompressor(op, testspace, trialspace; tol)` and is usually `ACA`.
      + `isnear`: Admissibility predicate (default `isnear()`)
      + `spaceordering`: Space ordering strategy (default `PreserveSpaceOrder()`)
      + `ntasks`: Number of parallel assembly tasks (default `Threads.nthreads()`)
      + `verbose`: Enable progress output (default `true`)

# Returns

  - `HMatrix`: Assembled hierarchical matrix

# Notes

Requires H2Trees.jl to be loaded for automatic tree generation. If providing
a custom tree, ensure it implements the tree interface expected by HMatrix assembly.
The two-space call uses general assembly even when `testspace === trialspace`.
For a transpose-symmetric operator, use `assemble(op, space; kwargs...)` to select
symmetric assembly explicitly.
For operators whose matrix is cheap to build directly and never benefits from
low-rank compression (e.g. BEAST's local operators `Identity`/`NCross`), the
`ACABEAST` extension adds a more specific `assemble` method that bypasses tree
construction and ACA entirely, calling `BEAST.assemble` directly.

# Examples

```julia
# With BEAST boundary integral operators
hmat = AdaptiveCrossApproximation.assemble(op, testspace, trialspace; tol=1e-5, maxrank=100)
y = hmat * x  # Efficient matrix-vector product
```

# See also

[`HMatrix`](@ref)
"""
function assemble(
    op,
    testspace,
    trialspace;
    treekwargs=(;),
    tree=buildtree(
        defaulttreebackend(testspace, trialspace), testspace, trialspace; treekwargs...
    ),
    quadstrat=defaultmatrixdata(op, testspace, trialspace),
    nearquadstrat=quadstrat,
    farquadstrat=tofarquadstrat(quadstrat),
    tol=1e-4,
    compressor=defaultcompressor(op, testspace, trialspace; tol=tol),
    kwargs...,
)
    return HMatrix(
        op,
        testspace,
        trialspace,
        tree;
        tol=tol,
        compressor=compressor,
        nearmatrixdata=nearquadstrat,
        farmatrixdata=farquadstrat,
        kwargs...,
    )
end

"""
    assemble(op, space; tree=..., quadstrat=..., kwargs...)

Assemble a transpose-symmetric H-matrix on one space. Automatic tree construction
builds one shared cluster tree. With an explicit `tree`, only its test cluster tree
is used for both axes.

The operator and any custom `isnear` predicate must be transpose-symmetric;
this is a caller-supplied assumption and is not checked. Opposite off-diagonal
blocks use a transpose, without complex conjugation. Diagonal near blocks are
assembled in full and symmetrized. Each unordered far-field pair is compressed
once with the configured compressor.

Accepts the tree, quadrature, compression, ordering, and `ntasks` keywords of
the two-space overload. The call `assemble(op, space, space)` uses general
assembly. BEAST local operators such as `Identity` and `NCross` are assembled
directly.

# Examples

```julia
hmat = AdaptiveCrossApproximation.assemble(op, space; tol=1e-5)
hmat = AdaptiveCrossApproximation.assemble(op, space; tree=tree, tol=1e-5)
```

# See also

[`HMatrix`](@ref)
"""
function assemble(
    op,
    space;
    treekwargs=(;),
    tree=buildtree(defaulttreebackend(space, space), space; treekwargs...),
    quadstrat=defaultmatrixdata(op, space, space),
    nearquadstrat=quadstrat,
    farquadstrat=tofarquadstrat(quadstrat),
    tol=1e-4,
    compressor=defaultcompressor(op, space, space; tol=tol),
    kwargs...,
)
    return HMatrix(
        op,
        space,
        tree;
        tol=tol,
        compressor=compressor,
        nearmatrixdata=nearquadstrat,
        farmatrixdata=farquadstrat,
        kwargs...,
    )
end

export HMatrix, HMatrixCore
export recompress!
export HMatrixLU, LeafLUFailure
export ACA
export aca
export ACAᵀ
export IACA
export FullPivotingACA
export FNormEstimator, WeightedFNormEstimator
export FNormExtrapolator, PhaseExtrapolator, LeaveOneOutEstimator
export MaximumValue, FullPivoting, Leja2, FillDistance
export MimicryPivoting, TreeMimicryPivoting, stratifiedweights
export PivotingFilter, NoFilter, AdaptiveEFIEFilter, EFIEFilter, MFIEFilter
Base.@deprecate_binding EFIEDirectionalFilter AdaptiveEFIEFilter
export reset!
export AbstractKernelMatrix
export assemble_blocks
end
