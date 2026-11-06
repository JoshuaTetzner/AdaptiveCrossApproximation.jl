# Using Incomplete Adaptive Cross Approximation

Incomplete Adaptive Cross Approximation (IACA) selects row and column pivots while
evaluating fewer matrix entries than ACA. It is intended primarily for constructing
nested approximations and returns pivot indices rather than materialized low-rank
factors.

## Basic Usage

The convenience constructor uses maximum-value row pivoting, geometric column
pivoting, and extrapolated convergence:

```@example manual-iaca
using AdaptiveCrossApproximation
using LinearAlgebra
using Random
using StaticArrays

Random.seed!(1)
tpos = [SVector(rand(), rand(), rand()) for _ in 1:36]
spos = [SVector(rand(), rand(), rand()) for _ in 1:40] .+
       Ref(SVector(3.5, 0.0, 0.0))

kwave = 3.0
A = ComplexF64[
    (r = norm(t - s); cis(kwave * r) / r) for t in tpos, s in spos
]

tol = 1e-4
maxrank = 25
compressor = IACA(tpos, spos)
rowidcs = collect(axes(A, 1))
colidcs = collect(axes(A, 2))
built = compressor(rowidcs, colidcs, maxrank)

rowbuffer = zeros(eltype(A), maxrank, size(A, 2))
colbuffer = zeros(eltype(A), size(A, 1), maxrank)
rowpivots = zeros(Int, maxrank)
columnpivots = zeros(Int, maxrank)

rank, rows, columns = built(
    A,
    colbuffer,
    rowbuffer,
    rowpivots,
    columnpivots,
    rowidcs,
    colidcs,
    maxrank,
)
(rank, length(rows), length(columns))
```

The returned `rows` and `columns` are global indices into `A`. The work buffers do
not contain a finished pair of low-rank factors as they do for ACA.

## Geometric Row Pivoting

The convenience constructor selects columns geometrically. Reverse the two
pivoting strategies to select rows geometrically instead:

```@example manual-iaca
rowgeometric = IACA(
    MimicryPivoting(spos, tpos),
    MaximumValue(),
    FNormExtrapolator(tol),
)
nothing #hide
```

The first position collection passed to `MimicryPivoting` describes the reference
side and the second contains the candidate pivots. Consequently, their order also
reverses when changing the geometric direction.

## Configuring Pivoting and Convergence

The convenience constructor is equivalent to:

```@example manual-iaca
compressor = IACA(
    MaximumValue(),
    MimicryPivoting(tpos, spos),
    FNormExtrapolator(1e-4),
)
nothing #hide
```

Exactly one direction must use geometric mimicry pivoting while the other uses
[`MaximumValue`](@ref). The geometric strategy chooses a row or column without
evaluating the complementary residual vector; maximum-value pivoting then selects
the pivot in the evaluated vector.

### Pivoting for Nested Blocks

[`MimicryPivoting`](@ref) operates on a complete, identity-indexed candidate range.
For nested blocks whose candidates are represented by tree nodes, use
[`TreeMimicryPivoting`](@ref):

```@example manual-iaca
using H2Trees

builder = TwoNTreeBuilder(; minhalfsize=0.0, minvalues=8)
tree = TwoNTree(spos; builder=builder)
treepivoting = TreeMimicryPivoting(tpos, spos, tree)
treecompressor = IACA(
    MaximumValue(),
    treepivoting,
    FNormExtrapolator(tol),
)
nothing #hide
```

Tree mimicry resolves the supplied candidate nodes to global indices and is the
appropriate strategy inside nested matrix construction. By scoring clusters and
descending through the tree, it avoids repeatedly searching the complete candidate
set and keeps pivot selection practical for large candidate sets. It can additionally
be combined with a [`PivotingFilter`](@ref), such as
[`EFIEDirectionalFilter`](@ref), when the basis functions require directional
selection.

For geometric sampling without normal-direction phases, use
`TreeMimicryPivoting(tpos, spos, tree, EdgeWeightFilter(candidate_space))` with a
BEAST RWG space. By default it groups the pair `(edge direction, normal direction)`:
the same edge on two differently oriented surfaces is counted separately.
Normal weighting also acts at every level of tree descent. For normal-group
proportions `p_g` in a node and previous sample counts `m_g`, the node's geometric
score is multiplied by `1 / (1 + sum(p_g * m_g))`. The proportions are computed
bottom-up once when the filter is attached to the tree, without materializing
internal-node values. Each weight evaluation visits only the selected pivots.
For a node with one normal this is `1 / (1 + m_g)`; mixed nodes use the expected
normal reuse count. Trees additionally need a `root` method.

Unused normals have strict priority when the active far field contains at most
`maxnormalgroups=6` normal groups: while any
normal group is unused, descent accepts only nodes containing an unused normal,
and leaf selection accepts only candidates with an unused normal. This covers
each available normal before repeating one, provided the sample budget is at
least the number of normal groups. The unknown-normal group `0` is included.
After coverage, all normals become eligible and the weights continue to apply.
With more than six groups, the forcing is disabled and the weights remain active.

Within each normal group of the selected leaf, unused edges have priority only
when there are at most `maxedgegroups=3` edge groups. Edge weights remain active
above this threshold. The geometric score is multiplied by `1 / (1 + m)` for
`m` previous samples in the joint edge/normal group.
The normal-coverage priority applies across the far field; joint edge/normal
coverage remains a preference within the selected leaf.
`EdgeWeightFilter(candidate_space; use_normals=false)` enables an edge-only
comparison. Precomputed labels are accepted as `EdgeWeightFilter(edge_ids)` or
`EdgeWeightFilter(edge_ids, normal_ids)`; joint labels are built once so pivot
selection still compares one integer per used sample. A zero normal is an
unknown-normal group and never excludes a pivot.

The strategy can be called directly to collect a fixed number of geometric
samples, with no phases or convergence feedback. It also works with ordinary
IACA criteria. Both thresholds are configurable, and `0` disables that forcing
while preserving weights. These are activation limits, not direction-merging
caps. BC/RT expansions use full-support normals and an integrated-current edge
orientation proxy. No coplanar elimination is performed by this weighting filter.

For batched Maxwell double-layer sampling use [`MFIEFilter`](@ref):

```julia
filter = MFIEFilter(testspace, trialspace)
pivotselector = TreeMimicryPivoting(testspace.pos, trialspace.pos, trialtree, filter)
```

If the complete reference supports are planar, candidate supports in that same
physical plane are excluded. A single reference RWG or BC can establish the
plane from its support triangles; reference-point centroids are not used for
this test. Shifted parallel planes and supports crossing a crease remain
eligible. Nonplanar references use the same orientation weighting as
`EdgeWeightFilter`, with no plane exclusion. Reverse the two spaces and use the
test tree for trial-side selection.

The BEAST constructor caches shared physical-plane labels from all nonzero
triangle shapes, including BC expansions. Its default geometric tolerance is
`128eps(T) * geometry_diameter`, independent of the ACA tolerance;
`planarity_atol` and `planarity_rtol` can override it. Plane and orientation
histograms are prepared once. Eligible normal counts and weights exclude the
rejected plane, so rejected orientations cannot consume coverage slots.

MFIE sampling returns `0` when exhausted. `BatchedBottomUp` stops there and
returns fewer pivots, including an empty set when all candidates are coplanar.
This exclusion applies to the double-layer integral; the local MFIE identity
or jump contribution is assembled separately.

### Convergence Criteria

The standard IACA criterion extrapolates the decay of the sampled residual-vector
norms:

```@example manual-iaca
extrapolated = FNormExtrapolator(1e-4)
directional = PhaseExtrapolator(1e-4)
nothing #hide
```

`FNormExtrapolator` is the general IACA criterion. `PhaseExtrapolator` additionally
tracks direction-specific histories and is intended for directionally filtered
tree-mimicry pivoting. Both contain the norm estimator needed by the incomplete
algorithm; `FNormEstimator` alone is not a complete IACA convergence criterion.

## Skeleton Approximation

IACA returns indices because nested algorithms reuse them directly. For inspection,
they define a CUR-style skeleton approximation:

```@example manual-iaca
approximation = A[:, columns] * (A[rows, columns] \ A[rows, :])
norm(approximation - A) / norm(A)
```

The linear solve is preferable to explicitly forming `inv(A[rows, columns])`. The
skeleton is primarily a diagnostic here; hierarchical and nested algorithms normally
continue working with the selected indices.

For the incomplete algorithm, geometric pivot selection, and its convergence
estimate, see the [IACA theory](../details/iaca.md).
