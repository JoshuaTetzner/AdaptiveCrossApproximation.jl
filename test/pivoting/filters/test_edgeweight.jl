using AdaptiveCrossApproximation
using LinearAlgebra
using StaticArrays
using Test

@testset "edgeweight.jl" begin
    struct EdgeWeightTree
        center::SVector{3,Float64}
        indices::Vector{Int}
    end

    AdaptiveCrossApproximation.center(tree::EdgeWeightTree, ::Int) = tree.center
    AdaptiveCrossApproximation.values(tree::EdgeWeightTree, ::Int) = tree.indices
    AdaptiveCrossApproximation.firstchild(::EdgeWeightTree, ::Int) = 0
    AdaptiveCrossApproximation.root(::EdgeWeightTree) = 1

    refpos = [SVector(0.0, 0.0, 0.0)]
    pos = [
        SVector(1.0, 0.0, 0.0),
        SVector(2.0, 0.0, 0.0),
        SVector(20.0, 0.0, 0.0),
        SVector(0.0, 30.0, 0.0),
        SVector(0.0, 0.0, 40.0),
        SVector(3.0, 0.0, 0.0),
    ]
    tree = EdgeWeightTree(sum(pos) / length(pos), collect(eachindex(pos)))
    edgeids = [1, 1, 2, 3, 4, 1]
    filter = EdgeWeightFilter(edgeids; maxedgegroups=4)
    pivoting = TreeMimicryPivoting(refpos, pos, tree, filter)
    functor = pivoting([1], [1], 6)
    pivots = [functor(n) for n in 1:6]

    # Even the distant edge groups are selected before another member of group 1.
    @test length(unique(edgeids[pivots[1:4]])) == 4
    @test sort(pivots) == collect(1:6)
    @test_throws ArgumentError functor(7)

    plain = TreeMimicryPivoting(refpos, pos, tree)([1], [1], 6)
    @test edgeids[plain()] == edgeids[plain(2)] == 1

    # Match the original EFIE edge logic with normal phasing disabled.
    efie = EFIEDirectionalFilter(Int32.(edgeids), zeros(Int32, 6), [Int32[]])
    efiepivoting = TreeMimicryPivoting(refpos, pos, tree, efie)
    efiefunctor = efiepivoting(PhaseExtrapolator(1e-3)(6), [1], [1], 6)
    @test [efiefunctor(n) for n in 1:6] == pivots

    AdaptiveCrossApproximation.reset!(functor, [1], [1])
    @test [functor(n) for n in 1:6] == pivots
    independent = pivoting([1], [1], 6)
    @test independent() == first(pivots)

    # With one edge group, the weight is common and leaves geometric ordering intact.
    onegroup = TreeMimicryPivoting(refpos, pos, tree, EdgeWeightFilter(ones(Int, 6)))
    onefunctor = onegroup([1], [1], 6)
    plain = TreeMimicryPivoting(refpos, pos, tree)([1], [1], 6)
    @test [onefunctor(n) for n in 1:6] == [plain(n) for n in 1:6]

    # Ordinary IACA criteria need no phase-aware dispatch or convergence feedback.
    iaca = IACA(MaximumValue(), pivoting, FNormExtrapolator(1e-3))([1], [1], 6)
    @test [iaca.columnpivoting(n) for n in 1:6] == pivots
    rowiaca = IACA(pivoting, MaximumValue(), FNormExtrapolator(1e-3))([1], [1], 6)
    @test [rowiaca.rowpivoting(n) for n in 1:6] == pivots

    @testset "joint edge/normal weighting" begin
        # A distant RWG with the same edge but a different normal must count
        # as a new orientation. Unknown normals remain eligible, too.
        normals = [1, 1, 2, 0, 2, 1]
        joint = EdgeWeightFilter(ones(Int, 6), normals)
        jointpivoting = TreeMimicryPivoting(refpos, pos, tree, joint)
        jointfunctor = jointpivoting([1], [1], 6)
        jointpivots = [jointfunctor(n) for n in 1:6]
        @test length(unique(normals[jointpivots[1:3]])) == 3
        @test sort(jointpivots) == collect(1:6)
        AdaptiveCrossApproximation.reset!(jointfunctor, [1], [1])
        @test [jointfunctor(n) for n in 1:6] == jointpivots

        # For one normal plane this is exactly the original edge weighting.
        planar = TreeMimicryPivoting(
            refpos, pos, tree, EdgeWeightFilter(edgeids, ones(Int, 6); maxedgegroups=4)
        )
        planarfunctor = planar([1], [1], 6)
        @test [planarfunctor(n) for n in 1:6] == pivots
        pairs = EdgeWeightFilter([1, 1, 2, 2, 1], [1, 2, 1, 2, 1])
        @test pairs.orientationgroups == [1, 2, 3, 4, 1]
        @test_throws DimensionMismatch EdgeWeightFilter(edgeids, [1])
        jointiaca = IACA(MaximumValue(), jointpivoting, FNormExtrapolator(1e-3))(
            [1], [1], 6
        )
        @test [jointiaca.columnpivoting(n) for n in 1:6] == jointpivots
    end

    @testset "normal weighting during descent" begin
        struct NormalWeightTree
            centers::Vector{SVector{3,Float64}}
            leafindices::Vector{Vector{Int}}
        end
        AdaptiveCrossApproximation.root(::NormalWeightTree) = 1
        AdaptiveCrossApproximation.center(tree::NormalWeightTree, node::Int) =
            tree.centers[node]
        AdaptiveCrossApproximation.firstchild(::NormalWeightTree, node::Int) =
            node == 1 ? 2 : 0
        AdaptiveCrossApproximation.children(::NormalWeightTree, ::Int) = [2, 3]
        function AdaptiveCrossApproximation.values(tree::NormalWeightTree, node::Int)
            node == 1 && error("Internal-node values must not be materialized.")
            return tree.leafindices[node]
        end

        positions = [SVector(x, 0.0, 0.0) for x in [1.0, 3.0, 13.0, 15.0, 17.0]]
        normaltree = NormalWeightTree(
            [SVector(9.8, 0.0, 0.0), SVector(2.0, 0.0, 0.0), SVector(15.0, 0.0, 0.0)],
            [Int[], [1, 2], [3, 4, 5]],
        )
        normals = [1, 1, 2, 2, 2]
        descriptor = EdgeWeightFilter(ones(Int, 5), normals)
        strategy = TreeMimicryPivoting(refpos, positions, normaltree, descriptor)
        weighted = strategy([1], [1], 5)
        edgeonly = TreeMimicryPivoting(
            refpos, positions, normaltree, EdgeWeightFilter(ones(Int, 5))
        )(
            [1], [1], 5
        )
        @test weighted() == edgeonly() == 1
        @test edgeonly(2) == 2
        @test normals[weighted(2)] == 2
        @test isempty(descriptor.nodenormalfractions)
        fractions = strategy.filter.nodenormalfractions
        @test fractions[1] == Dict(Int32(1) => 2/5, Int32(2) => 3/5)
        @test fractions[2] == Dict(Int32(1) => 1.0)
        @test fractions[3] == Dict(Int32(2) => 1.0)
        @test AdaptiveCrossApproximation._node_weight(
            weighted.filterstate, weighted, 2, 1
        ) == 0.5
        @test AdaptiveCrossApproximation._node_weight(
            weighted.filterstate, weighted, 3, 1
        ) == 1.0
        @test AdaptiveCrossApproximation._node_weight(
            weighted.filterstate, weighted, 1, 1
        ) ≈ 5/7
        @test weighted.filterstate.nodenormalfractions === fractions
        remaining = [weighted(n) for n in 3:5]
        @test length(unique(vcat(weighted.usedidcs[1:2], remaining))) == 5
        AdaptiveCrossApproximation.reset!(weighted, [1], [2, 3])
        @test weighted() == 1
        @test normals[weighted(2)] == 2
        independent = strategy([1], [1], 5)
        @test independent() == 1
        @test weighted.usedidcs !== independent.usedidcs

        # A common normal gives every competing node the same multiplier.
        planar = TreeMimicryPivoting(
            refpos, positions, normaltree, EdgeWeightFilter(ones(Int, 5), ones(Int, 5))
        )(
            [1], [1], 5
        )
        plain = TreeMimicryPivoting(refpos, positions, normaltree)([1], [1], 5)
        @test [planar(n) for n in 1:5] == [plain(n) for n in 1:5]
    end

    @testset "unused normal priority across the far field" begin
        # A soft score cannot reach the distant leaf before repeating normal 1.
        # That leaf also mixes used and unused normals, so node and index
        # acceptance must both enforce the global priority.
        positions = [SVector(x, 0.0, 0.0) for x in [1.0, 3.0, 1e6, 1e6+1, 1e6+2]]
        normaltree = NormalWeightTree(
            [SVector(6e5, 0.0, 0.0), SVector(2.0, 0.0, 0.0), SVector(1e6+1, 0.0, 0.0)],
            [Int[], [1, 2], [3, 4, 5]],
        )
        normals = [1, 1, 1, 2, 0]
        strategy = TreeMimicryPivoting(
            refpos, positions, normaltree, EdgeWeightFilter(ones(Int, 5), normals)
        )
        functor = strategy([1], [1], 5)
        pivots = [functor(n) for n in 1:5]
        @test first(pivots) == 1
        @test Set(normals[pivots[1:3]]) == Set([0, 1, 2])
        @test sort(pivots) == collect(1:5)
        @test functor.filterstate.allnormalscovered

        AdaptiveCrossApproximation.reset!(functor, [1], [2, 3])
        @test !functor.filterstate.allnormalscovered
        @test [functor(n) for n in 1:5] == pivots
        independent = strategy([1], [1], 5)
        @test independent.filterstate !== functor.filterstate
        @test !independent.filterstate.allnormalscovered
        @test independent() == 1

        # Normals outside the active frontier never consume sample slots.
        restricted = strategy([1], [2], 2)
        @test [restricted(n) for n in 1:2] == [1, 2]
        @test_throws ArgumentError restricted(3)
        # A budget smaller than the number of normals is still respected.
        short = strategy([1], [1], 2)
        shortpivots = [short(n) for n in 1:2]
        @test length(unique(normals[shortpivots])) == 2
        @test length(short.usedidcs) == 2
    end

    @testset "soft normal exponent" begin
        positions = [SVector(x, 0.0, 0.0) for x in [1.0, 3.0, 28.0, 30.0, 32.0]]
        normaltree = NormalWeightTree(
            [SVector(18.8, 0.0, 0.0), SVector(2.0, 0.0, 0.0), SVector(30.0, 0.0, 0.0)],
            [Int[], [1, 2], [3, 4, 5]],
        )
        normals = [1, 1, 2, 2, 2]
        strategy(p) = TreeMimicryPivoting(
            refpos,
            positions,
            normaltree,
            EdgeWeightFilter(
                ones(Int, 5),
                normals;
                normalexponent=p,
                maxnormalgroups=0,
                maxedgegroups=0,
            ),
        )
        weak, strong, disabled = (strategy(p)([1], [1], 5) for p in (1, 2, 0))
        @test weak() == strong() == disabled() == 1
        @test !strong.filterstate.normalpriority
        @test normals[weak(2)] == 1
        @test normals[strong(2)] == 2
        @test AdaptiveCrossApproximation._node_weight(strong.filterstate, strong, 2, 1) ==
            0.25
        @test AdaptiveCrossApproximation._node_weight(strong.filterstate, strong, 1, 1) ≈
            (5/7)^2
        @test AdaptiveCrossApproximation._node_weight(
            disabled.filterstate, disabled, 2, 1
        ) == 1.0
        @test strong.pivoting.filter.normalexponent ==
            strong.filterstate.normalexponent ==
            2
        # The exponent changes scores, not eligibility or the fixed sample budget.
        @test sort(vcat(strong.usedidcs[1:2], [strong(n) for n in 3:5])) == collect(1:5)
        @test_throws ArgumentError EdgeWeightFilter([1]; normalexponent=-1)
        @test_throws ArgumentError EdgeWeightFilter([1]; normalexponent=Inf)
        @test_throws ArgumentError EdgeWeightFilter([1]; normalexponent=NaN)
    end

    @testset "soft edge exponent" begin
        positions = [SVector(x, 0.0, 0.0) for x in (1.0, 2.0, 30.0)]
        edgetree = EdgeWeightTree(sum(positions)/3, [1, 2, 3])
        strategy(p) = TreeMimicryPivoting(
            refpos, positions, edgetree,
            EdgeWeightFilter([1, 1, 2], ones(Int, 3);
                normalexponent=2, edgeexponent=p, maxnormalgroups=0, maxedgegroups=0),
        )([1], [1], 3)
        weak, strong, disabled = (strategy(p) for p in (1, 2, 0))
        @test weak() == strong() == disabled() == 1
        @test weak(2) == disabled(2) == 2
        @test strong(2) == 3
        @test !strong.filterstate.normalpriority
        @test strong.pivoting.filter.edgeexponent == strong.filterstate.edgeexponent == 2
        @test AdaptiveCrossApproximation._edge_weight(strong.filterstate, 1.0) == 0.25
        @test sort(vcat(strong.usedidcs[1:2], strong(3))) == [1, 2, 3]
        @test_throws ArgumentError EdgeWeightFilter([1]; edgeexponent=-1)
        @test_throws ArgumentError EdgeWeightFilter([1]; edgeexponent=Inf)
        @test_throws ArgumentError EdgeWeightFilter([1]; edgeexponent=NaN)
    end

    @testset "6/3 priority thresholds retain soft weights" begin
        limited = TreeMimicryPivoting(refpos, pos, tree, EdgeWeightFilter(edgeids))(
            [1], [1], 6
        )
        firstpivot, secondpivot = limited(), limited(2)
        @test edgeids[firstpivot] == edgeids[secondpivot] == 1
        @test isempty(limited.filterstate.edgepriorities[1])
        @test AdaptiveCrossApproximation._edge_count(
            limited.filterstate, limited, secondpivot, 1
        ) == 1

        threeedges = [1, 1, 2, 3, 3, 1]
        enabled = TreeMimicryPivoting(refpos, pos, tree, EdgeWeightFilter(threeedges))(
            [1], [1], 6
        )
        @test length(unique(threeedges[[enabled(n) for n in 1:3]])) == 3

        positions = [
            SVector(x, 0.0, 0.0) for x in [1.0, 3.0, 1e4, 1e4+1, 1e4+2, 1e4+3, 1e4+4, 1e4+5]
        ]
        normaltree = EdgeWeightTree(sum(positions)/length(positions), collect(1:8))
        normals = [1, 1, 2, 3, 4, 5, 6, 7]
        disabled = TreeMimicryPivoting(
            refpos, positions, normaltree, EdgeWeightFilter(ones(Int, 8), normals)
        )(
            [1], [1], 8
        )
        @test !disabled.filterstate.normalpriority
        @test normals[disabled()] == normals[disabled(2)] == 1
        @test AdaptiveCrossApproximation._node_weight(
            disabled.filterstate, disabled, 1, 1
        ) < 1
        normals[end] = 6
        enabled = TreeMimicryPivoting(
            refpos, positions, normaltree, EdgeWeightFilter(ones(Int, 8), normals)
        )(
            [1], [1], 8
        )
        @test enabled.filterstate.normalpriority
        @test length(unique(normals[[enabled(n) for n in 1:6]])) == 6
        @test_throws ArgumentError EdgeWeightFilter([1]; maxnormalgroups=-1)
        @test_throws ArgumentError EdgeWeightFilter([1]; maxedgegroups=-1)
    end
end
