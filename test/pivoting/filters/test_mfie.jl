using AdaptiveCrossApproximation
using StaticArrays
using Test

@testset "mfie.jl" begin
    struct MFIEFilterTree
        centers::Vector{SVector{3,Float64}}
    end
    AdaptiveCrossApproximation.root(::MFIEFilterTree) = 1
    AdaptiveCrossApproximation.center(tree::MFIEFilterTree, node::Int) = tree.centers[node]
    AdaptiveCrossApproximation.firstchild(::MFIEFilterTree, node::Int) = node == 1 ? 2 : 0
    AdaptiveCrossApproximation.children(::MFIEFilterTree, ::Int) = [2, 3]
    function AdaptiveCrossApproximation.values(::MFIEFilterTree, node::Int)
        node == 1 && error("Internal-node supports must not be scanned.")
        return node == 2 ? [1, 2] : [3, 4, 5, 6]
    end
    references = [SVector(Float64(i), 0.0, 0.0) for i in 1:4]
    positions = [SVector(Float64(i), 1.0, 0.0) for i in 1:6]
    tree = MFIEFilterTree([
        SVector(3.5, 1.0, 0.0), SVector(1.5, 1.0, 0.0), SVector(4.5, 1.0, 0.0)
    ])
    edges = EdgeWeightFilter(ones(Int, 6), [4, 4, 1, 2, 3, 3])
    filter = MFIEFilter([1, 2, 0, 1], [1, 1, 2, 0, 3, 3], edges)
    strategy = TreeMimicryPivoting(references, positions, tree, filter)
    planar = strategy([1], [1], 6)
    pivots = [planar(n) for n in 1:4]
    @test sort(pivots) == [3, 4, 5, 6]
    @test planar(5) == 0
    @test planar.filterstate.excludedplane == 1
    @test length(unique(edges.normaldirections[pivots[1:3]])) == 3
    @test strategy([1], [2], 6)() == 0
    # Reference supports determine planarity, including a single basis function.
    @test strategy([1, 4], [2], 6)() == 0
    plain = TreeMimicryPivoting(references, positions, tree, edges)([1, 2], [1], 6)
    nonplanar = strategy([1, 2], [1], 6)
    @test nonplanar.filterstate.excludedplane == 0
    @test [nonplanar(n) for n in 1:6] == [plain(n) for n in 1:6]
    @test strategy([3], [1], 6)() != 0
    AdaptiveCrossApproximation.reset!(planar, [2], [1])
    shifted = [planar(n) for n in 1:5]
    @test sort(shifted) == [1, 2, 4, 5, 6]
    @test planar(6) == 0
    AdaptiveCrossApproximation.reset!(planar, [1], [2])
    @test planar() == 0
    @test_throws DimensionMismatch MFIEFilter([1], [1], edges)
    @test_throws ArgumentError MFIEFilter([1], [-1, 1, 1, 1, 1, 1], edges)

    @testset "edge weight without orientation forcing" begin
        # A repeated nearby edge may win over a distant unused edge. Plane
        # rejection remains active independently of orientation weighting.
        edgeids = [1, 1, 1, 1, 2, 2]
        edgepositions = [SVector(x, 0.0, 0.0) for x in
            [1.5, 1.75, 2.0, 3.0, 1e6+1, 2e6+1]]
        edgefilter = MFIEFilter(
            [1, 2, 0, 1], [1, 1, 2, 0, 3, 3],
            EdgeWeightFilter(edgeids; maxnormalgroups=0, maxedgegroups=0),
        )
        edgefunctor = TreeMimicryPivoting(references, edgepositions, tree, edgefilter)(
            [1], [1], 6
        )
        @test isempty(edgefunctor.filterstate.orientations.normaldirections)
        @test !edgefunctor.filterstate.orientations.normalpriority
        @test [edgefunctor(n) for n in 1:2] == [3, 4]
        @test sort([edgefunctor(n) for n in 3:4]) == [5, 6]
        @test edgefunctor(5) == 0
    end
end
