using AdaptiveCrossApproximation
using BEAST
using CompScienceMeshes
using H2Trees
using Test

@testset "rwgorientations.jl" begin
    mesh = meshcuboid(1.0, 1.0, 1.0, 0.5; generator=:compsciencemeshes)
    space = raviartthomas(mesh)
    tree = TwoNTree(space.pos; builder=TwoNTreeBuilder(; minvalues=10))
    filter = EdgeWeightFilter(space)
    efie = EFIEDirectionalFilter(space, tree)
    @test filter.edgedirections == efie.edgedirections
    edges, normals = AdaptiveCrossApproximation.rwgorientations(space)
    edgeids, normalids, _, _ = AdaptiveCrossApproximation.basisfunction_orientation_ids(
        edges, normals
    )
    @test filter.orientationgroups == EdgeWeightFilter(edgeids, normalids).orientationgroups
    @test EdgeWeightFilter(space; use_normals=false).orientationgroups == edgeids
    @test EdgeWeightFilter(space; normalexponent=2.5).normalexponent == 2.5
    @test EdgeWeightFilter(space; edgeexponent=2).edgeexponent == 2
    @test length(unique(filter.orientationgroups)) > length(unique(edgeids))

    pivoting = TreeMimicryPivoting(space.pos, space.pos, tree, filter)
    fractions = pivoting.filter.nodenormalfractions
    @test length(fractions) == H2Trees.numberofnodes(tree)
    @test all(p -> sum(values(p)) ≈ 1.0, values(fractions))
    functor = pivoting([1], [H2Trees.root(tree)], 10)
    pivots = [functor(n) for n in 1:10]
    @test length(unique(pivots)) == 10
    @test all(in(eachindex(space.pos)), pivots)
    ngroups = length(unique(normalids))
    @test Set(normalids[pivots[1:ngroups]]) == Set(normalids)

    # BC uses RTBasis too, but its support cannot be reduced to two triangles.
    bc = buffachristiansen(mesh)
    @test_throws ArgumentError AdaptiveCrossApproximation.rwgorientations(bc)
end
