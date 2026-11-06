using AdaptiveCrossApproximation
using BEAST
using CompScienceMeshes
using H2Trees
using LinearAlgebra
using StaticArrays
using Test

@testset "BEAST MFIE support planes" begin
    triangles = [
        [SVector(0.0, 0.0, 0.0), SVector(1.0, 0.0, 0.0), SVector(0.0, 1.0, 0.0)],
        [SVector(3.0, 0.0, 0.0), SVector(4.0, 0.0, 0.0), SVector(3.0, 1.0, 0.0)],
        [SVector(3.0, 0.0, 1.0), SVector(4.0, 0.0, 1.0), SVector(3.0, 1.0, 1.0)],
        [SVector(6.0, 0.0, 0.0), SVector(7.0, 0.0, 0.0), SVector(6.0, 0.0, 1.0)],
    ]
    verts = reduce(vcat, triangles)
    mesh = CompScienceMeshes.Mesh(
        verts, [CompScienceMeshes.SimplexGraph{3}(SVector(3i-2, 3i-1, 3i)) for i in 1:4]
    )
    fns = [[BEAST.Shape{Float64}(i, 1, 1.0)] for i in 1:4]
    push!(fns, [BEAST.Shape{Float64}(2, 1, 1.0), BEAST.Shape{Float64}(4, 1, -1.0)])
    positions = [sum(t)/3 for t in triangles]
    push!(positions, SVector(5.0, 0.0, 0.0)) # Point lies in the plane; support does not.
    space = BEAST.RTBasis(mesh, fns, positions)
    filter = MFIEFilter(space)
    @test MFIEFilter(space; normalexponent=2.5).orientations.normalexponent == 2.5
    squared = MFIEFilter(space; normalexponent=2, edgeexponent=2,
        maxnormalgroups=0, maxedgegroups=0)
    @test squared.orientations.normalexponent == squared.orientations.edgeexponent == 2
    labels = filter.candidateplanes
    @test labels[1] == labels[2] != 0
    @test labels[3] != labels[1]
    @test labels[4] != labels[1]
    @test labels[5] == 0
    tree = TwoNTree(space.pos; builder=TwoNTreeBuilder(; minvalues=2))
    strategy = TreeMimicryPivoting(space.pos, space.pos, tree, filter)
    squaredstate = TreeMimicryPivoting(space.pos, space.pos, tree, squared)(
        [1], [H2Trees.root(tree)], 5
    ).filterstate
    @test AdaptiveCrossApproximation._edge_weight(squaredstate, 1.0) == 0.25
    functor = strategy([1], [H2Trees.root(tree)], 5)
    @test sort([functor(n) for n in 1:3]) == [3, 4, 5]
    @test functor(4) == 0
    # Verify the integral being discarded, independently of filter metadata.
    A = BEAST.assemble(
        Maxwell3D.doublelayer(; wavenumber=1.0),
        BEAST.subset(space, [1]),
        BEAST.subset(space, [2, 3, 4]),
    )
    @test norm(A[:, 1]) <= 100eps(Float64)
    @test norm(A[:, 2:3]) > 1e-8

    rectangle = meshrectangle(1.0, 1.0, 0.5)
    rwg, bc = raviartthomas(rectangle), buffachristiansen(rectangle)
    mixed = MFIEFilter(rwg, bc)
    @test all(>(0), mixed.referenceplanes)
    @test all(==(first(mixed.referenceplanes)), mixed.candidateplanes)
    bctree = TwoNTree(bc.pos; builder=TwoNTreeBuilder(; minvalues=5))
    @test TreeMimicryPivoting(rwg.pos, bc.pos, bctree, mixed)(
        [1], [H2Trees.root(bctree)], 10
    )() == 0
    # Opposite triangle orientation represents the same physical plane.
    reversed = raviartthomas(-rectangle)
    flipped = MFIEFilter(rwg, reversed)
    @test all(==(first(flipped.referenceplanes)), flipped.candidateplanes)
    # Genuinely curved/creased full supports remain nonplanar.
    cube = meshcuboid(1.0, 1.0, 1.0, 0.5; generator=:compsciencemeshes)
    cubebc = buffachristiansen(cube)
    @test any(iszero, MFIEFilter(cubebc).candidateplanes)
    sphere = raviartthomas(meshicosphere(2))
    curved = MFIEFilter(sphere)
    @test all(iszero, curved.referenceplanes)
    spheretree = TwoNTree(sphere.pos; builder=TwoNTreeBuilder(; minvalues=10))
    curvedstate = TreeMimicryPivoting(sphere.pos, sphere.pos, spheretree, curved)(
        [1, 2, 3], [H2Trees.root(spheretree)], 10
    )
    @test curvedstate.filterstate.excludedplane == 0
    @test !curvedstate.filterstate.orientations.normalpriority
    angle = pi/7
    rotation = [1.0 0.0 0.0; 0.0 cos(angle) -sin(angle); 0.0 sin(angle) cos(angle)]
    rotatedmesh = CompScienceMeshes.Mesh(
        [SVector{3,Float64}(rotation*p) for p in vertices(rectangle)],
        collect(cells(rectangle)),
    )
    rotated = MFIEFilter(raviartthomas(rotatedmesh))
    @test all(==(first(rotated.referenceplanes)), rotated.candidateplanes)
    @test first(rotated.referenceplanes) > 0
    @test_throws ArgumentError MFIEFilter(rwg; planarity_rtol=-1)
end
