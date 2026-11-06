# Shared physical-plane labels for complete BEAST basis supports. Rounded keys
# accelerate lookup only: every merge verifies actual triangle vertices and
# normals against a fixed representative plane at the requested tolerance.
function _support_plane_labels(
    reference::BEAST.Space,
    candidate::BEAST.Space;
    planarity_atol=nothing,
    planarity_rtol=nothing,
)
    rv, cv = vertices(reference.geo), vertices(candidate.geo)
    isempty(rv) && throw(ArgumentError("Reference geometry must have vertices."))
    isempty(cv) && throw(ArgumentError("Candidate geometry must have vertices."))
    lower, upper = first(rv), first(rv)
    for verts in (rv, cv), point in verts
        lower, upper = min.(lower, point), max.(upper, point)
    end
    origin = (lower + upper) / 2
    T, P = eltype(origin), typeof(origin)
    scale = norm(upper - lower)
    iszero(scale) && (scale = one(T))
    atol = isnothing(planarity_atol) ? zero(T) : T(planarity_atol)
    rtol = isnothing(planarity_rtol) ? T(128) * eps(T) : T(planarity_rtol)
    isfinite(atol) && atol >= 0 ||
        throw(ArgumentError("planarity_atol must be finite and nonnegative"))
    isfinite(rtol) && rtol >= 0 ||
        throw(ArgumentError("planarity_rtol must be finite and nonnegative"))
    tolerance = atol + rtol * scale
    angular_tolerance = rtol + atol / scale
    buckets = Dict{NTuple{4,Int64},Vector{Int32}}()
    representatives = Tuple{P,P}[]

    function cellplanes(space)
        verts = vertices(space.geo)
        triangles = collect(cells(space.geo))
        labels = zeros(Int32, length(triangles))
        for (i, cell) in enumerate(triangles)
            length(cell) == 3 || throw(
                ArgumentError("MFIE plane filtering requires triangular surface cells.")
            )
            points = (P(verts[cell[1]]), P(verts[cell[2]]), P(verts[cell[3]]))
            raw = cross(points[2]-points[1], points[3]-points[1])
            iszero(norm(raw)) && continue
            normal = raw / norm(raw)
            q = ntuple(k -> round(Int64, normal[k] * 1e8), 3)
            flip =
                q[1] < 0 || (q[1] == 0 && q[2] < 0) || (q[1] == 0 && q[2] == 0 && q[3] < 0)
            flip && (normal=(-normal); q=map(-, q))
            key = (q..., round(Int64, dot(normal, points[1]-origin) / scale * 1e8))
            function findplane(key)
                ids = get(buckets, key, nothing)
                isnothing(ids) && return Int32(0)
                for id in ids
                    n, point = representatives[id]
                    norm(cross(n, normal)) <= angular_tolerance || continue
                    all(p -> abs(dot(p-point, n)) <= tolerance, points) && return id
                end
                return Int32(0)
            end
            id = findplane(key)
            if iszero(id)
                # Adjacent lookup bins avoid losing a common plane at a rounding boundary.
                for delta in Iterators.product(-1:1, -1:1, -1:1, -1:1)
                    all(iszero, delta) && continue
                    id = findplane(ntuple(k -> key[k] + delta[k], 4))
                    !iszero(id) && break
                end
            end
            if iszero(id)
                push!(representatives, (normal, points[1]))
                id = Int32(length(representatives))
                push!(get!(Vector{Int32}, buckets, key), id)
            end
            labels[i] = id
        end
        return labels
    end

    function basisplanes(space, cells)
        labels = zeros(Int32, length(space.fns))
        for (i, fn) in enumerate(space.fns)
            plane, active = Int32(0), false
            for shape in fn
                iszero(shape.coeff) && continue
                id = cells[shape.cellid]
                if iszero(id) || (active && plane != id)
                    plane = Int32(0)
                    break
                end
                plane, active = id, true
            end
            labels[i] = plane
        end
        return labels
    end
    rcells = cellplanes(reference)
    ccells = reference.geo === candidate.geo ? rcells : cellplanes(candidate)

    # Normal groups of the planes: parallel planes at any offset share a group.
    normalbuckets = Dict{NTuple{3,Int64},Vector{Int32}}()
    normals = P[]
    planenormals = zeros(Int32, length(representatives))
    for (plane, (normal, _)) in enumerate(representatives)
        key = ntuple(k -> round(Int64, normal[k] * 1e8), 3)
        group = Int32(0)
        for delta in Iterators.product(-1:1, -1:1, -1:1)
            ids = get(normalbuckets, ntuple(k -> key[k] + delta[k], 3), nothing)
            isnothing(ids) && continue
            for id in ids
                norm(cross(normals[id], normal)) <= angular_tolerance && (group = id; break)
            end
            iszero(group) || break
        end
        if iszero(group)
            push!(normals, normal)
            group = Int32(length(normals))
            push!(get!(Vector{Int32}, normalbuckets, key), group)
        end
        planenormals[plane] = group
    end
    return (
        basisplanes(reference, rcells), basisplanes(candidate, ccells), planenormals, normals
    )
end

# Edge-direction ids of the candidate basis, from the integrated-current proxy for
# BC/RT expansions.
function _edgedirectionids(space::BEAST.Space)
    edges, normals = _batchedorientations(space)
    edgeids, _, _, _ = AdaptiveCrossApproximation.basisfunction_orientation_ids(
        edges, normals
    )
    return edgeids
end

"""
    MFIEFilter(referencespace::BEAST.Space, candidatespace=referencespace;
        planarity_atol=0, planarity_rtol=128eps(T))

Construct support-aware MFIE filtering for RWG or BC/RT expansions. All nonzero
triangle shapes of a basis must belong to the same physical plane to receive
a positive plane label. Plane grouping checks triangle vertices within
`planarity_atol + planarity_rtol * geometry_diameter`, plus matching normals.
Reference and candidate supports are compared to shared representative planes;
their mutual deviation can therefore be up to twice this roundoff tolerance.
These geometric tolerances are independent of the ACA compression tolerance.

BC edge directions use the integrated RT current as an orientation proxy.
Geometric plane rejection always uses the full support, independently of that
proxy.
"""
function AdaptiveCrossApproximation.MFIEFilter(
    reference::BEAST.Space,
    candidate::BEAST.Space=reference;
    planarity_atol=nothing,
    planarity_rtol=nothing,
)
    referenceplanes, candidateplanes, planenormals, normals = _support_plane_labels(
        reference, candidate; planarity_atol, planarity_rtol
    )
    return AdaptiveCrossApproximation.MFIEFilter(
        referenceplanes, candidateplanes, planenormals, normals, _edgedirectionids(candidate)
    )
end

"""
    EFIEFilter(candidatespace::BEAST.Space; planarity_atol=0, planarity_rtol=128eps(T))

Construct the fixed-budget EFIE filter for RWG or BC/RT expansions. A basis whose
complete support lies in one plane is labelled by the normal direction of that
plane, with the same tolerances as [`MFIEFilter`](@ref); other supports get `0`.
"""
function AdaptiveCrossApproximation.EFIEFilter(
    candidate::BEAST.Space; planarity_atol=nothing, planarity_rtol=nothing
)
    _, planes, planenormals, normals = _support_plane_labels(
        candidate, candidate; planarity_atol, planarity_rtol
    )
    normalgroups = Int32[iszero(plane) ? 0 : planenormals[plane] for plane in planes]
    return AdaptiveCrossApproximation.EFIEFilter(
        normalgroups, normals, _edgedirectionids(candidate)
    )
end
