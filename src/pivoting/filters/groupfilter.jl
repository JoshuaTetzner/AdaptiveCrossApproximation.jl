# Group filters for fixed-budget TreeMimicryPivoting. Every candidate carries a
# group label (EFIE: normal direction, MFIE: physical plane; 0 = crease/curved).
# Per reference cluster at most three nearly orthogonal normals of the active far
# field are selected, each contributing its two largest labels as groups; all
# remaining candidates form one rest group. Pivots are drawn round robin from the
# group with the fewest pivots relative to its weight (1 per group, 1/ngroups for
# the rest group). The MFIE filter additionally excludes the reference plane.

"""
    GroupFilter

Abstract supertype of the fixed-budget group filters [`EFIEFilter`](@ref) and
[`MFIEFilter`](@ref). Both share selection, group schedule and edge balancing; they
differ only in the group labels and in the coplanar exclusion of the MFIE.
"""
abstract type GroupFilter <: PivotingFilter end

"""
    EFIEFilter(normalgroups, normals, edgedirections)
    EFIEFilter(candidatespace; planarity_atol=0, planarity_rtol=128eps(T))

Fixed-budget EFIE filter for [`TreeMimicryPivoting`](@ref). Candidates are grouped
by the unsigned normal direction of their complete support; parallel planes share
a group and `0` marks supports crossing a crease or lying on a curved surface.

Per reference cluster at most three nearly orthogonal (`|n1·n2| ≤ 0.25`) normal
groups of the active far field are selected, the largest first. The remaining
candidates form one rest group. With at least two selected groups, every pivot is
drawn from the group with the fewest pivots relative to its weight: `1` per group
and `1 / number of groups` for the rest group. A group without unused candidates
is skipped. With fewer than two groups only geometry and edge balancing apply.

Within a leaf, with two or three edge directions (counted jointly with the group)
among the eligible candidates, only the directions with the fewest previous pivots
are allowed; with more directions only the geometric score decides.

`normalgroups` holds one label per candidate, `normals[g]` a representative
direction of group `g`, `edgedirections` one edge-direction id per candidate. The
BEAST constructor derives them from the complete basis supports, including BC
expansions. Exhausted sampling returns `0`; batched selection must stop there.

For adaptive (IACA) sampling use [`AdaptiveEFIEFilter`](@ref).
"""
struct EFIEFilter <: GroupFilter
    labels::Vector{Int32}
    labelnormals::Vector{Int32}
    normals::Vector{SVector{3,Float64}}
    edgekeys::Vector{Int32}
    nodefirst::Vector{Int}
    nodelast::Vector{Int}
    nodelabels::Vector{Int32}
    nodecounts::Vector{Int}
end

"""
    MFIEFilter(referenceplanes, candidateplanes, planenormals, normals, edgedirections)
    MFIEFilter(referencespace, candidatespace=referencespace;
        planarity_atol=0, planarity_rtol=128eps(T))

Fixed-budget MFIE filter for [`TreeMimicryPivoting`](@ref). It follows the
[`EFIEFilter`](@ref) with two changes, both caused by the exact zero coupling of
coplanar test and trial functions in the Maxwell double layer:

  - groups are physical planes instead of normal directions, so parallel planes
    (including the two faces of a thin wall) are separate groups; each selected
    normal contributes its two largest planes, giving at most six groups;
  - a plane `P` couples only to the reference supports outside `P`, so its group
    gets at most that many pivots; if all reference supports lie in `P`, its
    candidates are excluded;
  - if the eligible far field holds only one plane and crease supports, and the
    plane holds more than 75% of it, the creases form a rest group of weight 1/2
    (only creases see the reference part coplanar with that plane).

Plane labels are shared between both spaces; `0` marks a nonplanar support.
`planenormals[p]` is the normal group of plane `p` and `normals[g]` a
representative direction of normal group `g`.

Use only for the Maxwell double-layer integral. Coplanarity does not remove the
local identity/jump term of an MFIE operator.
"""
struct MFIEFilter <: GroupFilter
    referencelabels::Vector{Int32}
    labels::Vector{Int32}
    labelnormals::Vector{Int32}
    normals::Vector{SVector{3,Float64}}
    edgekeys::Vector{Int32}
    nodefirst::Vector{Int}
    nodelast::Vector{Int}
    nodelabels::Vector{Int32}
    nodecounts::Vector{Int}
end

# Compacts the candidate labels to 1:nlabels and their normal groups to 1:nnormals,
# and joins each edge direction with the label. Returns the label map for the
# reference side of the MFIE.
function _groupfilterdata(labels, labelnormals, normals, edgedirections)
    length(labels) == length(edgedirections) || throw(
        DimensionMismatch("One edge direction is required per candidate basis function.")
    )
    all(>=(0), labels) || throw(ArgumentError("Group labels must be nonnegative."))
    labelmap = zeros(Int32, maximum(labels; init=0))
    normalmap = zeros(Int32, length(normals))
    compactlabels = zeros(Int32, length(labels))
    compactnormals = Int32[]
    vectors = SVector{3,Float64}[]
    for (i, label) in enumerate(labels)
        iszero(label) && continue
        if iszero(labelmap[label])
            normal = labelnormals[label]
            if iszero(normalmap[normal])
                push!(vectors, normalize(SVector{3,Float64}(normals[normal])))
                normalmap[normal] = length(vectors)
            end
            push!(compactnormals, normalmap[normal])
            labelmap[label] = length(compactnormals)
        end
        compactlabels[i] = labelmap[label]
    end
    edgekeys, _ = orientation_ids(collect(zip(compactlabels, edgedirections)))
    return compactlabels, compactnormals, vectors, edgekeys, labelmap
end

function EFIEFilter(
    normalgroups::AbstractVector{<:Integer},
    normals::AbstractVector,
    edgedirections::AbstractVector{<:Integer},
)
    labels, labelnormals, vectors, edgekeys, _ = _groupfilterdata(
        normalgroups, eachindex(normals), normals, edgedirections
    )
    return EFIEFilter(labels, labelnormals, vectors, edgekeys, Int[], Int[], Int32[], Int[])
end

function MFIEFilter(
    referenceplanes::AbstractVector{<:Integer},
    candidateplanes::AbstractVector{<:Integer},
    planenormals::AbstractVector{<:Integer},
    normals::AbstractVector,
    edgedirections::AbstractVector{<:Integer},
)
    all(>=(0), referenceplanes) ||
        throw(ArgumentError("Plane labels must be nonnegative."))
    labels, labelnormals, vectors, edgekeys, labelmap = _groupfilterdata(
        candidateplanes, planenormals, normals, edgedirections
    )
    # Reference planes without candidates map to 0: excluding them is a no-op.
    referencelabels = Int32[
        0 < plane <= length(labelmap) ? labelmap[plane] : Int32(0) for
        plane in referenceplanes
    ]
    return MFIEFilter(
        referencelabels,
        labels,
        labelnormals,
        vectors,
        edgekeys,
        Int[],
        Int[],
        Int32[],
        Int[],
    )
end

# Per-node label histograms, stored contiguously: node `n` holds the entries
# `nodefirst[n]:nodelast[n]`. Built bottom-up once, visiting basis functions only
# in leaves.
function _nodelabelcounts(filter::GroupFilter, tree)
    nodefirst, nodelast = Int[], Int[]
    nodelabels, nodecounts = Int32[], Int[]
    counts = zeros(Int, length(filter.labelnormals) + 1)
    touched = Int32[]
    function visit!(node::Int)
        if iszero(firstchild(tree, node))
            for idx in values(tree, node)
                label = filter.labels[idx]
                iszero(counts[label + 1]) && push!(touched, label)
                counts[label + 1] += 1
            end
        else
            for child in children(tree, node)
                visit!(Int(child))
            end
            for child in children(tree, node), e in nodefirst[child]:nodelast[child]
                label = nodelabels[e]
                iszero(counts[label + 1]) && push!(touched, label)
                counts[label + 1] += nodecounts[e]
            end
        end
        if node > length(nodefirst)
            n = length(nodefirst)
            resize!(nodefirst, node)
            resize!(nodelast, node)
            fill!(view(nodefirst, (n + 1):node), 1)
            fill!(view(nodelast, (n + 1):node), 0)
        end
        nodefirst[node] = length(nodelabels) + 1
        for label in touched
            push!(nodelabels, label)
            push!(nodecounts, counts[label + 1])
            counts[label + 1] = 0
        end
        nodelast[node] = length(nodelabels)
        empty!(touched)
        return nothing
    end
    visit!(Int(root(tree)))
    return nodefirst, nodelast, nodelabels, nodecounts
end

_prepare_filter(f::EFIEFilter, tree) =
    EFIEFilter(f.labels, f.labelnormals, f.normals, f.edgekeys, _nodelabelcounts(f, tree)...)

_prepare_filter(f::MFIEFilter, tree) = MFIEFilter(
    f.referencelabels,
    f.labels,
    f.labelnormals,
    f.normals,
    f.edgekeys,
    _nodelabelcounts(f, tree)...,
)

"""
    GroupFilterState{F}

Per-factorization state of a [`GroupFilter`](@ref): the excluded plane, the selected
groups with their sizes and pivot counts, and reusable selection buffers.
"""
mutable struct GroupFilterState{F<:GroupFilter} <: PivotingFilterState
    filter::F
    excluded::Int32
    labeltotals::Vector{Int}
    normaltotals::Vector{Int}
    touchedlabels::Vector{Int32}
    touchednormals::Vector{Int32}
    labelgroups::Vector{Int32}
    grouplabels::Vector{Int32}
    groupsizes::Vector{Int}
    grouptaken::Vector{Int}
    ngroups::Int
    nlabelgroups::Int
    nseen::Int
end

function (pivoting::TreeMimicryPivoting{D,T,TreeType,<:GroupFilter})(
    refidcs::AbstractVector{Int}, idcs::AbstractVector{Int}, maxrank::Int
) where {D,T,TreeType}
    # At most three normals with two labels each, plus the rest group.
    state = GroupFilterState(
        pivoting.filter,
        Int32(-1),
        Int[],
        Int[],
        Int32[],
        Int32[],
        Int32[],
        zeros(Int32, 7),
        zeros(Int, 7),
        zeros(Int, 7),
        0,
        0,
        0,
    )
    return _functor(pivoting, state, refidcs, idcs, maxrank)
end

_buildpivstrat(
    pivoting::TreeMimicryPivoting{D,T,TreeType,<:GroupFilter}, refidcs, idcs, maxrank
) where {D,T,TreeType} = pivoting(refidcs, idcs, maxrank)

function _reset_filterstate!(fs::GroupFilterState, functor, refidcs)
    filter = fs.filter
    nlabels, nnormals = length(filter.labelnormals), length(filter.normals)
    if length(fs.labeltotals) < nlabels
        resize!(fs.labeltotals, nlabels)
        resize!(fs.labelgroups, nlabels)
        fill!(fs.labeltotals, 0)
        fill!(fs.labelgroups, 0)
    end
    if length(fs.normaltotals) < nnormals
        resize!(fs.normaltotals, nnormals)
        fill!(fs.normaltotals, 0)
    end
    @inbounds for g in 1:(fs.nlabelgroups)
        fs.labelgroups[fs.grouplabels[g]] = 0
    end
    fs.ngroups = 0
    fs.nlabelgroups = 0
    fs.nseen = 0

    # MFIE: a reference cluster in one plane excludes that plane (-1: none).
    excluded = Int32(-1)
    if filter isa MFIEFilter && !isempty(refidcs)
        excluded = filter.referencelabels[first(refidcs)]
        @inbounds for idx in refidcs
            filter.referencelabels[idx] == excluded || (excluded = Int32(-1); break)
        end
        iszero(excluded) && (excluded = Int32(-1))
    end
    fs.excluded = excluded

    # Candidate counts per label and per normal in the active far field.
    total = 0
    @inbounds for i in 1:(functor.nactive)
        node = functor.farfield[i]
        for e in filter.nodefirst[node]:filter.nodelast[node]
            label = filter.nodelabels[e]
            label == excluded && continue
            total += filter.nodecounts[e]
            iszero(label) && continue
            iszero(fs.labeltotals[label]) && push!(fs.touchedlabels, label)
            fs.labeltotals[label] += filter.nodecounts[e]
        end
    end
    @inbounds for label in fs.touchedlabels
        normal = filter.labelnormals[label]
        iszero(fs.normaltotals[normal]) && push!(fs.touchednormals, normal)
        fs.normaltotals[normal] += fs.labeltotals[label]
    end

    # Largest nearly orthogonal normals first, each with its two largest labels.
    normal1 = normal2 = Int32(0)
    @inbounds for k in 1:3
        best, bestcount = Int32(0), 0
        for normal in fs.touchednormals
            count = fs.normaltotals[normal]
            count > bestcount || continue
            v = filter.normals[normal]
            k > 1 && abs(dot(v, filter.normals[normal1])) > 0.25 && continue
            k > 2 && abs(dot(v, filter.normals[normal2])) > 0.25 && continue
            best, bestcount = normal, count
        end
        iszero(best) && break
        fs.normaltotals[best] = 0
        k == 1 && (normal1 = best)
        k == 2 && (normal2 = best)
        for _ in 1:2
            bestlabel, bestsize = Int32(0), 0
            for label in fs.touchedlabels
                filter.labelnormals[label] == best || continue
                size = fs.labeltotals[label]
                size > bestsize && iszero(fs.labelgroups[label]) || continue
                bestlabel, bestsize = label, size
            end
            iszero(bestlabel) && break
            fs.nlabelgroups += 1
            fs.grouplabels[fs.nlabelgroups] = bestlabel
            fs.groupsizes[fs.nlabelgroups] = bestsize
            fs.grouptaken[fs.nlabelgroups] = 0
            fs.labelgroups[bestlabel] = fs.nlabelgroups
        end
    end
    # MFIE: a single plane holding more than 75% of the far field next to crease
    # supports keeps the schedule: the creases form the rest group (weight 1/2).
    oneplane =
        filter isa MFIEFilter &&
        length(fs.touchedlabels) == 1 &&
        fs.groupsizes[1] < total &&
        4 * fs.groupsizes[1] > 3 * total
    @inbounds for label in fs.touchedlabels
        fs.labeltotals[label] = 0
    end
    @inbounds for normal in fs.touchednormals
        fs.normaltotals[normal] = 0
    end
    empty!(fs.touchedlabels)
    empty!(fs.touchednormals)

    if fs.nlabelgroups < 2 && !oneplane
        @inbounds for g in 1:(fs.nlabelgroups)
            fs.labelgroups[fs.grouplabels[g]] = 0
        end
        fs.nlabelgroups = 0
        return nothing
    end
    fs.ngroups = fs.nlabelgroups
    rest = total - sum(view(fs.groupsizes, 1:(fs.nlabelgroups)))
    # MFIE: a plane P couples only to the reference supports outside P, so its group
    # adds at most that many to the rank and gets at most that many pivots (s∖P).
    # `grouptaken` counts the reference supports in each plane group first.
    if filter isa MFIEFilter
        @inbounds for idx in refidcs
            label = filter.referencelabels[idx]
            iszero(label) && continue
            g = fs.labelgroups[label]
            iszero(g) || (fs.grouptaken[g] += 1)
        end
        @inbounds for g in 1:(fs.nlabelgroups)
            outside = length(refidcs) - fs.grouptaken[g]
            fs.groupsizes[g] = min(fs.groupsizes[g], outside)
            fs.grouptaken[g] = 0
        end
    end
    if rest > 0
        fs.ngroups += 1
        fs.grouplabels[fs.ngroups] = 0
        fs.groupsizes[fs.ngroups] = rest
        fs.grouptaken[fs.ngroups] = 0
    end
    return nothing
end

# Group of a non-excluded label; unselected labels belong to the rest group (last).
@inline function _group(fs::GroupFilterState, label::Int32)
    g = iszero(label) ? Int32(0) : @inbounds fs.labelgroups[label]
    return iszero(g) ? Int32(fs.ngroups) : g
end

# Group with the fewest pivots relative to its weight; the rest group has weight
# 1 / nlabelgroups, at most 1/2 (MFIE single plane). Ties go to the label groups.
function _lightest_group(fs::GroupFilterState)
    best, bestload = _nodirection(), typemax(Int)
    restweight = max(fs.nlabelgroups, 2)
    @inbounds for g in 1:(fs.ngroups)
        fs.grouptaken[g] < fs.groupsizes[g] || continue
        load = g > fs.nlabelgroups ? fs.grouptaken[g] * restweight : fs.grouptaken[g]
        if load < bestload
            best, bestload = Int32(g), load
        end
    end
    return best
end

function _initial_direction(
    fs::GroupFilterState, functor::TreeMimicryPivotingFunctor, nused::Int
)
    iszero(fs.ngroups) && return _nodirection()
    @inbounds for k in (fs.nseen + 1):nused
        fs.grouptaken[_group(fs, fs.filter.labels[functor.usedidcs[k]])] += 1
    end
    fs.nseen = nused
    return _lightest_group(fs)
end

function _advance_direction(
    fs::GroupFilterState, ::TreeMimicryPivotingFunctor, ::Int, dir::Int32
)
    dir < 0 && return (dir, false)
    fs.groupsizes[dir] = fs.grouptaken[dir]
    return (_lightest_group(fs), true)
end

@inline function _accepts_node(
    fs::GroupFilterState, ::TreeMimicryPivotingFunctor, node::Int, dir::Int32
)
    dir < 0 && fs.excluded < 0 && return true
    filter = fs.filter
    @inbounds for e in filter.nodefirst[node]:filter.nodelast[node]
        label = filter.nodelabels[e]
        label == fs.excluded && continue
        (dir < 0 || _group(fs, label) == dir) && return true
    end
    return false
end

@inline function _accepts_index(
    fs::GroupFilterState, ::TreeMimicryPivotingFunctor, idx::Int, dir::Int32
)
    label = @inbounds fs.filter.labels[idx]
    label == fs.excluded && return false
    return dir < 0 || _group(fs, label) == dir
end

# All indices except those in the excluded plane.
function _eligiblecount(fs::GroupFilterState, functor::TreeMimicryPivotingFunctor, node::Int)
    filter = fs.filter
    n = 0
    @inbounds for e in filter.nodefirst[node]:filter.nodelast[node]
        filter.nodelabels[e] == fs.excluded || (n += filter.nodecounts[e])
    end
    return n
end

@inline _has_edge_keys(::GroupFilterState) = true
@inline _edge_key(fs::GroupFilterState, idx::Int) = Int(@inbounds fs.filter.edgekeys[idx])
@inline _exhausted_pivot(::GroupFilterState) = 0
