"""
    TreeMimicryPivoting{D,T,TreeType,Filter} <: GeoPivStrat

Tree-aware mimicry pivoting strategy.

This strategy adapts the `MimicryPivoting` idea to a hierarchical tree of clusters.
Instead of selecting individual points directly, it navigates the tree to pick
clusters and then nodes within those clusters so that the selected pivots mimic a
reference distribution at multiple scales.

A pluggable [`PivotingFilter`](@ref) restricts the tree descent and the pivot
selection. The default [`NoFilter`](@ref) accepts every node and index, recovering
the plain geometric strategy. [`AdaptiveEFIEFilter`](@ref) groups basis functions
by normal direction and samples them round robin until each group converges.
[`EFIEFilter`](@ref) and [`MFIEFilter`](@ref) do the same for fixed-budget
sampling, with normal-direction and plane groups respectively.

# Fields

  - `refpos::Vector{SVector{D,T}}`: Reference positions to mimic (e.g., parent pivots)
  - `pos::Vector{SVector{D,T}}`: Candidate point positions
  - `tree::TreeType`: Tree providing cluster centers, children and values
  - `filter::Filter`: Restriction on descent and pivot selection
  - `distanceexponent::Int`: Exponent `p` of the attraction `w^p`, `w = 1/distance` to
    the reference centroid, in the node and leaf scores

# Type parameters

  - `D`: spatial dimension
  - `T`: numeric type for coordinates
  - `TreeType`: tree adapter (must implement `center`, `values`, `children`, `firstchild`)
  - `Filter`: filter type, statically dispatched in the per-pivot hot loops
"""
struct TreeMimicryPivoting{D,T,TreeType,Filter} <: GeoPivStrat
    refpos::Vector{SVector{D,T}}
    pos::Vector{SVector{D,T}}
    tree::TreeType
    filter::Filter
    distanceexponent::Int
end

"""
    TreeMimicryPivoting(refpos, pos, tree; distanceexponent=4)
    TreeMimicryPivoting(refpos, pos, tree, filter; distanceexponent=4)

Build a [`TreeMimicryPivoting`](@ref) strategy. `refpos`/`pos` are the reference
positions to mimic (e.g. parent pivots) and the candidate point positions; `tree`
is a tree adapter providing `center`, `values`, `children` and `firstchild` (the
ACAH2Trees extension supplies a ready-made adapter for `H2Trees.TwoNTree`).

The three-argument form uses the default [`NoFilter`](@ref) (no directional
restriction). Pass an explicit `filter` (a [`PivotingFilter`](@ref), e.g.
[`AdaptiveEFIEFilter`](@ref)) to restrict tree descent and pivot selection.
Filters may prepare shared per-node metadata at construction. [`EFIEFilter`](@ref)
and [`MFIEFilter`](@ref) additionally require the tree's `root` method.
"""
function TreeMimicryPivoting(
    refpos::Vector{SVector{D,T}}, pos::Vector{SVector{D,T}}, tree; distanceexponent::Int=4
) where {D,T<:Real}
    return TreeMimicryPivoting{D,T,typeof(tree),NoFilter}(
        refpos, pos, tree, NoFilter(), distanceexponent
    )
end

function TreeMimicryPivoting(
    refpos::Vector{SVector{D,T}},
    pos::Vector{SVector{D,T}},
    tree,
    filter::PivotingFilter;
    distanceexponent::Int=4,
) where {D,T<:Real}
    prepared = _prepare_filter(filter, tree)
    return TreeMimicryPivoting{D,T,typeof(tree),typeof(prepared)}(
        refpos, pos, tree, prepared, distanceexponent
    )
end

mutable struct TreeMimicryPivotingFunctor{D,T,TreeType,Filter,FState} <: GeoPivStratFunctor
    pivoting::TreeMimicryPivoting{D,T,TreeType,Filter}
    filterstate::FState
    nactive::Int
    refcentroid::SVector{D,T}
    farfield::Vector{Int}
    h::Vector{T}
    leja::Vector{T}
    w::Vector{T}
    emptyclusters::Vector{Int}
    nempty::Int
    usednodes::Vector{Int}
    usedidcs::Vector{Int}
    candidatebuffers::Vector{Vector{Int}}
end

function _functor(
    pivstrat::TreeMimicryPivoting{D,T}, filterstate, refidcs, idcs, maxrank::Int
) where {D,T}
    nactive = length(idcs)
    functor = TreeMimicryPivotingFunctor(
        pivstrat,
        filterstate,
        nactive,
        _centroid(pivstrat.refpos, refidcs),
        collect(Int, idcs),
        zeros(T, nactive),
        ones(T, nactive),
        zeros(T, nactive),
        zeros(Int, maxrank),
        0,
        zeros(Int, maxrank),
        zeros(Int, maxrank),
        Vector{Int}[],
    )
    _reset_filterstate!(filterstate, functor, refidcs)
    return functor
end

function (pivstrat::TreeMimicryPivoting{D,T,TreeType,NoFilter})(
    refidcs::AbstractVector{Int}, idcs::AbstractVector{Int}, maxrank::Int
) where {D,T,TreeType}
    return _functor(pivstrat, NoFilterState(), refidcs, idcs, maxrank)
end

_buildpivstrat(
    strat::TreeMimicryPivoting{D,T,TreeType,NoFilter}, refidcs, idcs, maxrank
) where {D,T,TreeType} = strat(refidcs, idcs, maxrank)

function Base.resize!(pivstrat::TreeMimicryPivotingFunctor, nactive::Int)
    length(pivstrat.farfield) < nactive && resize!(pivstrat.farfield, nactive)
    if length(pivstrat.h) < nactive
        resize!(pivstrat.h, nactive)
        resize!(pivstrat.leja, nactive)
        resize!(pivstrat.w, nactive)
    end
    pivstrat.nactive = nactive
    return nothing
end

function reset!(
    pivstrat::TreeMimicryPivotingFunctor{D,T},
    refidcs::AbstractVector{Int},
    idcs::AbstractVector{Int},
) where {D,T}
    resize!(pivstrat, length(idcs))
    @inbounds for i in 1:(pivstrat.nactive)
        pivstrat.farfield[i] = Int(idcs[i])
    end
    pivstrat.refcentroid = _centroid(pivstrat.pivoting.refpos, refidcs)
    fill!(view(pivstrat.h, 1:(pivstrat.nactive)), zero(T))
    fill!(view(pivstrat.leja, 1:(pivstrat.nactive)), one(T))
    fill!(view(pivstrat.w, 1:(pivstrat.nactive)), zero(T))
    fill!(pivstrat.emptyclusters, 0)
    fill!(pivstrat.usednodes, 0)
    fill!(pivstrat.usedidcs, 0)
    pivstrat.nempty = 0
    _reset_filterstate!(pivstrat.filterstate, pivstrat, refidcs)
    return nothing
end

@inline function local_reset!(pivstrat::TreeMimicryPivotingFunctor{D,T}, n::Int) where {D,T}
    if length(pivstrat.h) < n
        resize!(pivstrat.h, n)
        resize!(pivstrat.leja, n)
        resize!(pivstrat.w, n)
    end
    fill!(view(pivstrat.h, 1:n), zero(T))
    fill!(view(pivstrat.leja, 1:n), one(T))
    fill!(view(pivstrat.w, 1:n), zero(T))
    return n
end

# --- empty-cluster bookkeeping ---------------------------------------------
@inline function _emptycluster(pivstrat::TreeMimicryPivotingFunctor, node::Int)
    @inbounds for i in 1:(pivstrat.nempty)
        pivstrat.emptyclusters[i] == node && return true
    end
    return false
end

@inline function _mark_emptycluster!(pivstrat::TreeMimicryPivotingFunctor, node::Int)
    _emptycluster(pivstrat, node) && return nothing
    if pivstrat.nempty == length(pivstrat.emptyclusters)
        resize!(pivstrat.emptyclusters, max(1, 2 * length(pivstrat.emptyclusters)))
    end
    pivstrat.nempty += 1
    pivstrat.emptyclusters[pivstrat.nempty] = node
    return nothing
end

@inline function _used_index(pivstrat::TreeMimicryPivotingFunctor, idx::Int, nused::Int)
    @inbounds for k in 1:nused
        pivstrat.usedidcs[k] == idx && return true
    end
    return false
end

@inline _nodirection() = Int32(-1)

# The pivot-selection engine below routes through the PivotingFilter interface
# hooks defined in filters/abstractfilter.jl. For NoFilter the identity defaults
# apply (accept everything, one directionless phase); the EFIE/MFIE filters override them.

# --- cluster scoring / descent ---------------------------------------------
@inline function _first_index(w, n)
    best = 1
    bestscore = w[1]^4
    @inbounds for i in 2:n
        score = w[i]^4
        if score > bestscore
            best = i
            bestscore = score
        end
    end
    return best
end

function _node_score!(
    pivstrat::TreeMimicryPivotingFunctor{D,T}, nodes, npivot::Int
) where {D,T}
    n = local_reset!(pivstrat, length(nodes))
    pos = pivstrat.pivoting.pos
    tree = pivstrat.pivoting.tree
    @inbounds for i in 1:n
        c = center(tree, nodes[i])
        pivstrat.w[i] = inv(norm(c - pivstrat.refcentroid))
        if npivot > 1
            pivstrat.h[i] = norm(pos[pivstrat.usedidcs[1]] - c)
            pivstrat.leja[i] = pivstrat.h[i]
            for j in 2:(npivot - 1)
                dist = norm(pos[pivstrat.usedidcs[j]] - c)
                pivstrat.h[i] = min(pivstrat.h[i], dist)
                pivstrat.leja[i] *= dist
            end
        end
    end
    return n
end

function _best_node(
    pivstrat::TreeMimicryPivotingFunctor{D,T}, nodes, npivot::Int
) where {D,T}
    n = _node_score!(pivstrat, nodes, npivot)
    exponent = npivot == 1 ? zero(T) : T(2) / T(npivot - 1)
    p = pivstrat.pivoting.distanceexponent
    best = 1
    bestscore = zero(T)
    @inbounds for i in 1:n
        score = if npivot == 1
            pivstrat.w[i]^p
        else
            (pivstrat.leja[i]^exponent) * pivstrat.h[i] * (pivstrat.w[i]^p)
        end
        if i == 1 || score > bestscore
            best = i
            bestscore = score
        end
    end
    return nodes[best]
end

# Reusable per-recursion-depth candidate buffer, pooled on the functor so tree
# descent doesn't allocate a fresh `Vector{Int}` at every level, for every pivot,
# on every backtrack.
function _depth_buffer!(pivstrat::TreeMimicryPivotingFunctor, depth::Int)
    buffers = pivstrat.candidatebuffers
    while length(buffers) < depth
        push!(buffers, Int[])
    end
    buf = buffers[depth]
    empty!(buf)
    return buf
end

function _candidate_nodes(
    pivstrat::TreeMimicryPivotingFunctor, nodes, dir::Int32, depth::Int
)
    fs = pivstrat.filterstate
    out = _depth_buffer!(pivstrat, depth)
    Base.haslength(nodes) && sizehint!(out, length(nodes))
    @inbounds for node in nodes
        inode = Int(node)
        if !_emptycluster(pivstrat, inode) && _accepts_node(fs, pivstrat, inode, dir)
            push!(out, inode)
        end
    end
    return out
end

function _findcluster(
    pivstrat::TreeMimicryPivotingFunctor, nodes, npivot::Int, dir::Int32, depth::Int=1
)
    fs = pivstrat.filterstate
    tree = pivstrat.pivoting.tree
    candidates = _candidate_nodes(pivstrat, nodes, dir, depth)
    while !isempty(candidates)
        node = _best_node(pivstrat, candidates, npivot)
        if iszero(firstchild(tree, node))
            nodeidcs = values(tree, node)
            allused = true
            @inbounds for idx in nodeidcs
                _used_index(pivstrat, idx, npivot - 1) && continue
                allused = false
                _accepts_index(fs, pivstrat, idx, dir) && return node
            end
            allused && _mark_emptycluster!(pivstrat, node)
            filter!(!=(node), candidates)
            continue
        end

        target = _findcluster(pivstrat, children(tree, node), npivot, dir, depth + 1)
        !iszero(target) && return target
        filter!(!=(node), candidates)
    end
    return 0
end

# --- leaf selection --------------------------------------------------------
function _leaf_score(
    pivstrat::TreeMimicryPivotingFunctor{D,T}, localidx::Int, npivot::Int
) where {D,T}
    p = pivstrat.pivoting.distanceexponent
    npivot == 1 && return pivstrat.w[localidx]^p
    exponent = T(2) / T(npivot - 1)
    return (pivstrat.leja[localidx]^exponent) * pivstrat.h[localidx] * (pivstrat.w[localidx]^p)
end

function _best_leaf_index(
    pivstrat::TreeMimicryPivotingFunctor, nodeidcs, npivot::Int, dir::Int32
)
    fs = pivstrat.filterstate
    n = local_reset!(pivstrat, length(nodeidcs))
    pos = pivstrat.pivoting.pos
    @inbounds for i in 1:n
        idx = nodeidcs[i]
        pivstrat.w[i] = inv(norm(pos[idx] - pivstrat.refcentroid))
        if npivot > 1
            pivstrat.h[i] = norm(pos[pivstrat.usedidcs[1]] - pos[idx])
            pivstrat.leja[i] = pivstrat.h[i]
            for j in 2:(npivot - 1)
                dist = norm(pos[pivstrat.usedidcs[j]] - pos[idx])
                pivstrat.h[i] = min(pivstrat.h[i], dist)
                pivstrat.leja[i] *= dist
            end
        end
    end

    # Edge balancing: with two or three edge keys among the eligible candidates only
    # the keys with the fewest previous pivots are allowed (0 = disallowed); with
    # more keys geometry alone decides.
    nkeys = 0
    key1 = key2 = key3 = 0
    if _has_edge_keys(fs)
        @inbounds for i in 1:n
            idx = nodeidcs[i]
            _used_index(pivstrat, idx, npivot - 1) && continue
            _accepts_index(fs, pivstrat, idx, dir) || continue
            key = _edge_key(fs, idx)
            (key == key1 || key == key2 || key == key3) && continue
            nkeys += 1
            nkeys > 3 && break
            nkeys == 1 && (key1 = key)
            nkeys == 2 && (key2 = key)
            nkeys == 3 && (key3 = key)
        end
        if 2 <= nkeys <= 3
            count1 = count2 = count3 = 0
            @inbounds for k in 1:(npivot - 1)
                key = _edge_key(fs, pivstrat.usedidcs[k])
                count1 += key == key1
                count2 += key == key2
                count3 += key == key3
            end
            nkeys == 2 && (count3 = typemax(Int))
            fewest = min(count1, count2, count3)
            count1 > fewest && (key1 = 0)
            count2 > fewest && (key2 = 0)
            count3 > fewest && (key3 = 0)
        end
    end
    balance = 2 <= nkeys <= 3

    best = 0
    bestscore = zero(eltype(pivstrat.w))
    @inbounds for i in 1:n
        idx = nodeidcs[i]
        _used_index(pivstrat, idx, npivot - 1) && continue
        _accepts_index(fs, pivstrat, idx, dir) || continue
        if balance
            key = _edge_key(fs, idx)
            (key == key1 || key == key2 || key == key3) || continue
        end
        score = _leaf_score(pivstrat, i, npivot)
        if iszero(best) || score > bestscore
            best = i
            bestscore = score
        end
    end
    return best
end

# --- pivot selection -------------------------------------------------------
function (pivstrat::TreeMimicryPivotingFunctor)(npivot::Int)
    fs = pivstrat.filterstate
    tree = pivstrat.pivoting.tree
    direction = _initial_direction(fs, pivstrat, npivot - 1)
    _reset_phase!(fs, direction)
    while true
        target = _findcluster(
            pivstrat, view(pivstrat.farfield, 1:(pivstrat.nactive)), npivot, direction
        )
        if iszero(target)
            newdir, ok = _advance_direction(fs, pivstrat, npivot - 1, direction)
            ok || return _exhausted_pivot(fs)
            direction = newdir
            _reset_phase!(fs, direction)
            continue
        end
        nodeidcs = values(tree, target)
        leafidx = _best_leaf_index(pivstrat, nodeidcs, npivot, direction)
        if !iszero(leafidx)
            pivstrat.usednodes[npivot] = target
            pivstrat.usedidcs[npivot] = nodeidcs[leafidx]
            issubset(nodeidcs, view(pivstrat.usedidcs, 1:npivot)) &&
                _mark_emptycluster!(pivstrat, target)
            return pivstrat.usedidcs[npivot]
        end
        issubset(nodeidcs, view(pivstrat.usedidcs, 1:(npivot - 1))) &&
            _mark_emptycluster!(pivstrat, target)
    end
end

(pivstrat::TreeMimicryPivotingFunctor)() = pivstrat(1)

function update_refcentroid!(
    functor::TreeMimicryPivotingFunctor, refidcs::AbstractVector{<:Integer}
)
    functor.refcentroid = _centroid(functor.pivoting.refpos, refidcs)
    return functor
end
