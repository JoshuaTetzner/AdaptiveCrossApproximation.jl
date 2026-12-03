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
    pivotbuffer::Vector{T}
    leafused::Vector{Int}
    farlogr2::Vector{T}
    farlogleja::Vector{T}
    farlogh2::Vector{T}
    farcount::Int
    usedfar::Vector{Int}       # far-field position of every pivot
    farshell::Vector{Int}      # buffers of `stratifiedweights`
    shellcount::Vector{T}
    shellpivots::Vector{Int}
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
        zeros(T, 4 * maxrank),
        zeros(Int, maxrank),
        zeros(T, nactive),
        zeros(T, nactive),
        zeros(T, nactive),
        0,
        zeros(Int, maxrank),
        zeros(Int, nactive),
        T[],
        Int[],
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
    if length(pivstrat.farlogr2) < nactive
        resize!(pivstrat.farlogr2, nactive)
        resize!(pivstrat.farlogleja, nactive)
        resize!(pivstrat.farlogh2, nactive)
        resize!(pivstrat.farshell, nactive)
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
    fill!(pivstrat.usedfar, 0)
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

# Squared distance to the reference centroid (`w`), minimum (`h`) and scaled product
# (`leja`) of the squared distances to the previous pivots. Each pivot has the scale
# `|pⱼ - c₁|² + s²` (center `c₁` of the first node, spread `s` of the node centers), which
# bounds every scaled squared distance by 2. Returns the inverse of the smallest scale.
function _node_score!(
    pivstrat::TreeMimicryPivotingFunctor{D,T}, nodes, npivot::Int
) where {D,T}
    n = local_reset!(pivstrat, length(nodes))
    pos = pivstrat.pivoting.pos
    tree = pivstrat.pivoting.tree
    c1 = center(tree, nodes[1])
    spread2 = zero(T)
    @inbounds for i in 1:n
        c = center(tree, nodes[i])
        spread2 = max(spread2, sum(abs2, c - c1))
        pivstrat.w[i] = sum(abs2, c - pivstrat.refcentroid)
        pivstrat.h[i] = typemax(T)
    end
    hscale = typemax(T)
    @inbounds for j in 1:(npivot - 1)
        pj = pos[pivstrat.usedidcs[j]]
        d2c = sum(abs2, pj - c1) + spread2
        iszero(d2c) || (hscale = min(hscale, d2c))
        scale = iszero(d2c) ? one(T) : inv(d2c)
        for i in 1:n
            d2 = sum(abs2, pj - center(tree, nodes[i]))
            pivstrat.h[i] = min(pivstrat.h[i], d2)
            pivstrat.leja[i] *= d2 * scale
        end
    end
    return n, hscale == typemax(T) ? one(T) : inv(hscale)
end

# Ranks the nodes like the leaf candidates in `_best_leaf_index`: by the power
# `2(npivot-1)` of the score `leja^(2/(npivot-1)) * h * w^p`.
function _best_node(
    pivstrat::TreeMimicryPivotingFunctor{D,T}, nodes, npivot::Int
) where {D,T}
    n, hscale = _node_score!(pivstrat, nodes, npivot)
    rscale = pivstrat.w[1]
    iszero(rscale) && (rscale = one(T))
    p = pivstrat.pivoting.distanceexponent
    best = 1
    bestscore = zero(T)
    @inbounds for i in 1:n
        attraction = rscale / pivstrat.w[i]
        score = if npivot == 1
            attraction
        else
            pivstrat.leja[i]^2 * _ipow(pivstrat.h[i] * hscale * _ipow(attraction, p), npivot - 1)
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

# Scores of the far-field nodes, kept across pivots: the log squared distance to the
# reference centroid and the sum and minimum of the log squared distances to the
# previous pivots. Each new pivot adds one distance per far-field node.
function _update_farscores!(pivstrat::TreeMimicryPivotingFunctor{D,T}, npivot::Int) where {D,T}
    tree = pivstrat.pivoting.tree
    pos = pivstrat.pivoting.pos
    if npivot == 1
        @inbounds for i in 1:(pivstrat.nactive)
            c = center(tree, pivstrat.farfield[i])
            pivstrat.farlogr2[i] = log(sum(abs2, c - pivstrat.refcentroid))
            pivstrat.farlogleja[i] = zero(T)
            pivstrat.farlogh2[i] = T(Inf)
        end
        pivstrat.farcount = 0
    end
    while pivstrat.farcount < npivot - 1
        pivstrat.farcount += 1
        pj = pos[pivstrat.usedidcs[pivstrat.farcount]]
        @inbounds for i in 1:(pivstrat.nactive)
            l = log(sum(abs2, pj - center(tree, pivstrat.farfield[i])))
            pivstrat.farlogleja[i] += l
            pivstrat.farlogh2[i] = min(pivstrat.farlogh2[i], l)
        end
    end
    return nothing
end

# Best far-field position among `candidates`, ranked like `_best_node` by the logarithm
# of the score's power `2(npivot-1)`.
function _best_farnode(pivstrat::TreeMimicryPivotingFunctor{D,T}, candidates, npivot::Int) where {D,T}
    p = pivstrat.pivoting.distanceexponent
    best = 0
    bestscore = zero(T)
    @inbounds for i in candidates
        score = if npivot == 1
            -pivstrat.farlogr2[i]
        else
            2 * pivstrat.farlogleja[i] +
            (npivot - 1) * (pivstrat.farlogh2[i] - p * pivstrat.farlogr2[i])
        end
        if iszero(best) || score > bestscore
            best = i
            bestscore = score
        end
    end
    return best
end

# `_findcluster` on the far field, using the far-field scores kept across pivots.
function _findcluster_far(pivstrat::TreeMimicryPivotingFunctor, npivot::Int, dir::Int32)
    fs = pivstrat.filterstate
    tree = pivstrat.pivoting.tree
    farfield = pivstrat.farfield
    candidates = _depth_buffer!(pivstrat, 1)
    @inbounds for i in 1:(pivstrat.nactive)
        node = farfield[i]
        if !_emptycluster(pivstrat, node) && _accepts_node(fs, pivstrat, node, dir)
            push!(candidates, i)
        end
    end
    while !isempty(candidates)
        position = _best_farnode(pivstrat, candidates, npivot)
        node = farfield[position]
        pivstrat.usedfar[npivot] = position
        if iszero(firstchild(tree, node))
            nodeidcs = values(tree, node)
            allused = true
            @inbounds for idx in nodeidcs
                _used_index(pivstrat, idx, npivot - 1) && continue
                allused = false
                _accepts_index(fs, pivstrat, idx, dir) && return node
            end
            allused && _mark_emptycluster!(pivstrat, node)
            filter!(i -> farfield[i] != node, candidates)
            continue
        end

        target = _findcluster(pivstrat, children(tree, node), npivot, dir, 2)
        !iszero(target) && return target
        filter!(i -> farfield[i] != node, candidates)
    end
    return 0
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
# Previous pivots inside the leaf `node`: the only candidates of the leaf already used.
@inline function _collect_leafused!(pivstrat::TreeMimicryPivotingFunctor, node::Int, nused::Int)
    nlocal = 0
    @inbounds for k in 1:nused
        if pivstrat.usednodes[k] == node
            nlocal += 1
            pivstrat.leafused[nlocal] = pivstrat.usedidcs[k]
        end
    end
    return nlocal
end

@inline function _leafused(pivstrat::TreeMimicryPivotingFunctor, idx::Int, nlocal::Int)
    @inbounds for k in 1:nlocal
        pivstrat.leafused[k] == idx && return true
    end
    return false
end

# x^n by repeated squaring, without the error compensation of `Float64^Int`: the
# result only ranks candidates.
@inline function _ipow(x::T, n::Int) where {T<:AbstractFloat}
    r = one(T)
    while n > 0
        isodd(n) && (r *= x)
        x *= x
        n >>= 1
    end
    return r
end

# The leaf score `leja^(2/(npivot-1)) * h * w^p` (geometric mean and minimum distance to
# the previous pivots, attraction `w = 1/distance` to the reference centroid) is ranked by
# its power `2(npivot-1)`, `(Πd²)² * (h² / r²ᵖ)^(npivot-1)`, which needs neither square
# roots nor real powers. The squared distances are scaled by constants per pivot and
# per leaf, which keeps the integer powers in range and leaves the ranking unchanged.
function _best_leaf_index(
    pivstrat::TreeMimicryPivotingFunctor{D,T}, node::Int, nodeidcs, npivot::Int, dir::Int32
) where {D,T}
    fs = pivstrat.filterstate
    n = length(nodeidcs)
    pos = pivstrat.pivoting.pos
    nprev = npivot - 1
    nlocal = _collect_leafused!(pivstrat, node, nprev)

    # Edge balancing: with two or three edge keys among the eligible candidates only
    # the keys with the fewest previous pivots are allowed (0 = disallowed); with
    # more keys geometry alone decides.
    nkeys = 0
    key1 = key2 = key3 = 0
    if _has_edge_keys(fs)
        @inbounds for i in 1:n
            idx = nodeidcs[i]
            _leafused(pivstrat, idx, nlocal) && continue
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
            @inbounds for k in 1:nprev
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

    # Previous pivots as coordinate arrays with their inverse scale `|pⱼ - c|² + ρ²`
    # (leaf center `c`, leaf radius `ρ`), which bounds every scaled squared distance
    # of a leaf candidate by 2 and keeps it away from 0 for pivots inside the leaf.
    c = center(pivstrat.pivoting.tree, node)
    radius2 = zero(T)
    @inbounds for i in 1:n
        radius2 = max(radius2, sum(abs2, pos[nodeidcs[i]] - c))
    end
    buf = pivstrat.pivotbuffer
    m = length(buf) ÷ 4
    hscale = typemax(T)
    @inbounds for j in 1:nprev
        pj = pos[pivstrat.usedidcs[j]]
        buf[j], buf[m + j], buf[2m + j] = pj[1], pj[2], pj[3]
        d2 = sum(abs2, pj - c) + radius2
        buf[3m + j] = iszero(d2) ? one(T) : inv(d2)
        iszero(d2) || (hscale = min(hscale, d2))
    end
    hscale = nprev == 0 || hscale == typemax(T) ? one(T) : inv(hscale)
    rscale = sum(abs2, c - pivstrat.refcentroid)
    iszero(rscale) && (rscale = one(T))
    p = pivstrat.pivoting.distanceexponent

    best = 0
    bestscore = zero(T)
    @inbounds for i in 1:n
        idx = nodeidcs[i]
        _leafused(pivstrat, idx, nlocal) && continue
        _accepts_index(fs, pivstrat, idx, dir) || continue
        if balance
            key = _edge_key(fs, idx)
            (key == key1 || key == key2 || key == key3) || continue
        end
        x = pos[idx]
        attraction = rscale / sum(abs2, x - pivstrat.refcentroid)
        score = if npivot == 1
            attraction
        else
            x1, x2, x3 = x[1], x[2], x[3]
            hmin = typemax(T)
            lejaprod = one(T)
            @fastmath @simd for j in 1:nprev
                d2 = (buf[j] - x1)^2 + (buf[m + j] - x2)^2 + (buf[2m + j] - x3)^2
                hmin = min(hmin, d2)
                lejaprod *= d2 * buf[3m + j]
            end
            lejaprod^2 * _ipow(hmin * hscale * _ipow(attraction, p), nprev)
        end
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
    _update_farscores!(pivstrat, npivot)
    while true
        target = _findcluster_far(pivstrat, npivot, direction)
        if iszero(target)
            newdir, ok = _advance_direction(fs, pivstrat, npivot - 1, direction)
            ok || return _exhausted_pivot(fs)
            direction = newdir
            _reset_phase!(fs, direction)
            continue
        end
        nodeidcs = values(tree, target)
        leafidx = _best_leaf_index(pivstrat, target, nodeidcs, npivot, direction)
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

"""
    stratifiedweights(functor::TreeMimicryPivotingFunctor, npivots::Int;
        shellratio=2^(1/4)) -> Vector

Weights of the first `npivots` pivots selected by `functor` (a functor of
[`TreeMimicryPivoting`](@ref)) for [`WeightedFNormEstimator`](@ref): the number of
far-field indices each pivot stands for.

The far-field clusters are sorted into shells by the distance `d` of their centre from
the reference centroid, shell `floor(log(d / d0) / log(shellratio))` with the smallest
such distance `d0`. Shell `i` holds `N_i` indices that may become pivots (all values of
its clusters, without those the filter excludes) and `q_i` pivots, those selected from
its clusters. Shells without pivots are merged into the next nearer shell with pivots,
the nearest ones into the first shell with pivots. Every pivot of shell `i` gets the
weight `N_i / q_i`.

Within a shell, the weighted sum of the squared column norms of the pivots is the
number of indices times their mean squared column norm, so it lies between the smallest
and the largest squared column norm of the shell times `N_i`. If every eligible index is
a pivot, all weights are one and the weighted sum is the exact squared Frobenius norm.
"""
function stratifiedweights(
    functor::TreeMimicryPivotingFunctor{D,T}, npivots::Int; shellratio=2^(1 / 4)
) where {D,T}
    weights = ones(T, npivots)
    nactive = functor.nactive
    (npivots == 0 || nactive == 0) && return weights
    tree = functor.pivoting.tree
    fs = functor.filterstate
    d0² = T(Inf)
    @inbounds for i in 1:nactive
        d0² = min(d0², sum(abs2, center(tree, functor.farfield[i]) - functor.refcentroid))
    end
    d0² > 0 || return weights
    all(k -> functor.usedfar[k] > 0, 1:npivots) || return weights
    twologratio = 2 * log(T(shellratio))     # shell of a squared distance
    nshells = 0
    @inbounds for i in 1:nactive
        d² = sum(abs2, center(tree, functor.farfield[i]) - functor.refcentroid)
        shell = floor(Int, log(d² / d0²) / twologratio) + 1
        functor.farshell[i] = shell
        nshells = max(nshells, shell)
    end
    counts, pivots = functor.shellcount, functor.shellpivots
    length(counts) < nshells && (resize!(counts, nshells); resize!(pivots, nshells))
    fill!(view(counts, 1:nshells), zero(T))
    fill!(view(pivots, 1:nshells), 0)
    @inbounds for i in 1:nactive
        counts[functor.farshell[i]] += _eligiblecount(fs, functor, functor.farfield[i])
    end
    @inbounds for k in 1:npivots
        pivots[functor.farshell[functor.usedfar[k]]] += 1
    end
    # Merge shells without pivots into the next nearer shell with pivots.
    target = findfirst(>(0), view(pivots, 1:nshells))
    @inbounds for shell in 1:nshells
        if pivots[shell] > 0
            target = shell
        elseif shell != target
            counts[target] += counts[shell]
            counts[shell] = zero(T)
        end
    end
    @inbounds for k in 1:npivots
        shell = functor.farshell[functor.usedfar[k]]
        weights[k] = counts[shell] / pivots[shell]
    end
    return weights
end

