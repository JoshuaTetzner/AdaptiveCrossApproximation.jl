"""
    FillDistance{D,F<:Real} <: GeoPivStrat

Geometric pivoting strategy based on fill distance minimization.

Selects pivots to minimize the fill distance, promoting well-distributed sampling in geometric space.

# Fields

  - `pos::Vector{SVector{D,F}}`: Geometric positions of all points (D-dimensional)

# Type Parameters

  - `D`: Spatial dimension
  - `F`: Floating point type for coordinates
"""
struct FillDistance{D,F<:Real} <: GeoPivStrat
    pos::Vector{SVector{D,F}}
end

mutable struct FillDistanceFunctor{D,F<:Real} <: GeoPivStratFunctor
    pivoting::FillDistance{D,F}
    nactive::Int
    idcs::Vector{Int}
    h::Vector{F}
end

function (pivstrat::FillDistance{D,F})(idcs::AbstractVector{<:Integer}) where {D,F<:Real}
    nactive = length(idcs)
    return FillDistanceFunctor(pivstrat, nactive, collect(Int, idcs), zeros(F, nactive))
end

function (pivstrat::FillDistance{D,F})(nidcs::Int) where {D,F<:Real}
    return FillDistanceFunctor(pivstrat, nidcs, zeros(Int, nidcs), zeros(F, nidcs))
end

function Base.resize!(pivstrat::FillDistanceFunctor{D,F}, nactive::Int) where {D,F<:Real}
    length(pivstrat.h) < nactive && resize!(pivstrat.h, nactive)
    length(pivstrat.idcs) < nactive && resize!(pivstrat.idcs, nactive)
    pivstrat.nactive = nactive
    return nothing
end

function reset!(
    pivstrat::FillDistanceFunctor{D,F}, idcs::AbstractVector{<:Integer}
) where {D,F<:Real}
    nactive = length(idcs)
    resize!(pivstrat, nactive)

    @inbounds for i in 1:nactive
        pivstrat.idcs[i] = Int(idcs[i])
    end
    fill!(view(pivstrat.h, 1:nactive), zero(F))
    return nothing
end

function (pivstrat::Union{Leja2Functor{D,F},FillDistanceFunctor{D,F}})() where {D,F}
    leja2_init!(pivstrat, pivstrat.idcs[1], pivstrat.nactive)
    return 1
end

(pivstrat::FillDistanceFunctor)(::AbstractArray) = _nextgeometric!(pivstrat)

# IACA: the reference side is not used; the functors return global indices.
_buildpivstrat(strat::Union{Leja2,FillDistance}, _, idcs, _) = strat(idcs)

function reset!(
    pivstrat::Union{Leja2Functor,FillDistanceFunctor},
    ::AbstractVector{<:Integer},
    idcs::AbstractVector{<:Integer},
)
    return reset!(pivstrat, idcs)
end

function (pivstrat::Union{Leja2Functor,FillDistanceFunctor})(npivot::Int)
    nextidx = npivot == 1 ? pivstrat() : _nextgeometric!(pivstrat)
    return pivstrat.idcs[nextidx]
end

# Local index of the next pivot; the residual does not enter.
function _nextgeometric!(pivstrat::FillDistanceFunctor{D,F}) where {D,F}
    nactive = pivstrat.nactive
    pos = pivstrat.pivoting.pos
    all(iszero, view(pivstrat.h, 1:nactive)) && (return pivstrat())
    nextidx = argmax(view(pivstrat.h, 1:nactive))
    maxval = pivstrat.h[nextidx]

    for k in 1:nactive
        iszero(pivstrat.h[k]) && continue
        newfd = zero(F)
        for ind in 1:nactive
            d = norm(pos[pivstrat.idcs[k]] - pos[pivstrat.idcs[ind]])
            if pivstrat.h[ind] > d
                newfd < d && (newfd = d)
            else
                newfd < pivstrat.h[ind] && (newfd = pivstrat.h[ind])
            end
        end
        if newfd <= maxval
            nextidx = k
            maxval = newfd
        end
    end

    leja2!(pivstrat, pivstrat.idcs[nextidx], nactive)

    return nextidx
end
