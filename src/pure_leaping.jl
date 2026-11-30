"""
    PureLeaping()

Request that all jumps in a [`JumpProblem`](@ref) are handled by the leaping algorithm
passed to `solve`, instead of being converted into callback-based SSA aggregators during
problem construction.

## Returns

  - A stateless aggregator marker for `JumpProblem(prob, PureLeaping(), jumps; kwargs...)`.

## Notes

  - `PureLeaping` is currently intended for tau-leaping algorithms such as
    [`SimpleTauLeaping`](@ref) and [`SimpleExplicitTauLeaping`](@ref).
  - Spatial jump problems are not supported by the `PureLeaping` construction path.

## Examples

```julia
using JumpProcesses, DiffEqBase

rate!(out, u, p, t) = (out[1] = 0.2 * u[1])
affect!(du, u, p, t, counts, mark) = (du[1] = -counts[1])
rj = RegularJump(rate!, affect!, 1)

prob = DiscreteProblem([10], (0.0, 1.0))
jprob = JumpProblem(prob, PureLeaping(), rj)
sol = solve(jprob, SimpleTauLeaping(); dt = 0.1)
```
"""
struct PureLeaping{R} <: AbstractAggregatorAlgorithm
    aggregate_rate::R
end
PureLeaping(; aggregate_rate = nothing) = PureLeaping(aggregate_rate)

# Special dispatch for PureLeaping aggregator - bypasses all aggregation
function JumpProblem(prob, aggregator::PureLeaping, jumps::JumpSet;
        save_positions = prob isa SciMLBase.AbstractDiscreteProblem ?
                         (false, true) : (true, true),
        spatial_system = nothing, hopping_constants = nothing,
        callback = nothing, tstops = nothing, kwargs...)
    if haskey(kwargs, :rng)
        throw(ArgumentError("`rng` is no longer a keyword argument for `JumpProblem`. Pass `rng` to `solve` or `init` instead, e.g. `solve(jprob, SSAStepper(); rng = my_rng)`."))
    end
    if haskey(kwargs, :scale_rates)
        throw(ArgumentError("`scale_rates` is no longer a keyword argument for `JumpProblem`. Set `scale_rates` on the `MassActionJump` directly instead."))
    end
    if haskey(kwargs, :useiszero)
        throw(ArgumentError("`useiszero` is no longer a keyword argument for `JumpProblem`. Set `useiszero` on the `MassActionJump` directly instead."))
    end
    haskey(kwargs, :alias_jump) && throw(ArgumentError(ALIAS_JUMP_REMOVED_MSG))
    check_no_wrapped_callbacks(prob)

    # Validate no spatial systems (not currently supported)
    (spatial_system !== nothing || hopping_constants !== nothing) &&
        error("PureLeaping does not currently support spatial problems.")

    # keep the original MAJ (including {Nothing} parameterized MAJs);
    # fill_scaled_rates! in the tau-leaping solver handles rate setup
    maj = jumps.massaction_jump

    # For PureLeaping, all jumps are handled by the tau-leaping solver
    # No discrete jump aggregation or variable rate callbacks are created
    disc_agg = nothing
    jump_cbs = CallbackSet()

    # Store all jump types for access by tau-leaping solver
    crjs = jumps.constant_jumps
    vrjs = jumps.variable_jumps
    check_aggregate_rate(aggregator, prob, maj, crjs, jumps.regular_jump)

    iip = isinplace_jump(prob, jumps.regular_jump)
    solkwargs = tstops === nothing ? make_kwarg(; callback) : make_kwarg(; callback, tstops)

    JumpProblem{iip, typeof(prob), typeof(aggregator), typeof(jump_cbs),
        typeof(disc_agg), typeof(crjs), typeof(vrjs), typeof(jumps.regular_jump),
        typeof(maj), typeof(solkwargs)}(prob, aggregator, disc_agg,
        jump_cbs, crjs, vrjs, jumps.regular_jump, maj, solkwargs)
end

struct LeapingRates{M, R, C}
    maj::M
    maj_rates::R
    crj_rates::C
end

function LeapingRates(maj, crjs, u, p, t)
    maj_rates = Vector{typeof(t)}(undef, get_num_majumps(maj))
    fill_scaled_rates!(maj_rates, maj, p)
    crj_rates, _ = get_jump_info_fwrappers(u, p, t, crjs)
    LeapingRates(maj, maj_rates, crj_rates)
end

function (r::LeapingRates)(out, u, p, t)
    num_majumps = get_num_majumps(r.maj)
    for j in eachindex(out)
        out[j] = calculate_jump_rate(
            r.maj, num_majumps, r.crj_rates, u, p, t, j, r.maj_rates)
    end
    nothing
end

struct LeapingChange{S}
    net_stochs::S
end

LeapingChange(maj, crjs) = LeapingChange(get_net_stochs(maj, crjs))

function (c::LeapingChange)(du, u, p, t, counts, mark)
    fill!(du, zero(eltype(du)))
    for (j, net_stoch) in enumerate(c.net_stochs)
        for (spec, change) in net_stoch
            du[spec] += change * counts[j]
        end
    end
    nothing
end

function RegularJump(jump_prob::JumpProblem)
    prob = jump_prob.prob
    maj = jump_prob.massaction_jump
    crjs = jump_prob.constant_jumps
    u, p, t = prob.u0, prob.p, prob.tspan[1]
    change = LeapingChange(maj, crjs)
    RegularJump{true}(leaping_rate(jump_prob.aggregator, maj, crjs, u, p, t), change,
        length(change.net_stochs))
end

leaping_rate(::PureLeaping{Nothing}, maj, crjs, u, p, t) = LeapingRates(maj, crjs, u, p, t)
leaping_rate(agg::PureLeaping, maj, crjs, u, p, t) = agg.aggregate_rate
leaping_rate(agg, maj, crjs, u, p, t) = LeapingRates(maj, crjs, u, p, t)

leaping_jump(rj::RegularJump, jump_prob) = rj
leaping_jump(::Nothing, jump_prob) = RegularJump(jump_prob)

check_aggregate_rate(::PureLeaping{Nothing}, prob, maj, crjs, rj) = nothing

function check_aggregate_rate(agg::PureLeaping, prob, maj, crjs, rj)
    rj === nothing ||
        error("A PureLeaping aggregate_rate can't be combined with a RegularJump.")
    num_jumps = get_num_majumps(maj) + length(something(crjs, ()))
    num_jumps > 0 ||
        error("A PureLeaping aggregate_rate requires MassActionJumps or \
        ConstantRateJumps giving the stoichiometry of each jump.")
    u, p, t = prob.u0, prob.p, prob.tspan[1]
    jump_rates = zeros(typeof(t), num_jumps)
    LeapingRates(maj, crjs, u, p, t)(jump_rates, u, p, t)
    aggregate_rates = zeros(typeof(t), num_jumps)
    agg.aggregate_rate(aggregate_rates, u, p, t)
    mismatched = findall(.!isapprox.(aggregate_rates, jump_rates))
    isempty(mismatched) ||
        error("aggregate_rate disagrees with the rates of jumps $mismatched at the \
        initial state. aggregate_rate must list the MassActionJump reactions first, \
        then the ConstantRateJumps, in JumpSet order.")
    nothing
end
