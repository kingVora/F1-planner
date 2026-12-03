"""Deterministic budget engine: picks a hotel tier, works out the daily allowance,
classifies the trip and splits the daily spending money. No network, no LLM.

Contract: gp_trip/budget_models.py. Spec: tests/test_budget.py.
Run the spec with:  uv run pytest tests/test_budget.py -q

Rules (from v0 tasks.yaml, with the gaps pinned down by the tests).
Each function's docstring names the rule it implements.
1. Every Money must be in total_budget's currency (case-insensitive), else
   raise ToolInputError. nights > days also raises ToolInputError.
2. For each tier, in order: hotel_total = nightly_rate * nights,
   fixed_costs = flight + ticket + hotel_total, ratio = fixed_costs / total.
   A tier fits if ratio <= MAX_FIXED_COST_RATIO. Report an evaluation for every tier.
3. Choose the first tier that fits. If none fits, choose the tier with the
   lowest fixed costs (robust even if tiers arrive out of order) and set
   no_tier_fits.
4. remaining = total - fixed_costs(chosen); daily_allowance = remaining / days.
5. Classify by ratio:        > 0.80 CRITICAL | >= 0.60 BUDGET | >= 0.40 COMFORTABLE | else LUXURY
   Classify by daily spend (d = daily_allowance / avg_daily_spend):
                             < 0.5 CRITICAL  | <= 1.0 BUDGET  | <= 2.0 COMFORTABLE  | else LUXURY
   (Boundaries follow v0's wording; where v0's bands overlapped, the stricter
   label wins. See the comment above the rule 5 thresholds.)
   Final = the more conservative of the two (ratio only if no avg given).
   no_tier_fits or over_budget forces CRITICAL.
6. allocation = ALLOCATION_SPLITS[final] applied to max(daily_allowance, 0).
7. Money is rounded to the cent as soon as it is calculated, and every
   decision uses those cent amounts, so what the user sees always matches
   what was decided. Ratios are never rounded.
8. warnings: avg_daily_spend missing; tiers not in descending nightly_rate
   order; no tier fits; over budget.
"""

from gp_trip.budget_models import (
    ALLOCATION_SPLITS,
    CLASSIFICATION_ORDER,
    MAX_FIXED_COST_RATIO,
    Allocation,
    BudgetInput,
    BudgetPlan,
    Classification,
    TierEvaluation,
)
from gp_trip.errors import ToolInputError
from gp_trip.validate import currency_code


def _to_cents(amount: float) -> float:
    """Rule 7: round a money amount to the cent.

    Real money can't be finer than a cent, so we never decide anything on a
    fraction of one (e.g. fixed costs of 1000.004 against a budget of 1000 are
    1000.00, which is NOT over budget).
    """
    return round(amount, 2)


def _validate(inp: BudgetInput) -> str:
    """Rule 1: reject inputs the maths can't safely handle. Returns the budget currency."""
    currency = currency_code(inp.total_budget.currency)

    # Every amount, labelled so the error says exactly which one is wrong.
    amounts = []
    amounts.append(("flight_cost", inp.flight_cost))
    amounts.append(("ticket_cost", inp.ticket_cost))
    for tier in inp.tiers:
        amounts.append((f"nightly rate of hotel tier '{tier.name}'", tier.nightly_rate))
    if inp.avg_daily_spend is not None:
        amounts.append(("avg_daily_spend", inp.avg_daily_spend))

    for label, money in amounts:
        if currency_code(money.currency) != currency:
            raise ToolInputError(
                f"Currency mismatch: {label} is in {money.currency.upper()} but the budget is in "
                f"{currency}. Convert it with get_fx_rate first."
            )

    # The maths divides by these, in cents (rule 7). Check the cent values, so
    # e.g. 0.004 (which rounds to 0.00) is rejected here instead of crashing later.
    if _to_cents(inp.total_budget.amount) <= 0:
        raise ToolInputError("total_budget must be at least 0.01")
    if inp.avg_daily_spend is not None and _to_cents(inp.avg_daily_spend.amount) <= 0:
        # Rule 5 divides by this; omit it instead of passing 0.
        raise ToolInputError("avg_daily_spend must be at least 0.01 (or left out)")
    if inp.nights > inp.days:
        raise ToolInputError(f"nights ({inp.nights}) cannot exceed days ({inp.days})")

    return currency


def _evaluate_tiers(inp: BudgetInput, total: float) -> list[TierEvaluation]:
    """Rule 2: work out fixed costs for every tier and whether it passes the 70% rule.

    `total` is the budget in cents. Money is in cents (rule 7); the ratio is left unrounded.
    """
    evaluations = []
    for tier in inp.tiers:
        hotel_total = _to_cents(tier.nightly_rate.amount * inp.nights)
        fixed_costs = _to_cents(inp.flight_cost.amount + inp.ticket_cost.amount + hotel_total)
        ratio = fixed_costs / total
        evaluations.append(
            TierEvaluation(
                name=tier.name,
                nightly_rate=_to_cents(tier.nightly_rate.amount),
                hotel_total=hotel_total,
                fixed_costs=fixed_costs,
                fixed_cost_ratio=ratio,
                fits=ratio <= MAX_FIXED_COST_RATIO,
            )
        )
    return evaluations


def _choose_tier(evaluations: list[TierEvaluation]) -> tuple[TierEvaluation, bool]:
    """Rule 3: first tier that fits; if none does, fall back to the cheapest one.

    Returns (chosen_evaluation, no_tier_fits).
    """
    for evaluation in evaluations:
        if evaluation.fits:
            return evaluation, False

    # Nothing fits. Still give the user somewhere to sleep: pick the tier with
    # the lowest fixed costs. We look at the actual numbers instead of trusting
    # the input order, so a wrongly ordered tier list can't make us pick a
    # pricier hotel than necessary.
    cheapest = evaluations[0]
    for evaluation in evaluations:
        # Strict "<": on a tie, the earlier (higher-tier) option is kept.
        if evaluation.fixed_costs < cheapest.fixed_costs:
            cheapest = evaluation
    return cheapest, True


def _daily_allowance(inp: BudgetInput, chosen: TierEvaluation, total: float) -> tuple[float, float, bool]:
    """Rule 4: what's left after fixed costs, spread over the trip.

    Returns (remaining, daily_allowance, over_budget). Both amounts are negative
    when fixed costs exceed the budget; we report that honestly instead of hiding it.
    """
    # Both sides are already in cents; rounding again removes float noise
    # such as 0.1 + 0.2 = 0.30000000000000004.
    remaining = _to_cents(total - chosen.fixed_costs)
    # In cents too, so classification and allocation use exactly the amount the user sees.
    daily_allowance = _to_cents(remaining / inp.days)
    over_budget = remaining < 0
    return remaining, daily_allowance, over_budget


# Rule 5 thresholds. Boundary rule:
#   - Follow v0's wording literally where it is unambiguous:
#     v0 said "CRITICAL: > 80%", so exactly 80% is BUDGET, not CRITICAL;
#     v0 said "CRITICAL: < 50% of avg spend", so exactly 50% is BUDGET.
#   - Where v0's bands overlapped, the stricter label wins:
#     60% was in both "60-80" and "40-60", so exactly 60% is BUDGET;
#     100% of avg spend was in both "50-100" and "100-200", so it is BUDGET.
RATIO_CRITICAL_ABOVE = 0.80     # fixed costs > 80% of budget
RATIO_BUDGET_FROM = 0.60        # 60% up to 80%
RATIO_COMFORTABLE_FROM = 0.40   # 40% up to 60%

SPEND_CRITICAL_BELOW = 0.5      # daily allowance < 50% of a typical tourist's spend
SPEND_BUDGET_UP_TO = 1.0        # 50% up to 100%
SPEND_COMFORTABLE_UP_TO = 2.0   # 100% up to 200%


def _classify_by_ratio(fixed_cost_ratio: float) -> Classification:
    """Rule 5, factor A: how much of the budget the fixed costs eat."""
    if fixed_cost_ratio > RATIO_CRITICAL_ABOVE:
        return "CRITICAL"
    if fixed_cost_ratio >= RATIO_BUDGET_FROM:
        return "BUDGET"
    if fixed_cost_ratio >= RATIO_COMFORTABLE_FROM:
        return "COMFORTABLE"
    return "LUXURY"


def _classify_by_daily_spend(daily_allowance: float, avg_daily_spend: float) -> Classification:
    """Rule 5, factor B: is the daily allowance enough for this destination?"""
    spend_ratio = daily_allowance / avg_daily_spend
    if spend_ratio < SPEND_CRITICAL_BELOW:
        return "CRITICAL"
    if spend_ratio <= SPEND_BUDGET_UP_TO:
        return "BUDGET"
    if spend_ratio <= SPEND_COMFORTABLE_UP_TO:
        return "COMFORTABLE"
    return "LUXURY"


def _final_classification(
    by_ratio: Classification,
    by_daily_spend: Classification | None,
    no_tier_fits: bool,
    over_budget: bool,
) -> Classification:
    """Rule 5: combine both factors, then apply the overrides."""
    if by_daily_spend is None:
        # No destination spend data: the ratio alone decides.
        final = by_ratio
    else:
        # Both factors available: keep the stricter label. CLASSIFICATION_ORDER
        # runs strictest first (CRITICAL, BUDGET, ...), so a lower index is stricter.
        final = min(by_ratio, by_daily_spend, key=CLASSIFICATION_ORDER.index)

    if no_tier_fits or over_budget:
        return "CRITICAL"

    return final


def _allocate(daily_allowance: float, classification: Classification) -> Allocation:
    """Rule 6: split the daily allowance into categories using the classification's split."""
    amount_to_split = max(daily_allowance, 0.0)  # over budget -> nothing to split, never negative

    split = ALLOCATION_SPLITS[classification]
    per_category = {}
    for category, share in split.items():
        per_category[category] = _to_cents(amount_to_split * share)

    return Allocation(**per_category)


def _warnings(
    inp: BudgetInput,
    chosen: TierEvaluation,
    no_tier_fits: bool,
    over_budget: bool,
    remaining: float,
    currency: str,
) -> list[str]:
    """Rule 8: things the briefing must tell the user."""
    warnings = []

    if inp.avg_daily_spend is None:
        warnings.append(
            "No average daily spend for the destination was given; "
            "classification is based on the fixed-cost ratio only."
        )

    # Tiers should arrive most to least expensive. Flag any tier that costs
    # more per night than the one before it.
    previous_rate = None
    for tier in inp.tiers:
        current_rate = tier.nightly_rate.amount
        if previous_rate is not None and current_rate > previous_rate:
            warnings.append(
                "Hotel tiers are not in descending price order "
                f"('{tier.name}' costs more per night than the tier before it)."
            )
            break  # one warning is enough
        previous_rate = current_rate

    if no_tier_fits:
        warnings.append(
            f"No hotel tier keeps fixed costs within {MAX_FIXED_COST_RATIO:.0%} of the budget; "
            f"the cheapest tier ('{chosen.name}') was chosen anyway."
        )

    if over_budget:
        shortfall = -remaining
        warnings.append(
            f"Fixed costs exceed the total budget by {shortfall:,.2f} {currency}: the trip is over budget."
        )

    return warnings


def plan_budget(inp: BudgetInput) -> BudgetPlan:
    # Rule 1
    currency = _validate(inp)
    total = _to_cents(inp.total_budget.amount)  # the budget in cents, used everywhere below

    # Rules 2-3
    evaluations = _evaluate_tiers(inp, total)
    chosen, no_tier_fits = _choose_tier(evaluations)

    # Rule 4
    remaining, daily_allowance, over_budget = _daily_allowance(inp, chosen, total)

    # Rule 5
    by_ratio = _classify_by_ratio(chosen.fixed_cost_ratio)
    if inp.avg_daily_spend is None:
        by_daily_spend = None
    else:
        avg_daily_spend = _to_cents(inp.avg_daily_spend.amount)
        by_daily_spend = _classify_by_daily_spend(daily_allowance, avg_daily_spend)
    classification = _final_classification(by_ratio, by_daily_spend, no_tier_fits, over_budget)

    # Rule 6
    allocation = _allocate(daily_allowance, classification)

    # Rule 8
    warnings = _warnings(inp, chosen, no_tier_fits, over_budget, remaining, currency)

    return BudgetPlan(
        currency=currency,
        total_budget=total,
        tier_evaluations=evaluations,
        chosen_tier=chosen.name,
        no_tier_fits=no_tier_fits,
        fixed_costs=chosen.fixed_costs,
        fixed_cost_ratio=chosen.fixed_cost_ratio,
        remaining=remaining,
        daily_allowance=daily_allowance,
        over_budget=over_budget,
        classification=classification,
        classification_by_ratio=by_ratio,
        classification_by_daily_spend=by_daily_spend,
        allocation=allocation,
        warnings=warnings,
    )
