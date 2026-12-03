"""Spec for gp_trip.budget.plan_budget."""

import pytest
from pydantic import ValidationError

from gp_trip.budget import plan_budget
from gp_trip.budget_models import ALLOCATION_SPLITS, BudgetInput
from gp_trip.errors import ToolInputError


def usd(amount: float, currency: str = "USD") -> dict:
    return {"amount": amount, "currency": currency}


def make(
    total=3000, days=5, nights=4, flight=400, ticket=500,
    tiers=(("Trackside", 600), ("Hub", 250), ("Value", 80)),
    avg=None, currency="USD",
) -> BudgetInput:
    return BudgetInput(
        total_budget=usd(total, currency),
        days=days,
        nights=nights,
        flight_cost=usd(flight, currency),
        ticket_cost=usd(ticket, currency),
        tiers=[{"name": n, "nightly_rate": usd(r, currency)} for n, r in tiers],
        avg_daily_spend=usd(avg, currency) if avg is not None else None,
    )


def approx(x):
    return pytest.approx(x, abs=0.01)


# ---------- tier evaluation (70% rule) ----------

def test_first_fitting_tier_is_chosen_and_every_tier_is_evaluated():
    plan = plan_budget(make())
    # Trackside: 400 + 500 + 600*4 = 3300 -> 110%   (doesn't fit)
    # Hub:       400 + 500 + 250*4 = 1900 -> 63.33% (fits, chosen)
    # Value:     400 + 500 +  80*4 = 1220 -> 40.67% (fits, not chosen)
    assert plan.chosen_tier == "Hub" and not plan.no_tier_fits
    assert [t.name for t in plan.tier_evaluations] == ["Trackside", "Hub", "Value"]
    assert [t.fits for t in plan.tier_evaluations] == [False, True, True]
    assert [t.hotel_total for t in plan.tier_evaluations] == [approx(2400), approx(1000), approx(320)]
    assert [t.fixed_costs for t in plan.tier_evaluations] == [approx(3300), approx(1900), approx(1220)]
    assert plan.tier_evaluations[1].fixed_cost_ratio == pytest.approx(0.6333, abs=1e-4)
    assert plan.fixed_costs == approx(1900)
    assert plan.remaining == approx(1100)
    assert plan.daily_allowance == approx(220)
    assert plan.currency == "USD" and plan.total_budget == approx(3000)


def test_exactly_70_percent_fits():
    # 400 + 500 + 125*4 = 1400 = exactly 70% of 2000. 125.01/night is just over.
    plan = plan_budget(make(total=2000, tiers=(("Just over", 125.01), ("Exactly 70", 125))))
    assert [t.fits for t in plan.tier_evaluations] == [False, True]
    assert plan.chosen_tier == "Exactly 70"
    assert plan.fixed_cost_ratio == pytest.approx(0.70)


def test_no_tier_fits_falls_back_to_cheapest_and_is_critical():
    # Value: 400 + 500 + 20*4 = 980 -> 98% of 1000
    plan = plan_budget(make(total=1000, tiers=(("Trackside", 100), ("Hub", 50), ("Value", 20))))
    assert plan.no_tier_fits and plan.chosen_tier == "Value"
    assert plan.classification == "CRITICAL"
    assert plan.remaining == approx(20) and plan.daily_allowance == approx(4)
    assert not plan.over_budget
    assert any("tier" in w.lower() for w in plan.warnings)


def test_fallback_picks_cheapest_even_when_tiers_are_out_of_order():
    # Value and Hub swapped. Nothing fits; the cheapest (Value, 980) must win, not the last (Hub, 1100).
    plan = plan_budget(make(total=1000, tiers=(("Trackside", 100), ("Value", 20), ("Hub", 50))))
    assert plan.no_tier_fits
    assert plan.chosen_tier == "Value"
    assert plan.fixed_costs == approx(980)
    assert any("order" in w.lower() for w in plan.warnings)


def test_ticket_is_never_downgraded():
    # The ticket cost passes through untouched even when it breaks the budget.
    plan = plan_budget(make(total=1000, ticket=900, tiers=(("Value", 0),)))
    assert plan.tier_evaluations[0].fixed_costs == approx(400 + 900)


def test_over_budget():
    # 600 + 500 + 50*4 = 1300 > 1000
    plan = plan_budget(make(total=1000, flight=600, tiers=(("Value", 50),)))
    assert plan.over_budget and plan.no_tier_fits
    assert plan.remaining == approx(-300) and plan.daily_allowance == approx(-60)
    assert plan.classification == "CRITICAL"
    a = plan.allocation
    assert (a.food, a.transport, a.contingency, a.experiences, a.discretionary) == (0, 0, 0, 0, 0)
    assert any("over budget" in w.lower() for w in plan.warnings)


def test_fraction_of_a_cent_over_is_not_over_budget():
    # Fixed costs 1000.004 are 1000.00 in real money: exactly on budget, not over.
    # The decision must match what the user sees.
    plan = plan_budget(make(total=1000, days=1, nights=0, flight=1000.004, ticket=0, tiers=(("Only", 0),)))
    assert plan.fixed_costs == 1000.0
    assert plan.remaining == 0.0
    assert not plan.over_budget


def test_one_cent_over_is_over_budget():
    plan = plan_budget(make(total=1000, days=1, nights=0, flight=1000.01, ticket=0, tiers=(("Only", 0),)))
    assert plan.over_budget
    assert plan.remaining == -0.01
    assert any("0.01 USD" in w for w in plan.warnings)


def test_over_budget_shortfall_is_formatted():
    plan = plan_budget(make(total=1000, days=5, nights=4, flight=1734.5, ticket=500, tiers=(("Value", 0),)))
    assert any("1,234.50 USD" in w for w in plan.warnings)


def test_zero_nights_day_trip():
    plan = plan_budget(make(days=1, nights=0, total=2000))
    assert all(t.hotel_total == 0 for t in plan.tier_evaluations)
    assert plan.chosen_tier == "Trackside"


# ---------- classification ----------

def ratio_only(fixed: float) -> BudgetInput:
    """Total 1000, all fixed cost in the flight, so ratio = fixed / 1000."""
    return make(total=1000, days=10, nights=0, flight=fixed, ticket=0, tiers=(("Only", 0),))


@pytest.mark.parametrize(
    "fixed, expected",
    [
        (700, "BUDGET"),        # 70%: fits, inside the 60-80 band
        (600, "BUDGET"),        # 60% boundary: conservative side
        (599.9, "COMFORTABLE"),
        (400, "COMFORTABLE"),   # 40% boundary: conservative side
        (399.9, "LUXURY"),
        (0, "LUXURY"),
    ],
)
def test_classification_by_ratio_boundaries(fixed, expected):
    plan = plan_budget(ratio_only(fixed))
    assert plan.classification_by_ratio == expected
    assert plan.classification == expected  # no avg given -> ratio alone decides
    assert plan.classification_by_daily_spend is None


def test_ratio_just_under_60_percent_is_comfortable():
    # 59996 / 100000 = 0.59996: just under the 60% boundary, so not BUDGET.
    plan = plan_budget(make(total=100000, days=10, nights=0, flight=59996, ticket=0, tiers=(("Only", 0),)))
    assert plan.classification_by_ratio == "COMFORTABLE"


def test_ratio_between_70_and_80_is_critical_because_no_tier_fits():
    # The v0 bands call 60-80% BUDGET, but above 70% no tier fits, which forces CRITICAL.
    plan = plan_budget(ratio_only(750))
    assert plan.classification_by_ratio == "BUDGET"
    assert plan.classification == "CRITICAL"


@pytest.mark.parametrize(
    "avg, expected",
    [
        (201, "CRITICAL"),      # daily 100 / 201 = 49.75%
        (200, "BUDGET"),        # exactly 50%
        (100, "BUDGET"),        # exactly 100%: conservative side
        (99.99, "COMFORTABLE"),
        (50, "COMFORTABLE"),    # exactly 200%: conservative side
        (49.99, "LUXURY"),
    ],
)
def test_classification_by_daily_spend_boundaries(avg, expected):
    # Fixed costs 0 -> ratio says LUXURY, so the daily-spend factor decides.
    plan = plan_budget(make(total=1000, days=10, nights=0, flight=0, ticket=0, tiers=(("Only", 0),), avg=avg))
    assert plan.daily_allowance == approx(100)
    assert plan.classification_by_daily_spend == expected
    assert plan.classification == expected


def test_daily_spend_classified_on_the_cent_amount_shown():
    # Remaining 1000 over 3 days = 333.33 per day (shown), against an average of 333.33:
    # exactly 100%, which is BUDGET. Deciding on 333.333... would wrongly give COMFORTABLE.
    plan = plan_budget(make(total=3000, days=3, nights=0, flight=1000, ticket=1000, tiers=(("Only", 0),), avg=333.33))
    assert plan.daily_allowance == 333.33
    assert plan.classification_by_daily_spend == "BUDGET"


def test_more_conservative_factor_wins():
    plan = plan_budget(make(avg=200))  # ratio 63% -> BUDGET; daily 220/200 = 110% -> COMFORTABLE
    assert plan.classification_by_ratio == "BUDGET"
    assert plan.classification_by_daily_spend == "COMFORTABLE"
    assert plan.classification == "BUDGET"


def test_luxury_needs_both_factors():
    base = dict(total=20000, flight=1000, ticket=1000, tiers=(("Trackside", 500),))  # ratio 20%, daily 3200
    assert plan_budget(make(**base, avg=1000)).classification == "LUXURY"      # 320%
    assert plan_budget(make(**base, avg=2000)).classification == "COMFORTABLE"  # 160%


def test_missing_avg_daily_spend_is_warned():
    plan = plan_budget(make())
    assert any("daily spend" in w.lower() for w in plan.warnings)
    assert not any("daily spend" in w.lower() for w in plan_budget(make(avg=200)).warnings)


# ---------- allocation ----------

def test_allocation_uses_split_for_final_classification():
    plan = plan_budget(make(avg=200))  # BUDGET, daily 220
    a = plan.allocation
    assert (a.food, a.transport, a.contingency, a.experiences, a.discretionary) == (
        approx(66), approx(44), approx(44), approx(33), approx(33)
    )


def test_luxury_allocation():
    plan = plan_budget(make(total=20000, flight=1000, ticket=1000, tiers=(("Trackside", 500),), avg=1000))
    a = plan.allocation  # daily 3200
    assert (a.food, a.transport, a.contingency, a.experiences, a.discretionary) == (
        approx(640), approx(320), approx(480), approx(1120), approx(640)
    )


@pytest.mark.parametrize("avg", [None, 30, 150, 300, 1000])
def test_allocation_sums_to_daily_allowance(avg):
    plan = plan_budget(make(total=5000, avg=avg))
    a = plan.allocation
    total = a.food + a.transport + a.contingency + a.experiences + a.discretionary
    assert total == pytest.approx(plan.daily_allowance, abs=0.05)


def test_splits_table_is_sane():
    for name, split in ALLOCATION_SPLITS.items():
        assert sum(split.values()) == pytest.approx(1.0), name


# ---------- warnings ----------

def test_tiers_out_of_price_order_is_warned():
    plan = plan_budget(make(tiers=(("Trackside", 100), ("Hub", 250))))
    assert any("order" in w.lower() for w in plan.warnings)
    assert not any("order" in w.lower() for w in plan_budget(make()).warnings)


# ---------- validation ----------

def test_currency_mismatch_is_rejected():
    inp = make()
    inp.flight_cost.currency = "EUR"
    with pytest.raises(ToolInputError, match="(?i)currency"):
        plan_budget(inp)


def test_tier_currency_mismatch_is_rejected():
    inp = make()
    inp.tiers[1].nightly_rate.currency = "SGD"
    with pytest.raises(ToolInputError, match="(?i)currency"):
        plan_budget(inp)


def test_avg_daily_spend_currency_mismatch_is_rejected():
    inp = make(avg=200)
    inp.avg_daily_spend.currency = "INR"
    with pytest.raises(ToolInputError, match="(?i)currency"):
        plan_budget(inp)


def test_currency_codes_are_case_insensitive():
    inp = make()
    inp.ticket_cost.currency = "usd"
    assert plan_budget(inp).currency == "USD"


def test_zero_avg_daily_spend_is_rejected():
    with pytest.raises(ToolInputError, match="avg_daily_spend"):
        plan_budget(make(avg=0))


@pytest.mark.parametrize("kwargs", [{"total": 0.004}, {"avg": 0.004}])
def test_amounts_that_round_to_zero_cents_are_rejected(kwargs):
    # 0.004 passes a plain "> 0" check but is 0.00 in cents; the maths divides by it.
    with pytest.raises(ToolInputError, match="at least 0.01"):
        plan_budget(make(**kwargs))


def test_more_nights_than_days_is_rejected():
    with pytest.raises(ToolInputError, match="(?i)nights"):
        plan_budget(make(days=3, nights=4))


@pytest.mark.parametrize(
    "kwargs",
    [{"days": 0}, {"nights": -1}, {"flight": -1}, {"tiers": ()}],
)
def test_schema_level_rejection(kwargs):
    with pytest.raises(ValidationError):
        make(**kwargs)


def test_zero_total_budget_is_rejected():
    with pytest.raises((ValidationError, ToolInputError)):
        plan_budget(make(total=0))
