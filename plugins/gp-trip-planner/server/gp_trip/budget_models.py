"""Input/output contract for the budget engine (gp_trip.budget.plan_budget).

These models are the tool's schema: Claude reads the field descriptions.
The logic lives in budget.py.
"""

from typing import Literal

from pydantic import BaseModel, Field

Classification = Literal["CRITICAL", "BUDGET", "COMFORTABLE", "LUXURY"]

# Most conservative first. "More conservative of two labels" = lower index wins.
CLASSIFICATION_ORDER: tuple[Classification, ...] = ("CRITICAL", "BUDGET", "COMFORTABLE", "LUXURY")

# Fixed costs may use at most this share of the total budget (v0 "70% rule").
MAX_FIXED_COST_RATIO = 0.70

# Share of the daily allowance per category, by classification (from v0 tasks.yaml).
ALLOCATION_SPLITS: dict[Classification, dict[str, float]] = {
    "CRITICAL":    {"food": 0.40, "transport": 0.25, "contingency": 0.20, "experiences": 0.10, "discretionary": 0.05},
    "BUDGET":      {"food": 0.30, "transport": 0.20, "contingency": 0.20, "experiences": 0.15, "discretionary": 0.15},
    "COMFORTABLE": {"food": 0.25, "transport": 0.15, "contingency": 0.15, "experiences": 0.25, "discretionary": 0.20},
    "LUXURY":      {"food": 0.20, "transport": 0.10, "contingency": 0.15, "experiences": 0.35, "discretionary": 0.20},
}


# ---------- input ----------

class Money(BaseModel):
    amount: float = Field(ge=0)
    currency: str = Field(description="ISO 4217 code. Must match the budget currency; convert with get_fx_rate first.")


class HotelTier(BaseModel):
    name: str = Field(description="e.g. 'Trackside', 'Hub', 'Value'")
    nightly_rate: Money


class BudgetInput(BaseModel):
    total_budget: Money = Field(description="Whole-trip budget: flights, hotel, tickets, daily spending")
    days: int = Field(ge=1, description="Trip length in days (daily allowance is spread over these)")
    nights: int = Field(ge=0, description="Hotel nights; at most `days`")
    flight_cost: Money = Field(description="Round-trip flight price")
    ticket_cost: Money = Field(description="Race ticket price. Never downgraded to make the budget fit.")
    tiers: list[HotelTier] = Field(
        min_length=1,
        description="Hotel tiers ordered most to least expensive. The first that fits is chosen; if none fits, the cheapest is chosen anyway.",
    )
    avg_daily_spend: Money | None = Field(
        default=None,
        description="Average daily tourist spend in the destination (from a cited source). Optional.",
    )


# ---------- output ----------

class TierEvaluation(BaseModel):
    name: str
    nightly_rate: float
    hotel_total: float = Field(description="nightly_rate x nights")
    fixed_costs: float = Field(description="flight + ticket + hotel_total")
    fixed_cost_ratio: float = Field(description="fixed_costs / total_budget, as a fraction (0.7 = 70%)")
    fits: bool = Field(description="fixed_cost_ratio <= MAX_FIXED_COST_RATIO (0.70)")


class Allocation(BaseModel):
    """Per-day amounts. They sum to the daily allowance (within a cent), or to 0 when over budget."""

    food: float
    transport: float
    contingency: float
    experiences: float
    discretionary: float


class BudgetPlan(BaseModel):
    currency: str
    total_budget: float
    tier_evaluations: list[TierEvaluation] = Field(description="One evaluation per input tier, in input order")
    chosen_tier: str
    no_tier_fits: bool = Field(description="No tier met the 70% rule; the cheapest tier was chosen anyway")
    fixed_costs: float
    fixed_cost_ratio: float
    remaining: float = Field(description="total_budget - fixed_costs; negative when over budget")
    daily_allowance: float = Field(description="remaining / days; negative when over budget")
    over_budget: bool
    classification: Classification
    classification_by_ratio: Classification
    classification_by_daily_spend: Classification | None = Field(
        description="Null when avg_daily_spend wasn't given"
    )
    allocation: Allocation
    warnings: list[str] = Field(description="Things the briefing must mention")
