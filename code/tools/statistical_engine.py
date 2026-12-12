"""Tool C: compare_variants & statistical uncertainty utilities."""

from __future__ import annotations

import math
from typing import Literal, Optional

import numpy as np
from pydantic import BaseModel, Field
from scipy.stats import norm

from agent.schemas import SecondaryOperator


class VariantInput(BaseModel):
    label: str
    spend_usd: float = Field(ge=0)
    qualifying_outcomes: Optional[int] = Field(default=None, ge=0)
    clicks: Optional[int] = Field(default=None, ge=0)
    impressions: Optional[int] = Field(default=None, ge=0)
    secondary_numerator: Optional[int] = Field(default=None, ge=0)
    secondary_denominator: Optional[int] = Field(default=None, ge=0)


class ConfidenceInterval(BaseModel):
    lower: float
    upper: float
    level: float = 0.95


class VariantComparisonResult(BaseModel):
    metric: str
    variant_a: str
    variant_b: str
    sample_sizes: dict[str, int]
    observed_performance: dict[str, Optional[float]]
    effect_size_abs: Optional[float] = None
    effect_size_rel_pct: Optional[float] = None
    ci_a: Optional[ConfidenceInterval] = None
    ci_b: Optional[ConfidenceInterval] = None
    p_value: Optional[float] = None
    bayesian_prob_b_better: Optional[float] = None
    evidence_sufficiency: Literal["sufficient", "moderate", "insufficient"]
    uncertainty_warnings: list[str] = Field(default_factory=list)


class BlendedGuardrailResult(BaseModel):
    projected_numerator: float
    projected_denominator: float
    blended_rate_pct: Optional[float] = None
    operator: SecondaryOperator
    limit_pct: float
    meets_limit: Optional[bool] = None


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Compute the Wilson score confidence interval for a binomial proportion."""
    if n <= 0:
        return (0.0, 1.0)
    k = max(0, min(k, n))
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def two_proportion_z_test(k_a: int, n_a: int, k_b: int, n_b: int) -> tuple[float, float]:
    """Two-sided z-test for two independent proportions. Returns (z_stat, p_value)."""
    if n_a <= 0 or n_b <= 0:
        return (0.0, 1.0)
    p_pool = (k_a + k_b) / (n_a + n_b)
    se = math.sqrt(max(p_pool * (1.0 - p_pool) * (1.0 / n_a + 1.0 / n_b), 0.0))
    if se == 0.0:
        return (0.0, 1.0)
    z_stat = (k_b / n_b - k_a / n_a) / se
    p_val = float(2.0 * (1.0 - norm.cdf(abs(z_stat))))
    return (z_stat, p_val)


def bayesian_prob_b_better(
    k_a: int,
    n_a: int,
    k_b: int,
    n_b: int,
    lower_is_better: bool = False,
    n_draws: int = 20000,
    seed: int = 42,
) -> float:
    """Beta(1+k, 1+n-k) posterior probability that variant B outperforms variant A."""
    if n_a <= 0 or n_b <= 0:
        return 0.5
    k_a = max(0, min(k_a, n_a))
    k_b = max(0, min(k_b, n_b))
    rng = np.random.default_rng(seed)
    draws_a = rng.beta(1.0 + k_a, 1.0 + (n_a - k_a), size=n_draws)
    draws_b = rng.beta(1.0 + k_b, 1.0 + (n_b - k_b), size=n_draws)
    if lower_is_better:
        return float(np.mean(draws_b < draws_a))
    return float(np.mean(draws_b > draws_a))


def evaluate_guardrail(
    value_pct: Optional[float],
    operator: SecondaryOperator,
    limit_pct: float,
    margin_pct: float = 0.0,
) -> Optional[bool]:
    """Check whether a percentage metric satisfies `operator limit_pct` (with optional safety margin)."""
    if value_pct is None:
        return None
    if operator == "<=":
        return value_pct <= (limit_pct - margin_pct)
    return value_pct >= (limit_pct + margin_pct)


def compute_blended_guardrail(
    items: list[tuple[int, int, float]],
    operator: SecondaryOperator,
    limit_pct: float,
    margin_pct: float = 0.0,
) -> BlendedGuardrailResult:
    """Compute blended guardrail from underlying (numerator, denominator, weight) counts.

    Never averages percentages. Aggregates projected counts: sum(num * weight) / sum(den * weight).
    """
    proj_num = sum(num * w for num, _den, w in items)
    proj_den = sum(den * w for _num, den, w in items)
    if proj_den <= 0:
        return BlendedGuardrailResult(
            projected_numerator=proj_num,
            projected_denominator=proj_den,
            blended_rate_pct=None,
            operator=operator,
            limit_pct=limit_pct,
            meets_limit=None,
        )
    rate_pct = 100.0 * proj_num / proj_den
    meets = evaluate_guardrail(rate_pct, operator, limit_pct, margin_pct=margin_pct)
    return BlendedGuardrailResult(
        projected_numerator=round(proj_num, 4),
        projected_denominator=round(proj_den, 4),
        blended_rate_pct=round(rate_pct, 4),
        operator=operator,
        limit_pct=limit_pct,
        meets_limit=meets,
    )


def compare_variants(
    a: VariantInput,
    b: VariantInput,
    metric: str = "cost_per_outcome",
) -> VariantComparisonResult:
    """Statistically compare two ad variants on a primary or secondary metric."""
    warnings: list[str] = []

    if metric == "secondary_rate":
        n_a = a.secondary_denominator or 0
        k_a = a.secondary_numerator if a.secondary_numerator is not None else 0
        n_b = b.secondary_denominator or 0
        k_b = b.secondary_numerator if b.secondary_numerator is not None else 0
        obs_a = (100.0 * k_a / n_a) if n_a > 0 else None
        obs_b = (100.0 * k_b / n_b) if n_b > 0 else None
        ci_a_raw = wilson_interval(k_a, n_a)
        ci_b_raw = wilson_interval(k_b, n_b)
        ci_a = ConfidenceInterval(lower=round(ci_a_raw[0] * 100, 2), upper=round(ci_a_raw[1] * 100, 2))
        ci_b = ConfidenceInterval(lower=round(ci_b_raw[0] * 100, 2), upper=round(ci_b_raw[1] * 100, 2))
        _, p_val = two_proportion_z_test(k_a, n_a, k_b, n_b)
        prob_b = bayesian_prob_b_better(k_a, n_a, k_b, n_b, lower_is_better=True)

        min_n = min(n_a, n_b)
        if min_n < 10:
            sufficiency = "insufficient"
            warnings.append(f"Tiny sample size (min denominator={min_n} < 10); avoid declaring a winner.")
        elif min_n < 30:
            sufficiency = "moderate"
            warnings.append(f"Moderate sample size (min denominator={min_n} < 30); wide uncertainty interval.")
        else:
            sufficiency = "sufficient"

        if ci_a.lower <= ci_b.upper and ci_b.lower <= ci_a.upper:
            warnings.append("95% Wilson confidence intervals overlap.")

        eff_abs = (obs_b - obs_a) if (obs_a is not None and obs_b is not None) else None
        eff_rel = (100.0 * (obs_b - obs_a) / obs_a) if (obs_a and obs_b is not None) else None
        return VariantComparisonResult(
            metric=metric,
            variant_a=a.label,
            variant_b=b.label,
            sample_sizes={"a_denominator": n_a, "b_denominator": n_b},
            observed_performance={"a": round(obs_a, 2) if obs_a is not None else None, "b": round(obs_b, 2) if obs_b is not None else None},
            effect_size_abs=round(eff_abs, 2) if eff_abs is not None else None,
            effect_size_rel_pct=round(eff_rel, 2) if eff_rel is not None else None,
            ci_a=ci_a,
            ci_b=ci_b,
            p_value=round(p_val, 4),
            bayesian_prob_b_better=round(prob_b, 4),
            evidence_sufficiency=sufficiency,
            uncertainty_warnings=warnings,
        )

    # Default: cost_per_outcome or outcome conversion rate
    out_a = a.qualifying_outcomes
    out_b = b.qualifying_outcomes
    cpo_a = (a.spend_usd / out_a) if (out_a is not None and out_a > 0) else None
    cpo_b = (b.spend_usd / out_b) if (out_b is not None and out_b > 0) else None

    clicks_a = a.clicks or a.impressions or 0
    clicks_b = b.clicks or b.impressions or 0
    k_a = out_a or 0
    k_b = out_b or 0

    _, p_val = two_proportion_z_test(k_a, clicks_a, k_b, clicks_b) if (clicks_a > 0 and clicks_b > 0) else (0.0, 1.0)
    prob_b = bayesian_prob_b_better(k_a, clicks_a, k_b, clicks_b, lower_is_better=False) if (clicks_a > 0 and clicks_b > 0) else 0.5

    min_out = min(k_a, k_b)
    if min_out < 5 or min(clicks_a, clicks_b) < 20:
        sufficiency = "insufficient"
        warnings.append(f"Insufficient outcomes (min outcomes={min_out}) to reliably separate variants.")
    elif min_out < 15:
        sufficiency = "moderate"
        warnings.append(f"Moderate outcome count (min outcomes={min_out}); treat point CPO with caution.")
    else:
        sufficiency = "sufficient"

    # Approximate Poisson 95% CI on CPO: spend / [k_upper, k_lower]
    ci_a = None
    ci_b = None
    if out_a and out_a > 0:
        k_lo = max(out_a - 1.96 * math.sqrt(out_a), 0.5)
        k_hi = out_a + 1.96 * math.sqrt(out_a)
        ci_a = ConfidenceInterval(lower=round(a.spend_usd / k_hi, 2), upper=round(a.spend_usd / k_lo, 2))
    if out_b and out_b > 0:
        k_lo = max(out_b - 1.96 * math.sqrt(out_b), 0.5)
        k_hi = out_b + 1.96 * math.sqrt(out_b)
        ci_b = ConfidenceInterval(lower=round(b.spend_usd / k_hi, 2), upper=round(b.spend_usd / k_lo, 2))

    eff_abs = (cpo_b - cpo_a) if (cpo_a is not None and cpo_b is not None) else None
    eff_rel = (100.0 * (cpo_b - cpo_a) / cpo_a) if (cpo_a and cpo_b is not None) else None

    return VariantComparisonResult(
        metric=metric,
        variant_a=a.label,
        variant_b=b.label,
        sample_sizes={"a_outcomes": k_a, "b_outcomes": k_b, "a_clicks": clicks_a, "b_clicks": clicks_b},
        observed_performance={"a": round(cpo_a, 2) if cpo_a is not None else None, "b": round(cpo_b, 2) if cpo_b is not None else None},
        effect_size_abs=round(eff_abs, 2) if eff_abs is not None else None,
        effect_size_rel_pct=round(eff_rel, 2) if eff_rel is not None else None,
        ci_a=ci_a,
        ci_b=ci_b,
        p_value=round(p_val, 4),
        bayesian_prob_b_better=round(prob_b, 4),
        evidence_sufficiency=sufficiency,
        uncertainty_warnings=warnings,
    )
