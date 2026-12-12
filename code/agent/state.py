"""Agent state, structured trace logging, and token/cost usage tracking."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Optional
from pydantic import BaseModel, Field


# Approximate public per-1M token pricing (USD); 0.0 for deterministic/local execution
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.1-flash-lite": (0.10, 0.40),
    "gemini-3.8-flash": (0.15, 0.60),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-2.5-flash": (0.15, 0.60),
    "gpt-4o-mini": (0.15, 0.60),
    "deterministic_engine": (0.0, 0.0),
}


class ModelUsageRecord(BaseModel):
    provider: str
    model_name: str
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0


class TokenUsageTracker:
    """Tracks model calls, input/output tokens, and estimated costs across a run."""

    def __init__(self) -> None:
        self._records: dict[tuple[str, str], ModelUsageRecord] = {}
        self.total_requests: int = 0

    def record_call(
        self,
        provider: str,
        model_name: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
    ) -> None:
        key = (provider, model_name)
        if key not in self._records:
            self._records[key] = ModelUsageRecord(provider=provider, model_name=model_name)
        rec = self._records[key]
        rec.calls += 1
        rec.input_tokens += input_tokens
        rec.output_tokens += output_tokens
        in_rate, out_rate = MODEL_PRICING_PER_1M.get(model_name, (0.0, 0.0))
        rec.estimated_cost_usd += (input_tokens * in_rate + output_tokens * out_rate) / 1_000_000.0

    def summary(self) -> dict[str, Any]:
        models = list(self._records.values())
        total_in = sum(m.input_tokens for m in models)
        total_out = sum(m.output_tokens for m in models)
        total_tok = total_in + total_out
        total_cost = sum(m.estimated_cost_usd for m in models)
        n = max(1, self.total_requests)
        return {
            "requests_processed": self.total_requests,
            "models": [m.model_dump() for m in models],
            "total_input_tokens": total_in,
            "total_output_tokens": total_out,
            "total_tokens": total_tok,
            "avg_tokens_per_request": round(total_tok / n, 2),
            "estimated_total_cost_usd": round(total_cost, 6),
            "estimated_cost_per_request_usd": round(total_cost / n, 6),
        }

    def to_markdown(self) -> str:
        s = self.summary()
        lines = [
            "# Token Usage and Cost Report",
            "",
            f"- **Requests Processed:** {s['requests_processed']}",
            f"- **Total Input Tokens:** {s['total_input_tokens']:,}",
            f"- **Total Output Tokens:** {s['total_output_tokens']:,}",
            f"- **Total Tokens:** {s['total_tokens']:,}",
            f"- **Average Tokens / Request:** {s['avg_tokens_per_request']}",
            f"- **Estimated Total Cost (USD):** ${s['estimated_total_cost_usd']:.6f}",
            f"- **Estimated Cost / Request (USD):** ${s['estimated_cost_per_request_usd']:.6f}",
            "",
            "## Per-Model Breakdown",
            "",
            "| Provider | Model | Calls | Input Tokens | Output Tokens | Estimated Cost (USD) |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
        if not s["models"]:
            lines.append("| local | deterministic_engine | 0 | 0 | 0 | $0.000000 |")
        else:
            for m in s["models"]:
                lines.append(
                    f"| {m['provider']} | {m['model_name']} | {m['calls']} | "
                    f"{m['input_tokens']:,} | {m['output_tokens']:,} | ${m['estimated_cost_usd']:.6f} |"
                )
        lines.append("")
        return "\n".join(lines)


class AgentTraceStep(BaseModel):
    step: str
    tool: str
    summary: str
    details: dict[str, Any] = Field(default_factory=dict)


class CaseTrace(BaseModel):
    case_id: str
    campaign_id: str
    as_of: str
    steps: list[AgentTraceStep] = Field(default_factory=list)
    validation_attempts: int = 0
    validation_passed: bool = False
    fallback_used: bool = False
    critic_approved: bool = False
    critic_issues: list[str] = Field(default_factory=list)
