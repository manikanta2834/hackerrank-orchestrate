# Interview Preparation Guide — HackerRank Orchestrate Dec 2026

## 1. Why a Hybrid Agent Architecture?
Pure LLMs hallucinate numbers, struggle with exact arithmetic, and can be tricked by prompt injections. Pure scripts lack flexible reasoning for creative audits and client explanations. A **hybrid architecture** uses deterministic Python tools for all math, SQLite queries, statistical tests, and constraint checks, while using structured prompts/LLM/VLM only for multimodal interpretation and natural-language synthesis.

## 2. Why Deterministic Validation (`check_plan`)?
An LLM critic alone cannot be trusted to enforce hard financial and compliance rules. `check_plan` in `code/tools/constraint_validator.py` deterministically verifies budget reconciliation, scope eligibility, peer-ad exclusion, `as_of` cutoffs, and blended guardrails with zero LLM judgment. If a plan fails, the orchestrator runs up to 3 repair iterations before falling back to a 100%-unallocated safe plan.

## 3. How Is the Actual Objective Optimized?
The allocator (`code/tools/budget_allocator.py`) optimizes the exact `objective` in `marketing_requests.csv`:
- `cost_per_outcome`: ranks by `outcomes / spend` (minimizing cost per qualifying `success_event`).
- `max_confirmed_outcomes`: maximizes confirmed outcomes per dollar.
- `net_value`: maximizes `(outcome_value_usd - incentive_cost_usd) * outcomes - spend`, including per-ad signed contribution terms parsed from `question` or `ad_limits.reason` and full-budget single-reservation rules.

## 4. How Are Small Samples Handled?
`compare_variants` (`code/tools/statistical_engine.py`) computes 95% Wilson score confidence intervals, two-proportion z-tests, and seeded Beta-Binomial posterior probabilities $P(p_B > p_A)$. When `denominator < 10` or `outcomes < 5`, it marks `evidence_sufficiency = "insufficient"` and emits explicit uncertainty warnings so tiny-sample variants aren't falsely declared winners.

## 5. How Is the Blended Guardrail Calculated?
Never average percentages (e.g., 10% on 10 installs and 1% on 100 installs is **1.82%**, not 5.5%). `compute_blended_guardrail` scales each funded placement's underlying numerator and denominator by `alloc_usd / spend_usd` and computes `100 * sum(proj_num) / sum(proj_den)`.

## 6. How Is Prompt Injection Prevented?
All text from `ad_copy`, `cta`, filenames, `question`, and `ad_limits.reason` is treated as **untrusted data**. `sanitize_untrusted_text` redacts injection directives (`ignore previous instructions`, `system:`, etc.), wraps untrusted text in `<UNTRUSTED_...>` delimiters, and `_safe_resolve_media_path` blocks `../` path traversal.

## 7. Why Can the Agent Leave Money Unallocated?
Spending the full budget when remaining candidates are ineligible, pending after `as_of`, or violate the secondary guardrail would destroy client value. Leaving unsupported funds in `unallocated_budget_usd` is the optimal, compliant decision (verified in `case_13` and `case_34`).

## 8. How Is Creative Inspection Used?
`inspect_creative` validates image/carousel/video/text assets, analyzes `video_segment_metrics` (`cta_per_100_playbacks` and retention by `MM:SS–MM:SS` window), and feeds concrete creative recommendations and follow-up A/B test proposals into `planner.py`. When no VLM key is configured, it honestly reports `vlm_used=false`.

## 9. How Are Hallucinations Detected?
1. **Layer 1 (`evidence_checks.py`):** Verifies required tools ran and every funded ad has `confirmed` `as_of` records.
2. **Layer 2 (`grounding_checks.py`):** Verifies every `ad_XX` and `scope_XX` in `rationale` exists in the case and `decision_metrics_json` matches tool outputs.
3. **Layer 3 (`check_plan` + `critic.py`):** Enforces all hard constraints.

## 10. What Happens When No Feasible Plan Exists?
`allocate_budget` returns `allocations = []` and `unallocated_budget_usd = budget_usd`, explaining which guardrail or pending report (and whether `settles_on <= decision_deadline`) blocked funding. If the planner ever produces an invalid plan after 3 repair attempts, `_safe_fallback_plan` triggers.

## 11. How Are Evaluation Results Measured?
Through the 3-layer evaluator (`500/500 PASS` on scored requests), the 8-scenario synthetic adversarial suite (`8/8 PASS`), and 4 ablation experiments on the 37-sample validation set (showing `full_hybrid_system` at `37/37` vs `without_validator_and_guardrail` at `6/37`).

## 12. What Are the System's Limitations?
- Without a live VLM API key, image inspection relies on deterministic metadata and `video_segment_metrics` rather than pixel-level visual inspection.
- The greedy allocator assumes constant marginal cost-per-outcome up to each scope/ad cap rather than modeling diminishing returns.
