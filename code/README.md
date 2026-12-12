# AI Marketing Optimization Agent — HackerRank Orchestrate December 2026

## 1. Overview
This solution implements a **hybrid deterministic + agentic AI system** for the HackerRank Orchestrate December 2026 challenge (*"Are the Campaigns Working?"*). Across **30 client campaigns** and **500 scored requests**, it recommends which ad variants to fund, where to run them (`scope_id`), and how much USD to allocate while strictly enforcing `as_of` cutoffs, eligibility, spend/capacity caps, and secondary metric guardrails.

## 2. Architecture

```text
Client Request (marketing_requests.csv)
   │
   ├──► get_client_brief()       ──► Brief, Scopes, Ads, Ad Limits (<= as_of)
   ├──► query_performance()      ──► Deliveries, Outcomes, Secondary, A/B Tests, Video Segments (<= as_of)
   ├──► inspect_creative()       ──► Video CTA/Retention Analysis + VLM/Metadata Audit + Injection Defense
   │
   ▼
[Deterministic Optimization & Statistics Core]
   ├── compare_variants()        ──► Wilson 95% CIs, 2-Prop Z-Test, Beta-Binomial P(B > A)
   └── allocate_budget()         ──► Objective-aware Constrained Allocator + Blended Guardrail
   │
   ▼
[Planner + Validation/Critic Loop]
   ├── planner.build_plan()      ──► Grounded JSON fields + Rationale + Test Feasibility
   ├── check_plan()              ──► Deterministic Validator (max 3 repair iterations -> Safe Fallback)
   └── critic.review_plan()      ──► Independent Objective, Evidence & Security Gate
   │
   ▼
output.csv (500 rows) + evaluation/evaluation.md + evaluation/usage_report.md
```

## 3. Callable Tools (`code/tools/`)
- **`get_client_brief` (`brief_retriever.py`):** Parses campaign briefs (`dataset/campaign_briefs/*.md`), request rules, scopes (`case_scopes.sqlite`), ads (`ads.sqlite`), and `as_of`-filtered `ad_limits.sqlite`.
- **`query_performance` (`performance_query.py`):** Queries `delivery_report`, `outcome_reports`, `secondary_reports`, `ab_tests`, and `video_segment_metrics` with strict `<= as_of` filtering and `pending` vs `confirmed` status preservation.
- **`compare_variants` (`statistical_engine.py`):** Computes Wilson score CIs, two-proportion z-tests, seeded Beta-Binomial probabilities, evidence sufficiency (`sufficient`/`moderate`/`insufficient`), and count-weighted blended guardrails.
- **`inspect_creative` (`creative_inspector.py`):** Analyzes image, carousel, video, and text creatives; computes per-segment CTA/100 playbacks; blocks path traversal; sanitizes untrusted text; and uses Gemini VLM when enabled with an honest deterministic metadata fallback when unavailable.
- **`check_plan` (`constraint_validator.py`):** Zero-LLM deterministic validator checking budget reconciliation, valid campaign ad IDs (blocking peer ads), scope eligibility, scope/ad/capacity caps, settled `as_of` evidence, individual & blended guardrails, and `decision_metrics_json` consistency.

## 4. Statistical & Optimization Strategy
- **True Objective Optimization:**
  - `cost_per_outcome`: Minimizes `spend / qualifying_outcomes`.
  - `max_confirmed_outcomes`: Maximizes confirmed outcomes per dollar.
  - `net_value`: Maximizes `(outcome_value_usd - incentive_cost_usd) * outcomes - spend`, including per-ad signed contribution terms in `question` or `ad_limits.reason` and full-budget single-reservation rules.
- **Blended Guardrail:** Always computed from projected underlying counts `100 * sum(num_i * w_i) / sum(den_i * w_i)` where `w_i = alloc_i / spend_i`, never by averaging percentages.
- **Unallocated Budget:** Unsupported budget is left in `unallocated_budget_usd`.

## 5. Security Mechanisms
- All creative copy, CTAs, filenames, and `ad_limits.reason` strings are treated as **untrusted data**.
- `sanitize_untrusted_text()` redacts prompt-injection directives and wraps untrusted text in `<UNTRUSTED_...>` tags.
- `_safe_resolve_media_path()` blocks directory traversal outside `dataset/`.

## 6. Evaluation & Ablation Results (`code/eval/` & `code/evaluation/`)
- **3-Layer Evaluator:** Layer 1 (`evidence_checks.py`), Layer 2 (`grounding_checks.py`), Layer 3 (`check_plan` + `critic.py`).
- **500 Scored Cases:** **500/500 PASS** (`evaluation/evaluation.md`).
- **Synthetic Adversarial Suite (`python code/evaluation/main.py`):** **8/8 PASS** (prompt injection, tiny samples, missing campaign, conflicting budgets, impossible constraints, missing market data, invalid creative files, future `as_of` data).
- **Ablation Study (37-Sample Validation Set):**

| Variant | Exact Allocation Matches | Constraint Passes | Creative Recs | Proposed Tests |
| --- | ---: | ---: | ---: | ---: |
| `full_hybrid_system` | **37 / 37** | **37 / 37** | 55 | 57 |
| `without_creative_inspection` | 37 / 37 | 37 / 37 | 0 | 0 |
| `without_validator_and_guardrail` | 6 / 37 | 14 / 37 | 0 | 0 |
| `with_uncertainty_penalty_and_1pct_margin` | 30 / 37 | 37 / 37 | 0 | 0 |

## 7. Setup & Reproduction
```bash
pip install -r code/requirements.txt
# Reproduce output.csv, evaluation/evaluation.md, evaluation/usage_report.md, and traces:
python code/main.py
# Run adversarial suite and ablation experiments:
python code/evaluation/main.py
# Run all 27 unit tests:
python -m unittest discover -s code/tests -v
```

## 8. Reproducibility, Costs & Limitations
- **Determinism & Cost:** By default (`ENABLE_VLM=false`, `ENABLE_LLM=false`), the pipeline runs deterministically with **0** external API calls and **$0.00** cost (`evaluation/usage_report.md`). Enabling `GEMINI_API_KEY` + `ENABLE_VLM=true` / `ENABLE_LLM=true` invokes `gemini-2.0-flash` with SHA-256 caching and exact token tracking.
- **Known Limitations:** Without a live VLM key, visual image inspection falls back to deterministic metadata + `video_segment_metrics`; when `ENABLE_LLM=true`, minor wording variations in `rationale` may occur across runs.
