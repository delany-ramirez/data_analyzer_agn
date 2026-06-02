# Copilot Instructions

## Commands

- Create and populate the Python environment with UV:
  - `uv venv`
  - `uv pip install -r requirements.txt`
- Run legacy reference Python modules through UV, for example:
  - `uv run python -m skills.data_ingestion.ingestion`
- Launch the dashboard only when the user explicitly asks for it:
  - `uv run streamlit run dashboard/app.py`

There is currently no checked-in repo-wide build, lint, or automated test command, and no single-test runner wiring.

## Architecture

- This repository's primary interface is the harness-native implementation under `.claude/`, not the legacy Python packages. Treat `.claude/agents/*.md` and `.claude/skills/*/SKILL.md` as the source of truth for pipeline behavior.
- The default pipeline is orchestrated as:
  `research-context` (pre, optional) -> `data-quality` -> `data-cleaning` -> `eda` -> `feature-engineering` / `modeling` loop (max 3 iterations) -> `validation` -> `reporting` -> `research-context` (post, optional).
- Gate decisions are part of the architecture, not incidental details:
  - `data-quality` halts the pipeline when `quality_score < 60`
  - `modeling` must emit `acceptance.passed`; failures loop back to feature engineering up to 3 times
  - `validation` halts the pipeline when `overall_status == "BLOCKED"`
  - `research-context` and `reporting` are non-blocking
- `agents/` and `skills/` are the older reference engine. They mirror the same methodology in Python and are still useful when a task involves implementation details, helper functions, or thresholds, but they are no longer the primary integration surface.
- Shared runtime behavior for the legacy Python agents lives in `agents/base_agent.py` and the provider adapters under `agents/providers/`. `BaseAgent` handles logging, status tracking, JSON persistence, and the default LLM client wiring.
- Expected artifacts are written to stable locations that downstream steps consume: `outputs/` for cleaned data, plots, reports, and model artifacts; `runs/` for experiment logs; `research/` for benchmark/literature outputs; `docs/` for generated documentation.

## Key conventions

- When changing pipeline behavior, prefer updating the `.claude` agent/skill definitions first. Update the legacy Python reference implementation only when that behavior also needs to remain mirrored there.
- Always use UV for Python work in this repo; the project guidance explicitly avoids bare `pip`, `python`, `venv`, `virtualenv`, and `conda`.
- Keep gate and report field names stable across changes because the orchestration flow depends on them. Important fields include `quality_score`, `gate_decision`, `acceptance.passed`, and `overall_status`.
- Keep the standard artifact names and paths stable unless the whole pipeline is being updated together. Important examples include:
  - `outputs/data_profile.json`
  - `outputs/cleaned_data.parquet`
  - `outputs/feature_engineering_report.json`
  - `outputs/features.parquet`
  - `outputs/model.joblib`
  - `outputs/modeling_report.json`
  - `outputs/validation_report.json`
  - `outputs/orchestration_summary.json`
- Skill naming is intentionally split across the two implementations: `.claude` skill names are kebab-case (for example `data-ingestion`), while the matching legacy Python packages use underscores (for example `skills/data_ingestion`).
- `model-evaluation` is the source of truth for model acceptance thresholds. In the legacy Python reference implementation, those thresholds live in `skills/model_evaluation/evaluation.py`; modeling must beat the baseline as well as clear the thresholds.
- The dashboard path is opt-in. Do not treat it as part of the default pipeline unless the user explicitly asks for an interactive app or dashboard.
- Legacy Python agent runs default to the Anthropic client when no provider is injected. Anything using the direct Anthropic SDK path needs `ANTHROPIC_API_KEY` available in the environment.
