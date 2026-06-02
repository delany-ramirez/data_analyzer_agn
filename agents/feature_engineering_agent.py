import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from skills.data_ingestion.ingestion import load_auto
from skills.feature_engineering_patterns.feature_engineering import (
    create_date_features,
    encode_categorical,
    remove_high_correlation,
    select_features,
    transform_numeric,
)
from .base_agent import BaseAgent


class FeatureEngineeringAgent(BaseAgent):
    """
    Creates and selects variables that maximise predictive power.
    Uses context_report features from ResearchContextAgent when available.
    """

    SYSTEM = (
        "You are a Feature Engineering Agent. "
        "Justify every transformation. Prioritise interpretability unless told otherwise."
    )

    def run(
        self,
        file_path: str,
        target_col: str,
        task: str = "classification",
        date_cols: list | None = None,
        top_k_features: int = 30,
        context_report: dict | None = None,
        output_dir: str = "outputs/",
        output_path: str = "outputs/features.parquet",
    ) -> dict:
        self._start()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        try:
            self.logger.info(f"Loading: {file_path}")
            df = load_auto(file_path)

            if target_col not in df.columns:
                raise ValueError(f"Target column '{target_col}' not found in dataset")

            y = df[target_col]
            X = df.drop(columns=[target_col])
            transformations: list[dict] = []

            # Step 1 — Date features
            for dcol in (date_cols or []):
                if dcol in X.columns:
                    X = create_date_features(X, dcol)
                    X = X.drop(columns=[dcol])
                    transformations.append({"step": "date_features", "column": dcol})

            # Step 2 — Numeric transformations
            for col in X.select_dtypes(include="number").columns:
                transformed, method = transform_numeric(X[col].dropna())
                if method != "none":
                    X[f"{col}_{method}"] = X[col].map(
                        lambda v, t=transformed, s=X[col]: t[s.index.get_loc(s[s == v].index[0])]
                        if v in s.values else v
                    )
                    transformations.append({"step": f"numeric_transform:{method}", "column": col})

            # Step 3 — Encode categoricals
            for col in X.select_dtypes(include="object").columns:
                try:
                    X = encode_categorical(X, col, target=y, method="auto")
                    transformations.append({"step": "encode_categorical", "column": col})
                except Exception as exc:
                    self.logger.warning(f"Could not encode '{col}': {exc}")

            # Step 4 — Drop remaining non-numeric
            non_numeric = X.select_dtypes(exclude="number").columns.tolist()
            if non_numeric:
                X = X.drop(columns=non_numeric)
                self.logger.info(f"Dropped non-numeric columns: {non_numeric}")

            # Step 5 — Remove high-correlation features
            X, dropped_corr = remove_high_correlation(X, threshold=0.95)
            if dropped_corr:
                transformations.append({"step": "drop_high_correlation", "columns": dropped_corr})

            # Step 6 — Feature selection
            selected = select_features(X, y, task=task, top_k=top_k_features)
            X_final = X[selected]

            self.logger.info("Requesting LLM feature engineering review...")
            review = self._review(X_final.columns.tolist(), transformations, context_report)

            # Save
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            result_df = X_final.copy()
            result_df[target_col] = y
            result_df.to_parquet(out, index=False, compression="snappy")

            report = {
                "feature_file": str(out),
                "n_features_original": len(df.columns) - 1,
                "n_features_final": len(selected),
                "selected_features": selected,
                "transformations": transformations,
                "dropped_high_corr": dropped_corr,
                "llm_review": review,
            }
            self.save_json(report, "feature_engineering_report.json")
            self._finish()
            return report

        except Exception as e:
            return self._fail(e)

    def _review(
        self,
        features: list[str],
        transformations: list[dict],
        context_report: dict | None,
    ) -> dict:
        literature_features = (
            context_report.get("suggested_features", []) if context_report else []
        )
        prompt = f"""You are a Feature Engineering Agent reviewing a feature set.

Final {len(features)} features selected: {features[:30]}
Transformations applied: {transformations[:15]}
Features suggested by literature: {literature_features}

Evaluate:
1. Are there important features from the literature missing from our set?
2. Any features that look redundant or potentially leaky?
3. Any recommended additional interaction or ratio features?

Return JSON with:
- missing_from_literature: list of feature names we should add
- potential_leakage_risk: list of features to review
- interaction_suggestions: list of "col_a × col_b" suggestions
- overall_assessment: one-sentence verdict
"""
        return self.call_llm_json(prompt, system=self.SYSTEM)
