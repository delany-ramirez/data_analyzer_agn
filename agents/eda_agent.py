import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from skills.data_ingestion.ingestion import load_auto
from skills.data_profiling.profiling import profile_dataset
from skills.visualization.visualization import (
    plot_correlation_matrix,
    plot_distribution,
    plot_missing_values,
    plot_timeseries,
)
from .base_agent import BaseAgent


class EDAAgent(BaseAgent):
    """
    Discovers patterns, relationships and generates hypotheses from data.
    Produces visualisations and a structured EDA report.
    """

    SYSTEM = (
        "You are an Exploratory Data Analysis Agent. "
        "Focus on actionable business insights. Be specific with numbers and percentages."
    )

    def run(
        self,
        file_path: str,
        target_col: str | None = None,
        date_col: str | None = None,
        output_dir: str = "outputs/",
    ) -> dict:
        self._start()
        self.output_dir = Path(output_dir)
        plots_dir = self.output_dir / "plots"
        plots_dir.mkdir(parents=True, exist_ok=True)

        try:
            self.logger.info(f"Loading: {file_path}")
            df = load_auto(file_path)

            self.logger.info("Profiling...")
            profile = profile_dataset(df, target_col=target_col)

            # 1 — Univariate plots for numeric columns (top 10 by variance)
            numeric_cols = df.select_dtypes(include="number").columns.tolist()
            top_numeric = (
                df[numeric_cols].var().nlargest(min(10, len(numeric_cols))).index.tolist()
            )
            for col in top_numeric:
                plot_distribution(
                    df[col],
                    title=f"Distribution: {col}",
                    save_path=str(plots_dir / f"dist_{col}.png"),
                )

            # 2 — Correlation matrix
            if len(numeric_cols) >= 2:
                plot_correlation_matrix(
                    df, threshold=0.3,
                    save_path=str(plots_dir / "correlation_matrix.png"),
                )

            # 3 — Time series if date column provided
            if date_col and target_col and date_col in df.columns:
                df_ts = df[[date_col, target_col]].dropna().sort_values(date_col)
                plot_timeseries(
                    df_ts, date_col=date_col, value_col=target_col,
                    save_path=str(plots_dir / "timeseries.png"),
                )

            # 4 — Missing values
            plot_missing_values(df, save_path=str(plots_dir / "missing_values.png"))

            self.logger.info("Requesting LLM EDA analysis...")
            eda_report = self._analyse(df, profile, target_col)

            result = {
                "profile": profile,
                "plots_dir": str(plots_dir),
                "eda_report": eda_report,
            }
            self.save_json(result, "eda_report.json")
            self._finish()
            return result

        except Exception as e:
            return self._fail(e)

    def _analyse(self, df: pd.DataFrame, profile: dict, target_col: str | None) -> dict:
        numeric_cols = df.select_dtypes(include="number").columns.tolist()
        categorical_cols = df.select_dtypes(include="object").columns.tolist()

        corr_pairs = []
        if len(numeric_cols) >= 2:
            corr = df[numeric_cols].corr().abs()
            for i in range(len(corr.columns)):
                for j in range(i + 1, len(corr.columns)):
                    val = corr.iloc[i, j]
                    if val > 0.7:
                        corr_pairs.append(
                            f"{corr.columns[i]} ↔ {corr.columns[j]}: r={val:.2f}"
                        )

        prompt = f"""You are an EDA Agent. Perform comprehensive exploratory analysis.

Dataset: {profile['shape']['rows']:,} rows × {profile['shape']['columns']} columns
Memory: {profile['memory_mb']} MB
Quality score: {profile['quality_score']}/100
Target column: {target_col or 'None'}

Numeric columns ({len(numeric_cols)}): {numeric_cols[:15]}
Categorical columns ({len(categorical_cols)}): {categorical_cols[:10]}
High-correlation pairs (|r|>0.7): {corr_pairs[:10] or 'None found'}

Column stats summary (top 10 numeric):
{self._top_numeric_stats(df, numeric_cols[:10])}

Produce a JSON with:
- overview: dict with key dataset characteristics
- univariate_insights: list of top-5 findings per column type
- bivariate_insights: list of relationships found (especially with target)
- multivariate_patterns: list of complex patterns
- key_insights: list of top-5 most impactful findings
- business_hypotheses: list of 3 testable hypotheses
- recommended_next_steps: list of 3-5 actions
"""
        return self.call_llm_json(prompt, system=self.SYSTEM, max_tokens=3000)

    @staticmethod
    def _top_numeric_stats(df: pd.DataFrame, cols: list[str]) -> str:
        if not cols:
            return "No numeric columns"
        stats = df[cols].describe().round(2)
        return stats.to_string()[:2000]
