import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from skills.data_ingestion.ingestion import load_auto
from skills.data_profiling.profiling import profile_dataset, save_profile
from skills.data_governance.governance import detect_pii_columns
from skills.visualization.visualization import plot_missing_values
from .base_agent import BaseAgent


class DataQualityAgent(BaseAgent):
    """
    Detects data integrity issues before any transformation.
    Produces a structured quality report JSON and optional outlier report.
    """

    SYSTEM = (
        "You are a Data Quality Agent specialized in detecting data integrity issues. "
        "Be specific: include column names, row counts, and example values for each issue."
    )

    def run(
        self,
        file_path: str,
        target_col: str | None = None,
        output_dir: str = "outputs/",
        plot: bool = True,
    ) -> dict:
        self._start()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        try:
            self.logger.info(f"Loading dataset: {file_path}")
            df = load_auto(file_path)

            self.logger.info("Profiling dataset...")
            profile = profile_dataset(df, target_col=target_col)

            # PII detection
            pii_cols = detect_pii_columns(df)
            if pii_cols:
                self.logger.warning(f"PII detected in columns: {list(pii_cols.keys())}")
            profile["pii_detected"] = pii_cols

            # Visualise missing values
            if plot:
                plot_missing_values(
                    df, save_path=str(self.output_dir / "plots" / "missing_values.png")
                )

            self.logger.info("Requesting LLM quality interpretation...")
            quality_summary = self._interpret(profile)
            profile["llm_summary"] = quality_summary

            # Gate decision
            score = profile["quality_score"]
            profile["gate_decision"] = "PROCEED" if score >= 60 else "HALT"

            save_profile(profile, str(self.output_dir / "data_profile.json"))
            self._finish()
            return profile

        except Exception as e:
            return self._fail(e)

    def run_outlier_check(self, file_path: str) -> dict:
        """Standalone outlier analysis using IQR and Z-score."""
        df = load_auto(file_path)
        prompt = f"""You are a Data Quality Agent. Analyze this dataset description for statistical anomalies.

Dataset columns and stats:
{self._df_stats(df)}

For each numerical column:
- Apply IQR method (flag values beyond Q1-1.5*IQR and Q3+1.5*IQR)
- Apply Z-score method (flag |z| > 3)
- Identify if outliers are data errors or legitimate extreme values

Return a JSON array of anomalies with fields: column, anomaly_type, severity (HIGH/MEDIUM/LOW), description.
"""
        result = self.call_llm_json(prompt, system=self.SYSTEM)
        self.save_json(result, "outlier_report.json")
        return result

    def _interpret(self, profile: dict) -> str:
        missing_cols = [
            f"{col} ({info['missing_pct']}% missing)"
            for col, info in profile["columns"].items()
            if info["missing_pct"] > 5
        ]
        high_card = [
            col for col, info in profile["columns"].items()
            if info["unique_pct"] > 90 and info["dtype"] == "object"
        ]
        prompt = f"""You are a Data Quality Agent. Summarise this quality audit in JSON.

Dataset shape: {profile['shape']['rows']:,} rows × {profile['shape']['columns']} columns
Quality score: {profile['quality_score']}/100
Duplicate rows: {profile['duplicate_rows_pct']}%
Columns with missing values (>5%): {missing_cols or 'None'}
High-cardinality categorical columns: {high_card or 'None'}

Produce a JSON object with:
- quality_score: integer (same as above)
- critical_issues: list of strings (blocking problems)
- warnings: list of strings (non-blocking)
- recommendations: list of strings (suggested actions, ordered by priority)
"""
        return self.call_llm_json(prompt, system=self.SYSTEM)

    @staticmethod
    def _df_stats(df) -> str:
        import io
        buf = io.StringIO()
        df.describe(include="all").to_string(buf)
        return buf.getvalue()[:3000]
