import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from skills.data_ingestion.ingestion import load_auto
from skills.data_governance.governance import DataLineageLogger
from .base_agent import BaseAgent


class DataCleaningAgent(BaseAgent):
    """
    Transforms dirty data into reliable, consistent data.
    Applies cleaning strategies from the quality report and logs all changes.
    """

    SYSTEM = (
        "You are a Data Cleaning Agent. Apply cleaning strategies in the correct order. "
        "Log every transformation with: column, original_value, new_value, reason."
    )

    def run(
        self,
        file_path: str,
        quality_report: dict | str,
        output_path: str = "outputs/cleaned_data.parquet",
        output_dir: str = "outputs/",
    ) -> dict:
        self._start()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        try:
            if isinstance(quality_report, str):
                quality_report = self.load_json(quality_report)

            self.logger.info(f"Loading: {file_path}")
            df = load_auto(file_path)
            lineage = DataLineageLogger(Path(file_path).name)
            rows_0 = len(df)

            # 1 — Remove exact duplicates
            df_before = len(df)
            df = df.drop_duplicates()
            lineage.record("drop_duplicates", "Remove exact duplicate rows",
                           df_before, len(df), [])

            # 2 — Handle missing values using profile guidance
            col_profiles = quality_report.get("columns", {})
            for col in df.columns:
                info = col_profiles.get(col, {})
                missing_pct = info.get("missing_pct", 0)

                if missing_pct == 0:
                    continue

                if missing_pct > 40:
                    self.logger.warning(f"Column '{col}' has {missing_pct}% missing — flagged for review")
                    continue

                before = df[col].isna().sum()
                if pd.api.types.is_numeric_dtype(df[col]):
                    df[col] = df[col].fillna(df[col].median())
                    lineage.record(f"impute_median:{col}",
                                   f"Fill {before} nulls with median",
                                   rows_0, len(df), [col])
                else:
                    mode_val = df[col].mode()
                    fill = mode_val.iloc[0] if not mode_val.empty else "Unknown"
                    df[col] = df[col].fillna(fill)
                    lineage.record(f"impute_mode:{col}",
                                   f"Fill {before} nulls with mode='{fill}'",
                                   rows_0, len(df), [col])

            # 3 — Standardise text columns
            for col in df.select_dtypes(include="object").columns:
                df[col] = df[col].str.strip()

            lineage.record("strip_whitespace", "Strip leading/trailing whitespace from strings",
                           len(df), len(df), df.select_dtypes(include="object").columns.tolist())

            # 4 — Cap outliers at 1st/99th percentile for numeric columns
            capped_cols = []
            for col in df.select_dtypes(include="number").columns:
                p01 = df[col].quantile(0.01)
                p99 = df[col].quantile(0.99)
                before_count = ((df[col] < p01) | (df[col] > p99)).sum()
                if before_count > 0:
                    df[col] = df[col].clip(p01, p99)
                    capped_cols.append(col)
            if capped_cols:
                lineage.record("cap_outliers",
                               f"Cap at 1st/99th percentile: {capped_cols}",
                               len(df), len(df), capped_cols)

            recommendations = self._get_cleaning_plan(df, quality_report)

            # Save cleaned data
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(out, index=False, compression="snappy")
            self.logger.info(f"Cleaned data saved: {out} ({len(df):,} rows)")

            lineage.save(str(self.output_dir / "lineage_log.json"))

            result = {
                "cleaned_file": str(out),
                "rows_original": rows_0,
                "rows_cleaned": len(df),
                "rows_dropped": rows_0 - len(df),
                "lineage_steps": lineage.lineage,
                "llm_recommendations": recommendations,
            }
            self.save_json(result, "cleaning_report.json")
            self._finish()
            return result

        except Exception as e:
            return self._fail(e)

    def _get_cleaning_plan(self, df: pd.DataFrame, quality_report: dict) -> list:
        prompt = f"""You are a Data Cleaning Agent reviewing a partially-cleaned dataset.

Quality report summary:
- quality_score: {quality_report.get('quality_score', 'N/A')}
- critical_issues: {quality_report.get('llm_summary', {}).get('critical_issues', [])}
- warnings: {quality_report.get('llm_summary', {}).get('warnings', [])}

Current dataset shape: {df.shape[0]:,} rows × {df.shape[1]} columns
Columns: {list(df.columns[:20])}

List any ADDITIONAL cleaning steps that should be applied (beyond standard dedup/impute/cap).
Return a JSON array of strings, each describing one recommended action.
If none needed, return an empty array [].
"""
        result = self.call_llm_json(prompt)
        return result if isinstance(result, list) else []
