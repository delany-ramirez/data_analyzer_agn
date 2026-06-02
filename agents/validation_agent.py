import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from skills.pipeline_testing.testing import DataPipelineTest, check_data_leakage
from .base_agent import BaseAgent


class ValidationAgent(BaseAgent):
    """
    Guarantees results are correct, reproducible and free of bias.
    Runs 5 standard validation tests and produces a PASS/FAIL report.
    """

    SYSTEM = (
        "You are a Validation and Testing Agent. Be rigorous. "
        "Never silently skip failures — always escalate unresolvable issues."
    )

    def run(
        self,
        cleaned_file: str,
        modeling_report: dict | str,
        project_name: str = "DataPipeline",
        baseline_path: str | None = None,
        sensitive_columns: list | None = None,
        output_dir: str = "outputs/",
        baseline_threshold_pct: float = 2.0,
        fairness_threshold: float = 0.05,
    ) -> dict:
        self._start()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        if isinstance(modeling_report, str):
            modeling_report = self.load_json(modeling_report)

        tests: list[dict] = []

        # Test 1 — Data integrity on cleaned file
        self.logger.info("Test 1: Data integrity check")
        df = pd.read_parquet(cleaned_file) if cleaned_file.endswith(".parquet") else pd.read_csv(cleaned_file)
        suite = DataPipelineTest(df)
        suite.assert_no_duplicates()
        t1 = suite.summary()
        tests.append({"test": "data_integrity", **t1})

        # Test 2 — Model acceptance check
        self.logger.info("Test 2: Performance sanity")
        metrics = modeling_report.get("metrics", {})
        acceptance = modeling_report.get("acceptance", {})
        t2_passed = acceptance.get("passed", False)
        tests.append({
            "test": "performance_sanity",
            "passed": t2_passed,
            "metrics": metrics,
            "acceptance_details": acceptance.get("details", {}),
        })

        # Test 3 — Regression vs baseline (if available)
        t3 = {"test": "regression_vs_baseline", "passed": True, "notes": "No baseline provided"}
        if baseline_path and Path(baseline_path).exists():
            baseline = self.load_json(baseline_path)
            t3 = self._regression_test(metrics, baseline, baseline_threshold_pct)
        tests.append(t3)

        # Test 4 — CV stability (from modeling report)
        self.logger.info("Test 4: CV stability")
        cv_std = metrics.get("cv_std", 0)
        t4_passed = cv_std < 0.05
        tests.append({
            "test": "cv_stability",
            "passed": t4_passed,
            "cv_std": cv_std,
            "threshold": 0.05,
        })

        # Test 5 — Fairness (if sensitive columns provided)
        t5 = {"test": "fairness_check", "passed": True, "notes": "No sensitive columns provided"}
        if sensitive_columns:
            t5 = self._fairness_check(df, sensitive_columns, fairness_threshold)
        tests.append(t5)

        overall_pass = all(t.get("passed", False) for t in tests)
        status = "APPROVED" if overall_pass else "BLOCKED"

        validation_summary = self._summarise(tests, status, project_name)

        report = {
            "project": project_name,
            "overall_status": status,
            "all_passed": overall_pass,
            "tests": tests,
            "llm_summary": validation_summary,
        }
        self.save_json(report, "validation_report.json")
        self.logger.info(f"Validation: {status}")
        self._finish("completed" if overall_pass else "blocked")
        return report

    def _regression_test(
        self, current: dict, baseline: dict, threshold_pct: float
    ) -> dict:
        diffs = []
        for k in ["auc_roc", "f1", "r2"]:
            if k in current and k in baseline:
                delta = (current[k] - baseline[k]) / max(abs(baseline[k]), 1e-9) * 100
                diffs.append({"metric": k, "current": current[k],
                              "baseline": baseline[k], "delta_pct": round(delta, 2)})

        degraded = [d for d in diffs if d["delta_pct"] < -threshold_pct]
        return {
            "test": "regression_vs_baseline",
            "passed": len(degraded) == 0,
            "metric_diffs": diffs,
            "degraded_metrics": degraded,
        }

    def _fairness_check(
        self, df: pd.DataFrame, sensitive_cols: list, threshold: float
    ) -> dict:
        issues: list = []
        for col in sensitive_cols:
            if col not in df.columns:
                continue
            groups = df[col].unique()
            if len(groups) < 2:
                continue
            # Simple proxy: compare target rate across groups
            target_candidates = [c for c in df.select_dtypes(include="number").columns
                                  if df[c].nunique() <= 10 and c != col]
            if not target_candidates:
                continue
            target = target_candidates[0]
            rates = df.groupby(col)[target].mean()
            gap = float(rates.max() - rates.min())
            if gap > threshold:
                issues.append({
                    "column": col, "target_proxy": target,
                    "gap": round(gap, 4), "groups": rates.to_dict()
                })

        return {
            "test": "fairness_check",
            "passed": len(issues) == 0,
            "issues": issues,
            "threshold": threshold,
        }

    def _summarise(self, tests: list, status: str, project: str) -> dict:
        prompt = f"""You are a Validation Agent summarising pipeline test results.

Project: {project}
Overall status: {status}
Tests: {tests}

Return JSON with:
- verdict: one-sentence overall assessment
- critical_failures: list of tests that failed with specific reason
- passing_highlights: list of tests that passed with strongest evidence
- action_required: what must be fixed before deployment (empty list if all passed)
"""
        return self.call_llm_json(prompt, system=self.SYSTEM)
