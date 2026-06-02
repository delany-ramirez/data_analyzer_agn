"""
Pipeline Orchestrator Agent

Coordinates all agents in sequence with gate decisions:
  ResearchContext → DataQuality → DataCleaning → EDA
    → FeatureEngineering → Modeling → Validation → Reporting
    → ResearchContext (post-analysis)

Gate rules:
  - quality_score < 60 → HALT
  - validation BLOCKED → HALT
  - model doesn't beat baseline → loop back to FeatureEngineering (max 3 iterations)
"""

import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from .base_agent import BaseAgent
from .data_quality_agent import DataQualityAgent
from .data_cleaning_agent import DataCleaningAgent
from .eda_agent import EDAAgent
from .feature_engineering_agent import FeatureEngineeringAgent
from .modeling_agent import ModelingAgent
from .research_context_agent import ResearchContextAgent
from .reporting_agent import ReportingAgent
from .validation_agent import ValidationAgent


class PipelineStep:
    def __init__(self, name: str):
        self.name = name
        self.status: str = "pending"
        self.start: str | None = None
        self.end: str | None = None
        self.result: dict | None = None
        self.error: str | None = None

    def begin(self):
        self.status = "running"
        self.start = datetime.utcnow().isoformat()

    def complete(self, result: dict):
        self.status = result.get("status", "completed")
        self.end = datetime.utcnow().isoformat()
        self.result = result

    def fail(self, error: str):
        self.status = "failed"
        self.end = datetime.utcnow().isoformat()
        self.error = error

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "status": self.status,
            "start": self.start,
            "end": self.end,
            "error": self.error,
        }


class OrchestratorAgent(BaseAgent):
    """
    Coordinates the full data analysis pipeline.

    Usage:
        orch = OrchestratorAgent()
        summary = orch.run(
            project_name="Churn Prediction",
            file_path="data/customers.csv",
            target_col="churned",
            task="classification",
            domain="telecom",
            problem_type="churn prediction",
            description="Predict customers that will cancel in the next 30 days",
        )
    """

    MAX_FEATURE_LOOPS = 3

    def run(
        self,
        project_name: str,
        file_path: str,
        target_col: str,
        task: str = "classification",
        domain: str = "",
        problem_type: str = "",
        description: str = "",
        date_cols: list | None = None,
        sensitive_columns: list | None = None,
        output_dir: str = "outputs/",
        runs_dir: str = "runs/",
        research_dir: str = "research/",
        skip_research: bool = False,
    ) -> dict:
        self._start()
        self.output_dir = Path(output_dir)
        steps: list[PipelineStep] = []
        pipeline_start = datetime.utcnow()

        def log_step(name: str) -> PipelineStep:
            s = PipelineStep(name)
            steps.append(s)
            s.begin()
            self.logger.info(f"\n{'─'*50}")
            self.logger.info(f"▶ Step: {name}")
            return s

        def halt(reason: str) -> dict:
            self.logger.error(f"🛑 PIPELINE HALTED: {reason}")
            return self._build_summary(
                project_name, steps, "HALTED", pipeline_start, halt_reason=reason
            )

        # ── Step 0: Research (pre-analysis) ──────────────────────────
        context_report: dict | None = None
        if not skip_research and domain and problem_type:
            s = log_step("research_pre_analysis")
            try:
                import pandas as pd
                df_cols = pd.read_csv(file_path, nrows=1).columns.tolist()
                agent = ResearchContextAgent(llm_client=self.client, output_dir=output_dir)
                context_report = agent.run(
                    domain=domain, problem_type=problem_type,
                    description=description, columns=df_cols,
                    output_dir=research_dir,
                )
                s.complete(context_report)
                if context_report.get("benchmarks"):
                    b = context_report["benchmarks"]
                    self.logger.info(
                        f"📚 Benchmark loaded: {b.get('metric')} SOTA={b.get('sota_value')}"
                    )
            except Exception as e:
                s.fail(str(e))
                self.logger.warning(f"Research step failed (non-blocking): {e}")

        # ── Step 1: Data Quality ──────────────────────────────────────
        s = log_step("data_quality")
        try:
            qa_agent = DataQualityAgent(llm_client=self.client, output_dir=output_dir)
            quality_report = qa_agent.run(
                file_path=file_path, target_col=target_col, output_dir=output_dir
            )
            s.complete(quality_report)
        except Exception as e:
            s.fail(str(e))
            return halt(f"DataQualityAgent failed: {e}")

        score = quality_report.get("quality_score", 0)
        if score < 60:
            return halt(
                f"Quality score {score}/100 is below threshold 60. "
                "Human review required before proceeding."
            )

        # ── Step 2: Data Cleaning ─────────────────────────────────────
        cleaned_file = str(Path(output_dir) / "cleaned_data.parquet")
        s = log_step("data_cleaning")
        try:
            clean_agent = DataCleaningAgent(llm_client=self.client, output_dir=output_dir)
            cleaning_report = clean_agent.run(
                file_path=file_path,
                quality_report=quality_report,
                output_path=cleaned_file,
                output_dir=output_dir,
            )
            s.complete(cleaning_report)
        except Exception as e:
            s.fail(str(e))
            return halt(f"DataCleaningAgent failed: {e}")

        # ── Step 3: EDA ───────────────────────────────────────────────
        s = log_step("eda")
        try:
            eda_agent = EDAAgent(llm_client=self.client, output_dir=output_dir)
            eda_report = eda_agent.run(
                file_path=cleaned_file,
                target_col=target_col,
                date_col=date_cols[0] if date_cols else None,
                output_dir=output_dir,
            )
            s.complete(eda_report)
        except Exception as e:
            s.fail(str(e))
            return halt(f"EDAAgent failed: {e}")

        # ── Step 4+: Feature Engineering + Modeling loop ─────────────
        feature_file = str(Path(output_dir) / "features.parquet")
        modeling_report: dict = {}
        validation_report: dict = {}

        for iteration in range(1, self.MAX_FEATURE_LOOPS + 1):
            self.logger.info(f"\n🔄 Feature Engineering loop {iteration}/{self.MAX_FEATURE_LOOPS}")

            # Feature Engineering
            s = log_step(f"feature_engineering_iter{iteration}")
            try:
                fe_agent = FeatureEngineeringAgent(llm_client=self.client, output_dir=output_dir)
                fe_report = fe_agent.run(
                    file_path=cleaned_file,
                    target_col=target_col,
                    task=task,
                    date_cols=date_cols,
                    context_report=context_report,
                    output_dir=output_dir,
                    output_path=feature_file,
                )
                s.complete(fe_report)
            except Exception as e:
                s.fail(str(e))
                return halt(f"FeatureEngineeringAgent failed: {e}")

            # Modeling
            s = log_step(f"modeling_iter{iteration}")
            try:
                model_agent = ModelingAgent(llm_client=self.client, output_dir=output_dir)
                modeling_report = model_agent.run(
                    file_path=feature_file,
                    target_col=target_col,
                    task=task,
                    model_path=str(Path(output_dir) / "model.joblib"),
                    runs_dir=runs_dir,
                    output_dir=output_dir,
                )
                s.complete(modeling_report)
            except Exception as e:
                s.fail(str(e))
                return halt(f"ModelingAgent failed: {e}")

            # Check if model beats baseline
            acceptance = modeling_report.get("acceptance", {})
            if acceptance.get("passed", False):
                self.logger.info(f"✅ Model accepted on iteration {iteration}")
                break

            if iteration == self.MAX_FEATURE_LOOPS:
                self.logger.warning(
                    f"Model did not reach acceptance after {self.MAX_FEATURE_LOOPS} iterations"
                )
                break

            self.logger.info(
                f"⚠️  Model not accepted — looping back to Feature Engineering "
                f"(iteration {iteration + 1})"
            )

        # ── Step 5: Validation ────────────────────────────────────────
        s = log_step("validation")
        try:
            val_agent = ValidationAgent(llm_client=self.client, output_dir=output_dir)
            validation_report = val_agent.run(
                cleaned_file=cleaned_file,
                modeling_report=modeling_report,
                project_name=project_name,
                sensitive_columns=sensitive_columns,
                output_dir=output_dir,
            )
            s.complete(validation_report)
        except Exception as e:
            s.fail(str(e))
            return halt(f"ValidationAgent failed: {e}")

        if validation_report.get("overall_status") == "BLOCKED":
            return halt(
                "Validation BLOCKED. Fix critical failures before deployment. "
                f"Failures: {[t for t in validation_report.get('tests', []) if not t.get('passed')]}"
            )

        # ── Step 6: Reporting ─────────────────────────────────────────
        s = log_step("reporting")
        try:
            rep_agent = ReportingAgent(llm_client=self.client, output_dir=output_dir)
            reporting_report = rep_agent.run(
                project_name=project_name,
                eda_report=eda_report,
                modeling_report=modeling_report,
                validation_report=validation_report,
                context_report=context_report,
                cleaned_file=cleaned_file,
                output_dir=str(Path(output_dir) / "reports"),
            )
            s.complete(reporting_report)
        except Exception as e:
            s.fail(str(e))
            self.logger.warning(f"Reporting failed (non-blocking): {e}")

        # ── Step 7: Research post-analysis ───────────────────────────
        if not skip_research and context_report:
            s = log_step("research_post_analysis")
            try:
                ra = ResearchContextAgent(llm_client=self.client, output_dir=output_dir)
                post = ra.run_post_analysis(
                    our_metrics=modeling_report.get("metrics", {}),
                    context_report=context_report,
                    output_dir=research_dir,
                )
                s.complete(post)
            except Exception as e:
                s.fail(str(e))
                self.logger.warning(f"Post-analysis research failed (non-blocking): {e}")

        summary = self._build_summary(project_name, steps, "SUCCESS", pipeline_start)
        self.save_json(summary, "orchestration_summary.json")
        self._finish()
        return summary

    def _build_summary(
        self,
        project_name: str,
        steps: list[PipelineStep],
        final_status: str,
        pipeline_start: datetime,
        halt_reason: str | None = None,
    ) -> dict:
        end = datetime.utcnow()
        total_s = (end - pipeline_start).total_seconds()
        run_steps = [s for s in steps if s.status != "pending"]
        issues = [s.name for s in run_steps if s.status in ("failed", "blocked")]

        summary = {
            "project": project_name,
            "final_status": final_status,
            "total_runtime_s": round(total_s, 1),
            "started_at": pipeline_start.isoformat(),
            "finished_at": end.isoformat(),
            "agents_run": len(run_steps),
            "issues": issues,
            "steps": [s.to_dict() for s in steps],
        }
        if halt_reason:
            summary["halt_reason"] = halt_reason

        self.logger.info(f"\n{'='*50}")
        self.logger.info(f"PIPELINE {final_status}")
        self.logger.info(f"Total runtime: {total_s:.1f}s | Steps: {len(run_steps)}")
        if issues:
            self.logger.info(f"Issues: {issues}")
        return summary
