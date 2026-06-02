import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from skills.reporting_templates.templates import generate_executive_report, generate_model_comparison_table
from skills.auto_documentation.documentation import generate_data_dictionary, generate_pipeline_changelog
from .base_agent import BaseAgent


class ReportingAgent(BaseAgent):
    """
    Transforms technical results into actionable insights for the right audience.
    Produces executive report, technical report, and data dictionary.
    """

    SYSTEM = (
        "You are a Reporting Agent. "
        "Translate technical findings into clear, quantified business language. "
        "Every metric mentioned must be contextualised (is it good or bad?)."
    )

    def run(
        self,
        project_name: str,
        eda_report: dict | str,
        modeling_report: dict | str,
        validation_report: dict | str,
        context_report: dict | str | None = None,
        cleaned_file: str | None = None,
        output_dir: str = "outputs/reports/",
    ) -> dict:
        self._start()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        try:
            if isinstance(eda_report, str):
                eda_report = self.load_json(eda_report)
            if isinstance(modeling_report, str):
                modeling_report = self.load_json(modeling_report)
            if isinstance(validation_report, str):
                validation_report = self.load_json(validation_report)
            if isinstance(context_report, str) and context_report:
                context_report = self.load_json(context_report)

            exec_content = self._generate_executive_content(
                project_name, eda_report, modeling_report, validation_report
            )

            generate_executive_report(
                project_name=project_name,
                business_problem=exec_content.get("business_problem", ""),
                data_summary=exec_content.get("data_summary", {}),
                key_findings=exec_content.get("key_findings", []),
                business_impact=exec_content.get("business_impact", ""),
                confidence=exec_content.get("confidence", "MEDIUM"),
                next_steps=exec_content.get("next_steps", []),
                output_path=str(self.output_dir / "executive_report.md"),
            )

            # 2 — Technical report
            tech_report = self._generate_technical_report(
                project_name, eda_report, modeling_report, validation_report, context_report
            )
            (self.output_dir / "technical_report.md").write_text(tech_report, encoding="utf-8")

            # 3 — Model comparison table
            all_results = modeling_report.get("all_results", [])
            if all_results:
                comparison = generate_model_comparison_table(all_results)
                comparison.to_csv(
                    self.output_dir / "model_comparison.csv", index=False
                )

            # 4 — Data dictionary (if cleaned file provided)
            if cleaned_file:
                import pandas as pd
                df = pd.read_parquet(cleaned_file) if cleaned_file.endswith(".parquet") else pd.read_csv(cleaned_file)
                generate_data_dictionary(
                    df, dataset_name=project_name,
                    output_path=str(Path(output_dir).parent.parent / "docs" / "data_dictionary.md"),
                )

            # 5 — Pipeline changelog
            lineage_steps = (
                eda_report.get("profile", {}).get("lineage_steps") or
                modeling_report.get("transformations") or []
            )
            if lineage_steps:
                generate_pipeline_changelog(
                    lineage_steps, project_name=project_name,
                    output_path=str(Path(output_dir).parent.parent / "docs" / "pipeline_changelog.md"),
                )

            report = {
                "reports_dir": str(self.output_dir),
                "executive_report": str(self.output_dir / "executive_report.md"),
                "technical_report": str(self.output_dir / "technical_report.md"),
                "llm_exec_content": exec_content,
            }
            self.save_json(report, "reporting_summary.json")
            self._finish()
            return report

        except Exception as e:
            return self._fail(e)

    def _generate_executive_content(
        self, project_name: str, eda: dict, modeling: dict, validation: dict
    ) -> dict:
        key_insights = eda.get("eda_report", {}).get("key_insights", [])
        metrics = modeling.get("metrics", {})
        v_status = validation.get("overall_status", "UNKNOWN")

        prompt = f"""You are a Reporting Agent creating content for a C-level executive report.

Project: {project_name}
EDA key insights: {key_insights[:5]}
Best model: {modeling.get('best_model', 'N/A')}
Model metrics: {metrics}
Validation status: {v_status}
Acceptance: {modeling.get('acceptance', {}).get('passed', False)}

Return JSON with:
- business_problem: 2-sentence description of what was analysed
- data_summary: dict with keys rows, date_range, sources
- key_findings: list of 3-5 bullet points (quantified, plain language, no jargon)
- business_impact: 1 paragraph on actions and ROI
- confidence: "HIGH" | "MEDIUM" | "LOW" based on validation status and model quality
- next_steps: list of 3 dicts with keys: action, owner (use "TBD"), deadline (use "TBD")
"""
        return self.call_llm_json(prompt, system=self.SYSTEM, max_tokens=2000)

    def _generate_technical_report(
        self, project_name: str, eda: dict, modeling: dict,
        validation: dict, context: dict | None
    ) -> str:
        related_work = ""
        if context:
            papers = context.get("papers", [])[:5]
            related_work = "\n".join(
                f"- {p['title']} ({p.get('year', 'N/A')}) — {p.get('abstract', '')[:150]}"
                for p in papers
            )

        prompt = f"""You are a Reporting Agent. Write a complete technical report in Markdown.

Project: {project_name}

Data:
- Shape: {eda.get('profile', {}).get('shape', {})}
- Quality score: {eda.get('profile', {}).get('quality_score', 'N/A')}/100
- Key EDA findings: {eda.get('eda_report', {}).get('key_insights', [])[:3]}

Modeling:
- Best model: {modeling.get('best_model', 'N/A')}
- Metrics: {modeling.get('metrics', {})}
- Selection rationale: {modeling.get('llm_justification', {}).get('selection_rationale', 'N/A')}
- Suggested improvements: {modeling.get('llm_justification', {}).get('suggested_improvements', [])}

Validation:
- Status: {validation.get('overall_status', 'N/A')}
- Tests: {[t.get('test') + '=' + ('PASS' if t.get('passed') else 'FAIL') for t in validation.get('tests', [])]}

Related work from literature:
{related_work or 'Not available'}

Write a structured technical report with sections:
1. Problem Definition
2. Data
3. Methodology
4. Results
5. Failure Analysis / Limitations
6. Reproducibility Notes

Use Markdown headers. Be specific with numbers.
"""
        return self.call_llm(prompt, system=self.SYSTEM, max_tokens=4000)
