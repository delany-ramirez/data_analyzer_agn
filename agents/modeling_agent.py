import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import cross_validate, train_test_split

sys.path.insert(0, str(Path(__file__).parent.parent))

from skills.model_evaluation.evaluation import check_acceptance, evaluate_classifier, evaluate_regressor
from skills.experiment_tracking.tracking import ExperimentLogger
from .base_agent import BaseAgent


class ModelingAgent(BaseAgent):
    """
    Selects, trains and optimises the best model for the problem.
    Runs baseline + candidate models, cross-validates, and saves the winner.
    """

    SYSTEM = (
        "You are a Modeling Agent focused on selecting and evaluating ML models. "
        "Justify model selection with data-driven reasoning."
    )

    def run(
        self,
        file_path: str,
        target_col: str,
        task: str = "classification",
        model_path: str = "outputs/model.joblib",
        runs_dir: str = "runs/",
        output_dir: str = "outputs/",
        test_size: float = 0.2,
        random_state: int = 42,
    ) -> dict:
        self._start()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        try:
            self.logger.info(f"Loading features: {file_path}")
            df = pd.read_parquet(file_path) if file_path.endswith(".parquet") else pd.read_csv(file_path)
            X = df.drop(columns=[target_col])
            y = df[target_col]

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=random_state,
                stratify=y if task == "classification" else None,
            )

            candidates = self._build_candidates(task, random_state)
            results: list[dict] = []
            exp = ExperimentLogger(runs_dir)

            for name, model in candidates.items():
                self.logger.info(f"Training: {name}")
                cv = cross_validate(
                    model, X_train, y_train,
                    cv=5,
                    scoring=("roc_auc" if task == "classification" else "r2"),
                    return_train_score=False,
                )
                cv_mean = round(float(np.mean(cv["test_score"])), 4)
                cv_std = round(float(np.std(cv["test_score"])), 4)

                model.fit(X_train, y_train)
                if task == "classification":
                    y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
                    metrics = evaluate_classifier(y_test, model.predict(X_test), y_prob)
                else:
                    metrics = evaluate_regressor(y_test, model.predict(X_test))

                metrics["cv_mean"] = cv_mean
                metrics["cv_std"] = cv_std
                results.append({"model_name": name, "metrics": metrics, "model_obj": model})

            # Pick best by primary metric
            primary = "auc_roc" if task == "classification" else "r2"
            best = max(results, key=lambda r: r["metrics"].get(primary, 0))
            self.logger.info(f"Best model: {best['model_name']} ({primary}={best['metrics'].get(primary)})")

            # Retrain best on full train set
            best["model_obj"].fit(X_train, y_train)
            mp = Path(model_path)
            mp.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(best["model_obj"], mp)
            self.logger.info(f"Model saved: {mp}")

            # Log experiment
            exp.log_params({"model": best["model_name"], "task": task,
                            "n_features": X.shape[1], "n_train": len(X_train)})
            exp.log_metrics(best["metrics"])
            exp.log_artifact(str(mp), "best model")
            exp.save()

            # Acceptance check
            acceptance = check_acceptance(best["metrics"], task)

            justification = self._justify(results, best["model_name"], task, acceptance)

            report = {
                "best_model": best["model_name"],
                "model_path": str(mp),
                "metrics": best["metrics"],
                "acceptance": acceptance,
                "all_results": [
                    {"model_name": r["model_name"], "metrics": r["metrics"]}
                    for r in results
                ],
                "llm_justification": justification,
            }
            self.save_json(report, "modeling_report.json")
            self._finish()
            return report

        except Exception as e:
            return self._fail(e)

    @staticmethod
    def _build_candidates(task: str, seed: int) -> dict:
        if task == "classification":
            return {
                "Baseline_MostFrequent": DummyClassifier(strategy="most_frequent"),
                "LogisticRegression": LogisticRegression(max_iter=1000, random_state=seed),
                "RandomForest": RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1),
                "GradientBoosting": GradientBoostingClassifier(n_estimators=100, random_state=seed),
            }
        return {
            "Baseline_Mean": DummyRegressor(strategy="mean"),
            "LinearRegression": LinearRegression(),
            "RandomForest": RandomForestRegressor(n_estimators=100, random_state=seed, n_jobs=-1),
            "GradientBoosting": GradientBoostingRegressor(n_estimators=100, random_state=seed),
        }

    def _justify(
        self, results: list[dict], winner: str, task: str, acceptance: dict
    ) -> dict:
        summary = [
            {"model": r["model_name"], "metrics": r["metrics"]}
            for r in results
        ]
        prompt = f"""You are a Modeling Agent. Justify the model selection decision.

Task: {task}
All models evaluated: {summary}
Selected winner: {winner}
Acceptance check: {acceptance}

Return JSON with:
- selection_rationale: why this model was chosen (2-3 sentences)
- performance_vs_baseline: how much better than baseline
- risk_assessment: any concerns about overfitting, instability, etc.
- suggested_improvements: top 3 next steps to improve performance
"""
        return self.call_llm_json(prompt, system=self.SYSTEM)
