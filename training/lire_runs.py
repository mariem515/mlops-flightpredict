

import os

import mlflow

from training.train_models import BASE_DIR


EXPERIMENT_NAME = "FlightPredict-Tracking"


def compare_runs(experiment_name: str = EXPERIMENT_NAME) -> None:
    """Récupère et compare tous les runs MLflow de l'expérience donnée."""
    default_uri = f"sqlite:///{(BASE_DIR / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", default_uri))

    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        print(f"[ERREUR] Expérience introuvable : {experiment_name}")
        return

    runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])
    if runs.empty:
        print(f"[INFO] Aucun run trouvé dans {experiment_name}.")
        return

    preferred_cols = [
        "run_id",
        "tags.mlflow.runName",
        "tags.stage",
        "params.model_name",
        "metrics.val_accuracy",
        "metrics.val_precision",
        "metrics.val_recall",
        "metrics.val_f1_score",
        "metrics.val_roc_auc",
        "metrics.test_f1_score",
        "metrics.test_roc_auc",
    ]
    cols = [c for c in preferred_cols if c in runs.columns]
    summary = runs[cols].copy()

    sort_col = "metrics.val_f1_score" if "metrics.val_f1_score" in summary.columns else "metrics.test_f1_score"
    if sort_col in summary.columns:
        summary = summary.sort_values(by=sort_col, ascending=False)

    print(f"Comparaison des runs MLflow - {experiment_name}")
    print(summary.to_string(index=False))

    # Identifier le meilleur run de validation
    if "tags.stage" in runs.columns and "metrics.val_f1_score" in runs.columns:
        val_runs = runs[runs["tags.stage"] == "validation"].sort_values(
            by="metrics.val_f1_score", ascending=False
        )
        if not val_runs.empty:
            best = val_runs.iloc[0]
            print(
                f"\nMeilleur run de validation : {best.get('params.model_name')} "
                f"(run_id={best['run_id']}, val_f1={best['metrics.val_f1_score']:.4f}, "
                f"val_roc_auc={best['metrics.val_roc_auc']:.4f})"
            )


if __name__ == "__main__":
    compare_runs()
