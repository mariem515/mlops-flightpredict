
import os
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from sklearn.model_selection import train_test_split

from training.train_models import (
    BASE_DIR,
    RANDOM_STATE,
    build_models,
    build_pipeline,
    evaluate_model,
    load_data,
)


EXPERIMENT_NAME = "FlightPredict-Tracking"


def configure_mlflow(experiment_name: str = EXPERIMENT_NAME) -> None:
    """Configure l'URI de suivi MLflow et l'expérience cible."""
    default_uri = f"sqlite:///{(BASE_DIR / 'mlflow.db').as_posix()}"
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", default_uri)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)


def log_model_params(model_name: str, model) -> None:
    """Enregistre le nom du modèle et ses hyperparamètres dans le run actif."""
    mlflow.log_param("model_name", model_name)
    mlflow.log_param("random_state", RANDOM_STATE)
    for param_key, param_val in model.get_params().items():
        mlflow.log_param(f"clf__{param_key}", param_val)


def main() -> None:
    configure_mlflow()

    X_train, X_test, y_train, y_test = load_data()
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y_train,
    )

    models = build_models()
    validation_results = []
    input_example = X_fit.head(5)

    print("FlightPredict - Suivi MLflow manuel")

    for name, model in models.items():
        run_name = f"val_{name.lower().replace(' ', '_')}"
        with mlflow.start_run(run_name=run_name):
            mlflow.set_tag("stage", "validation")
            mlflow.set_tag("author", "SyrineZmerli")
            log_model_params(name, model)

            pipeline = build_pipeline(model)
            pipeline.fit(X_fit, y_fit)

            metrics = evaluate_model(pipeline, X_val, y_val)
            for metric_name, value in metrics.items():
                mlflow.log_metric(f"val_{metric_name}", value)

            signature = infer_signature(input_example, pipeline.predict(input_example))
            mlflow.sklearn.log_model(
                sk_model=pipeline,
                name="model",
                signature=signature,
                input_example=input_example,
                serialization_format="cloudpickle",
            )

            validation_results.append({"model": name, **metrics})
            print(f"[MLflow] {name} -> val_f1={metrics['f1_score']:.4f}, val_roc_auc={metrics['roc_auc']:.4f}")

    results_df = pd.DataFrame(validation_results).sort_values(by="f1_score", ascending=False)
    best_model_name = results_df.iloc[0]["model"]
    print(f"\nMeilleur modèle retenu : {best_model_name}")

    # Run final : réentraînement du meilleur modèle sur tout le jeu Train et évaluation sur Test
    best_run_name = f"best_{best_model_name.lower().replace(' ', '_')}_final"
    with mlflow.start_run(run_name=best_run_name):
        mlflow.set_tag("stage", "final_test")
        mlflow.set_tag("best_model", "true")
        mlflow.set_tag("author", "SyrineZmerli")

        best_model = models[best_model_name]
        log_model_params(best_model_name, best_model)

        final_pipeline = build_pipeline(best_model)
        final_pipeline.fit(X_train, y_train)

        test_metrics = evaluate_model(final_pipeline, X_test, y_test)
        for metric_name, value in test_metrics.items():
            mlflow.log_metric(f"test_{metric_name}", value)

        signature = infer_signature(input_example, final_pipeline.predict(input_example))
        mlflow.sklearn.log_model(
            sk_model=final_pipeline,
            name="model",
            signature=signature,
            input_example=input_example,
            serialization_format="cloudpickle",
        )

        print(f"[MLflow] Final {best_model_name} -> test_f1={test_metrics['f1_score']:.4f}, test_roc_auc={test_metrics['roc_auc']:.4f}")


if __name__ == "__main__":
    main()
