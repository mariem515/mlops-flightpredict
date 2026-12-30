

import os

import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split

from training.train_models import (
    BASE_DIR,
    RANDOM_STATE,
    build_models,
    build_pipeline,
    evaluate_model,
    load_data,
)


EXPERIMENT_NAME = "FlightPredict-Autolog"


def main() -> None:
    default_uri = f"sqlite:///{(BASE_DIR / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", default_uri))
    mlflow.set_experiment(EXPERIMENT_NAME)

    mlflow.sklearn.autolog(log_models=False)

    X_train, X_test, y_train, y_test = load_data()
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y_train,
    )

    models = build_models()

    print("FlightPredict - Suivi MLflow Autolog")

    for name, model in models.items():
        run_name = f"autolog_{name.lower().replace(' ', '_')}"
        with mlflow.start_run(run_name=run_name):
            mlflow.set_tag("mode", "autolog")
            mlflow.set_tag("author", "SyrineZmerli")

            pipeline = build_pipeline(model)
            pipeline.fit(X_fit, y_fit)

            val_metrics = evaluate_model(pipeline, X_val, y_val)
            test_metrics = evaluate_model(pipeline, X_test, y_test)

            for k, v in val_metrics.items():
                mlflow.log_metric(f"val_{k}", v)
            for k, v in test_metrics.items():
                mlflow.log_metric(f"test_{k}", v)

            print(
                f"[Autolog] {name} -> val_f1={val_metrics['f1_score']:.4f} | "
                f"test_f1={test_metrics['f1_score']:.4f}"
            )


if __name__ == "__main__":
    main()
