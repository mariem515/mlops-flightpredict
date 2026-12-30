
import mlflow

from training.train_mlflow import (
    configure_mlflow,
    EXPERIMENT_NAME
)

MODEL_NAME = "flightpredict-model"


def configure_registry():
    configure_mlflow()
    mlflow.set_registry_uri(
        mlflow.get_tracking_uri()
    )


def main():
    configure_registry()

    experiment = mlflow.get_experiment_by_name(
        EXPERIMENT_NAME
    )

    if experiment is None:
        raise RuntimeError("Experience MLflow introuvable.")

    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=(
            "tags.stage = 'final_test' AND "
            "tags.best_model = 'true' AND "
            "attributes.status = 'FINISHED'"
        ),
        output_format="list"
    )

    if not runs:
        raise RuntimeError(
            "Aucun run final trouve. "
            "Executez training.train_mlflow."
        )

    final_run = max(
        runs,
        key=lambda run: run.info.start_time
    )

    run_id = final_run.info.run_id
    model_name = final_run.data.params["model_name"]

    print(f"Modele selectionne : {model_name}")
    print(f"Run ID : {run_id}")

    logged_models = mlflow.search_logged_models(
        experiment_ids=[experiment.experiment_id],
        filter_string=f"source_run_id = '{run_id}'",
        output_format="list"
    )

    models = [
        model for model in logged_models
        if model.name == "model"
    ]

    if len(models) != 1:
        raise RuntimeError(
            "Impossible d'identifier un modele unique."
        )

    model_uri = f"models:/{models[0].model_id}"

    registered_model = mlflow.register_model(
        model_uri=model_uri,
        name=MODEL_NAME
    )

    print("\nModele enregistre avec succes !")
    print(f"Nom : {MODEL_NAME}")
    print(f"Version : {registered_model.version}")


if __name__ == "__main__":
    main()
