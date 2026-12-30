
import mlflow.sklearn

from mlflow.tracking import MlflowClient

from registry.register_model import (
    configure_registry,
    MODEL_NAME
)

from training.train_models import (
    load_data,
    evaluate_model
)


def load_champion():
    configure_registry()

    model_uri = f"models:/{MODEL_NAME}@champion"

    return mlflow.sklearn.load_model(model_uri)


def main():
    model = load_champion()

    client = MlflowClient()

    version = client.get_model_version_by_alias(
        MODEL_NAME,
        "champion"
    )

    print("Champion charge avec succes !")
    print(f"Modele : {MODEL_NAME}")
    print(f"Version : {version.version}")

    _, X_test, _, y_test = load_data()

    print("\nExemple de predictions :")
    print(model.predict(X_test.head(5)))

    print("\nProbabilites de retard :")
    print(model.predict_proba(X_test.head(5))[:, 1])

    print("\nPerformances du Champion :")

    metrics = evaluate_model(model, X_test, y_test)

    for name, value in metrics.items():
        print(f"{name} : {value:.4f}")


if __name__ == "__main__":
    main()
