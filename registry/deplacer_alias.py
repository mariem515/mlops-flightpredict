
import argparse

from mlflow.tracking import MlflowClient

from registry.register_model import (
    configure_registry,
    MODEL_NAME
)

ALIAS = "champion"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("version", type=int)
    args = parser.parse_args()

    configure_registry()
    client = MlflowClient()

    model_version = client.get_model_version(
        MODEL_NAME,
        str(args.version)
    )

    if model_version.status != "READY":
        raise RuntimeError("Modele non disponible.")

    client.set_registered_model_alias(
        name=MODEL_NAME,
        alias=ALIAS,
        version=str(args.version)
    )

    print("Alias attribue avec succes !")
    print(f"Modele : {MODEL_NAME}")
    print(f"Version : {args.version}")
    print(f"Alias : {ALIAS}")


if __name__ == "__main__":
    main()
