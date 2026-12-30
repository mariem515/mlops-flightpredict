
import joblib

from training.train_models import BASE_DIR
from registry.load_champion import load_champion


MODEL_DIR = BASE_DIR / "api" / "model"
MODEL_PATH = MODEL_DIR / "model.pkl"


def main():
    model = load_champion()

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(model, MODEL_PATH)

    print("Exportation reussie !")
    print(f"Modele sauvegarde : {MODEL_PATH}")


if __name__ == "__main__":
    main()
