
import joblib

from sklearn.model_selection import train_test_split

from training.train_models import (
    BASE_DIR,
    RANDOM_STATE,
    load_data,
    build_models,
    build_pipeline,
    evaluate_model
)


MODEL_PATH = BASE_DIR / "api" / "model" / "model.pkl"


def main():

    print("FlightPredict - Entrainement CI/CD")

    X_train, _, y_train, _ = load_data()

    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y_train
    )

    models = build_models()
    scores = {}

    for name, model in models.items():

        print(f"\nEntrainement : {name}")

        pipeline = build_pipeline(model)
        pipeline.fit(X_fit, y_fit)

        metrics = evaluate_model(
            pipeline,
            X_val,
            y_val
        )

        scores[name] = metrics["f1_score"]

        print(f"F1-score : {scores[name]:.4f}")

    best_name = max(scores, key=scores.get)

    print(f"\nMeilleur modele : {best_name}")

    final_pipeline = build_pipeline(
        models[best_name]
    )

    final_pipeline.fit(X_train, y_train)

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(final_pipeline, MODEL_PATH)

    print(f"Modele sauvegarde : {MODEL_PATH}")
    print("Entrainement CI termine avec succes.")


if __name__ == "__main__":
    main()
