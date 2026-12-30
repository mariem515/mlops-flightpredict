
from pathlib import Path
import json

import pandas as pd

from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

from data.preprocess import (
    build_preprocessor,
    FEATURE_COLUMNS,
    TARGET_COL
)


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
RANDOM_STATE = 42


def load_data():
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df[TARGET_COL]

    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df[TARGET_COL]

    return X_train, X_test, y_train, y_test


def build_models():
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=18,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
    }


def build_pipeline(model):
    return Pipeline([
        ("preprocessing", build_preprocessor()),
        ("classifier", clone(model))
    ])


def evaluate_model(pipeline, X, y):
    predictions = pipeline.predict(X)
    probabilities = pipeline.predict_proba(X)[:, 1]

    return {
        "accuracy": float(accuracy_score(y, predictions)),
        "precision": float(
            precision_score(y, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y, predictions, zero_division=0)
        ),
        "f1_score": float(
            f1_score(y, predictions, zero_division=0)
        ),
        "roc_auc": float(
            roc_auc_score(y, probabilities)
        )
    }


def main():

    print("=" * 60)
    print("FlightPredict - Entrainement des modeles")
    print("=" * 60)

    X_train, X_test, y_train, y_test = load_data()

    print(f"Donnees Train : {X_train.shape}")
    print(f"Donnees Test  : {X_test.shape}")
    print(f"Taux de retard Train : {y_train.mean():.2%}")
    print(f"Taux de retard Test  : {y_test.mean():.2%}")

    # Validation extraite uniquement du jeu Train
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y_train
    )

    models = build_models()
    results = []

    for name, model in models.items():

        print("\n" + "=" * 60)
        print(f"Entrainement : {name}")

        pipeline = build_pipeline(model)
        pipeline.fit(X_fit, y_fit)

        metrics = evaluate_model(
            pipeline,
            X_val,
            y_val
        )

        results.append({
            "model": name,
            **metrics
        })

        for metric, value in metrics.items():
            print(f"{metric} : {value:.4f}")

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(
        by="f1_score",
        ascending=False
    )

    print("\nComparaison sur la validation :")
    print(results_df.to_string(index=False))

    best_model_name = results_df.iloc[0]["model"]

    print(f"\nMeilleur modele : {best_model_name}")

    # Reentrainement du meilleur modele sur tout le Train
    final_pipeline = build_pipeline(models[best_model_name])
    final_pipeline.fit(X_train, y_train)

    # Evaluation finale sur le Test
    test_metrics = evaluate_model(
        final_pipeline,
        X_test,
        y_test
    )

    print("\nResultats finaux sur Test :")

    for metric, value in test_metrics.items():
        print(f"{metric} : {value:.4f}")

    print("\nMatrice de confusion :")
    print(
        confusion_matrix(
            y_test,
            final_pipeline.predict(X_test)
        )
    )

    report = {
        "validation_results": results,
        "best_model": best_model_name,
        "test_metrics": test_metrics
    }

    report_path = BASE_DIR / "docs" / "model_results.json"

    report_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    print(f"\nRapport sauvegarde : {report_path}")


if __name__ == "__main__":
    main()
