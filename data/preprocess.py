"""
Pipeline de preprocessing et séparation train/test pour FlightPredict.

Ce module :
1. Charge l'échantillon data/flight_delays_sample.csv.
2. Applique le feature engineering strictement pré-départ (zéro data leakage).
3. Effectue un split stratifié train/test (80% / 20%) dans data/processed/.
4. Fournit un ColumnTransformer scikit-learn réutilisable pour l'entraînement et l'API.
"""

from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = DATA_DIR / "processed"
SAMPLE_PATH = DATA_DIR / "flight_delays_sample.csv"

TARGET_COL = "DELAYED"

NUMERIC_FEATURES = [
    "MONTH",
    "DAY",
    "DAY_OF_WEEK",
    "DEP_HOUR",
    "DEP_MINUTE",
    "ARR_HOUR",
    "IS_WEEKEND",
    "SCHEDULED_TIME",
    "DISTANCE",
]

CATEGORICAL_FEATURES = [
    "AIRLINE",
    "ORIGIN_AIRPORT",
    "DESTINATION_AIRPORT",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Crée les variables explicatives disponibles avant le départ.
    Exclut ARRIVAL_DELAY pour éviter tout data leakage.
    """
    out = df.copy()

    # Extraction de l'heure et de la minute prévues (format HHMM)
    dep_hhmm = out["SCHEDULED_DEPARTURE"].fillna(0).astype(int)
    arr_hhmm = out["SCHEDULED_ARRIVAL"].fillna(0).astype(int)

    out["DEP_HOUR"] = (dep_hhmm // 100) % 24
    out["DEP_MINUTE"] = dep_hhmm % 100
    out["ARR_HOUR"] = (arr_hhmm // 100) % 24
    out["IS_WEEKEND"] = out["DAY_OF_WEEK"].isin([6, 7]).astype(int)

    cols_to_keep = FEATURE_COLUMNS + ([TARGET_COL] if TARGET_COL in out.columns else [])
    return out[cols_to_keep]


def build_preprocessor() -> ColumnTransformer:
    """Construit le ColumnTransformer scikit-learn pour le preprocessing."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )
    return preprocessor


def run_preprocessing(
    input_path: Path = SAMPLE_PATH,
    output_dir: Path = PROCESSED_DIR,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Charge les données, crée les features et sauvegarde train.csv et test.csv."""
    df = pd.read_csv(input_path)
    df_feat = engineer_features(df)

    train_df, test_df = train_test_split(
        df_feat,
        test_size=test_size,
        random_state=random_state,
        stratify=df_feat[TARGET_COL],
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train.csv"
    test_path = output_dir / "test.csv"

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    print(f"[OK] Train sauvegardé : {train_path} ({len(train_df):,} lignes, retard={train_df[TARGET_COL].mean()*100:.2f}%)")
    print(f"[OK] Test sauvegardé  : {test_path} ({len(test_df):,} lignes, retard={test_df[TARGET_COL].mean()*100:.2f}%)")
    return train_df, test_df


if __name__ == "__main__":
    run_preprocessing()
