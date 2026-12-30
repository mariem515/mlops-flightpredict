"""
Script de récupération et d'échantillonnage du dataset FlightPredict.

Source : 2015 Flight Delays and Cancellations (US DOT / Kaggle)
https://www.kaggle.com/datasets/usdot/flight-delays

Ce script :
1. Télécharge le dataset complet via kagglehub (ou lit depuis data/raw/ s'il est déjà présent).
2. Filtre les vols annulés, déroutés et les anomalies (codes aéroports numériques d'octobre 2015).
3. Crée la variable cible binaire DELAYED (1 si ARRIVAL_DELAY >= 15 min, sinon 0).
4. Extrait un échantillon stratifié reproductible de 50 000 vols dans data/flight_delays_sample.csv
   ainsi que les tables de référence data/airlines.csv et data/airports.csv.
"""

from pathlib import Path
import shutil
import kagglehub
import pandas as pd


DATA_DIR = Path(__file__).resolve().parent
RAW_DIR = DATA_DIR / "raw"
SAMPLE_SIZE = 50_000
RANDOM_STATE = 42

# Colonnes nécessaires : uniquement des informations connues AVANT le départ + cible
USE_COLS = [
    "MONTH",
    "DAY",
    "DAY_OF_WEEK",
    "AIRLINE",
    "ORIGIN_AIRPORT",
    "DESTINATION_AIRPORT",
    "SCHEDULED_DEPARTURE",
    "SCHEDULED_TIME",
    "DISTANCE",
    "SCHEDULED_ARRIVAL",
    "ARRIVAL_DELAY",
    "DIVERTED",
    "CANCELLED",
]

DTYPES = {
    "MONTH": "int8",
    "DAY": "int8",
    "DAY_OF_WEEK": "int8",
    "AIRLINE": "str",
    "ORIGIN_AIRPORT": "str",
    "DESTINATION_AIRPORT": "str",
    "SCHEDULED_DEPARTURE": "int32",
    "SCHEDULED_TIME": "float32",
    "DISTANCE": "float32",
    "SCHEDULED_ARRIVAL": "int32",
    "ARRIVAL_DELAY": "float32",
    "DIVERTED": "int8",
    "CANCELLED": "int8",
}


def resolve_raw_dataset() -> Path:
    """Retourne le dossier contenant airlines.csv, airports.csv et flights.csv."""
    if (RAW_DIR / "flights.csv").exists():
        print(f"[INFO] Utilisation des fichiers locaux dans {RAW_DIR}")
        return RAW_DIR

    print("[INFO] Téléchargement du dataset usdot/flight-delays via kagglehub...")
    downloaded_path = Path(kagglehub.dataset_download("usdot/flight-delays"))
    print(f"[INFO] Dataset téléchargé dans : {downloaded_path}")
    return downloaded_path


def load_and_clean_flights(source_dir: Path, valid_airports: set[str]) -> pd.DataFrame:
    """Charge flights.csv par morceaux, nettoie les anomalies et crée la cible DELAYED."""
    flights_path = source_dir / "flights.csv"
    chunks = []

    print("[INFO] Lecture et filtrage de flights.csv...")
    for chunk in pd.read_csv(
        flights_path,
        usecols=USE_COLS,
        dtype=DTYPES,
        chunksize=500_000,
    ):
        # Exclure vols annulés, déroutés ou sans retard à l'arrivée / durée prévue
        chunk = chunk[
            (chunk["CANCELLED"] == 0)
            & (chunk["DIVERTED"] == 0)
            & chunk["ARRIVAL_DELAY"].notna()
            & chunk["SCHEDULED_TIME"].notna()
            & (chunk["SCHEDULED_TIME"] > 0)
            & (chunk["DISTANCE"] > 0)
        ]

        # Filtrer les codes aéroports numériques (anomalie connue d'octobre 2015 dans le dataset DOT)
        chunk = chunk[
            chunk["ORIGIN_AIRPORT"].isin(valid_airports)
            & chunk["DESTINATION_AIRPORT"].isin(valid_airports)
        ]

        chunk = chunk.drop(columns=["CANCELLED", "DIVERTED"])
        chunks.append(chunk)

    df = pd.concat(chunks, ignore_index=True)
    df["DELAYED"] = (df["ARRIVAL_DELAY"] >= 15).astype("int8")
    print(f"[INFO] Vols valides après nettoyage : {len(df):,}")
    return df


def create_stratified_sample(df: pd.DataFrame, n_samples: int, random_state: int) -> pd.DataFrame:
    """Extrait un échantillon stratifié par mois et classe cible DELAYED."""
    if len(df) <= n_samples:
        return df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)

    strata = df["MONTH"].astype(str) + "_" + df["DELAYED"].astype(str)
    frac = n_samples / len(df)

    sampled = (
        df.groupby(strata, group_keys=False)
        .sample(frac=frac, random_state=random_state)
        .sample(n=n_samples, random_state=random_state)
        .reset_index(drop=True)
    )
    return sampled


def main() -> None:
    source_dir = resolve_raw_dataset()

    # Copier les tables de référence dans data/
    airlines_src = source_dir / "airlines.csv"
    airports_src = source_dir / "airports.csv"
    shutil.copy2(airlines_src, DATA_DIR / "airlines.csv")
    shutil.copy2(airports_src, DATA_DIR / "airports.csv")

    airports_df = pd.read_csv(DATA_DIR / "airports.csv")
    valid_airports = set(airports_df["IATA_CODE"].dropna().astype(str))

    df_clean = load_and_clean_flights(source_dir, valid_airports)
    df_sample = create_stratified_sample(df_clean, SAMPLE_SIZE, RANDOM_STATE)

    output_path = DATA_DIR / "flight_delays_sample.csv"
    df_sample.to_csv(output_path, index=False)

    delay_rate = df_sample["DELAYED"].mean() * 100
    print(f"[OK] Échantillon sauvegardé : {output_path} ({len(df_sample):,} lignes)")
    print(f"[OK] Taux de retard (DELAYED=1) : {delay_rate:.2f}%")


if __name__ == "__main__":
    main()
