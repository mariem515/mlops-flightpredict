# Réflexions sur le projet FlightPredict

## Étape 2 - Dataset, EDA et Preprocessing 

### 1. Choix du jeu de données et échantillonnage
- **Source** : *2015 Flight Delays and Cancellations* (US Department of Transportation via Kaggle `usdot/flight-delays`).
- Le fichier brut `flights.csv` contient ~5,8 millions de lignes (~592 Mo), ce qui dépasse la limite recommandée pour GitHub.
- Solution adoptée : `data/prepare_data.py` télécharge le dataset via `kagglehub`, nettoie les anomalies et extrait un **échantillon stratifié reproductible de 50 000 vols** (`data/flight_delays_sample.csv`) selon le mois et la classe cible `DELAYED`.

### 2. Qualité des données et prévention du Data Leakage
- **Exclusion des vols annulés et déroutés** (`CANCELLED == 1`, `DIVERTED == 1`) ainsi que des lignes sans `ARRIVAL_DELAY` ou `SCHEDULED_TIME`.
- **Anomalie d'octobre 2015** : dans le dataset DOT 2015, les codes d'aéroports d'octobre utilisent des identifiants numériques à 5 chiffres au lieu des codes IATA à 3 lettres. Nous avons filtré sur les codes IATA valides présents dans `data/airports.csv`.
- **Prévention du Data Leakage** : seules les variables connues **avant le départ** sont conservées (`MONTH`, `DAY`, `DAY_OF_WEEK`, `DEP_HOUR`, `DEP_MINUTE`, `ARR_HOUR`, `IS_WEEKEND`, `SCHEDULED_TIME`, `DISTANCE`, `AIRLINE`, `ORIGIN_AIRPORT`, `DESTINATION_AIRPORT`). Les variables post-départ (`DEPARTURE_DELAY`, `TAXI_OUT`, `AIR_TIME`, `ARRIVAL_DELAY`, etc.) sont exclues de l'entraînement.

### 3. Preprocessing et séparation Train / Test
- Split stratifié **80 % train / 20 % test** (`random_state=42`) sauvegardé dans `data/processed/train.csv` et `data/processed/test.csv`.
- Pipeline scikit-learn réutilisable (`build_preprocessor()` dans `data/preprocess.py`) :
  - Variables numériques : imputation médiane + `StandardScaler`.
  - Variables catégorielles : imputation par le mode + `OneHotEncoder(handle_unknown="ignore")`.
- Ce pipeline pourra être directement intégré par Mariem lors de l'entraînement des modèles (étape 3) puis réutilisé dans l'API FastAPI.

## Étape 4 - Suivi MLflow Tracking 

### 1. Architecture du suivi des expériences
- **`training/train_mlflow.py`** : réutilise `load_data()`, `build_models()`, `build_pipeline()` et `evaluate_model()` de `training/train_models.py` pour enregistrer manuellement chaque essai (hyperparamètres, métriques de validation, signature et modèle scikit-learn) dans l'expérience `FlightPredict-Tracking`, puis logge un run final du meilleur modèle réentraîné sur tout `Train` et évalué sur `Test`.
- **`training/train_autolog.py`** : démontre la capture automatique avec `mlflow.sklearn.autolog()` dans l'expérience `FlightPredict-Autolog`.
- **`training/lire_runs.py`** : interroge le tracking store via `mlflow.search_runs()` pour comparer les runs et identifier le meilleur modèle.

### 2. Bonnes pratiques Git & MLOps
- L'URI MLflow utilise la variable d'environnement `MLFLOW_TRACKING_URI` si elle est définie, avec un repli local sur `sqlite:///mlflow.db` (exclu de Git via `.gitignore`).
- Aucun artefact binaire volumineux ni dossier `mlruns/` ou `mlflow.db` n'est versionné dans Git.

## Étape 6 — Développement de l'API FastAPI (Syrine Zmerli)

### Exposition du modèle champion
- **`api/app.py`** : API REST FastAPI exposant `GET /health` et `POST /predict` (plus `GET /` et la documentation Swagger `/docs`).
- **Validation des entrées** : schéma Pydantic `FlightFeatures` contrôlant les bornes des variables temporelles (`MONTH`, `DAY`, `DAY_OF_WEEK`, `DEP_HOUR`, `DEP_MINUTE`, `ARR_HOUR`, `IS_WEEKEND`), la positivité de `SCHEDULED_TIME` et `DISTANCE`, ainsi que la normalisation des codes IATA (`AIRLINE`, `ORIGIN_AIRPORT`, `DESTINATION_AIRPORT`).
- **Chargement du modèle** : lecture du pipeline complet `api/model/model.pkl` (surchargeable via la variable d'environnement `MODEL_PATH`), avec réponse HTTP 503 propre si le fichier est absent.

## Étape 8 — Conteneurisation Docker et Docker Compose (Syrine Zmerli)

### Architecture des conteneurs
- **`.dockerignore`** : exclut `.git`, `.venv`, `mlruns/`, `mlflow.db`, les notebooks et les caches pour alléger le contexte de build tout en conservant `api/model/model.pkl`.
- **`docker/Dockerfile`** : image Python 3.12 slim exposant le port 8000 avec `uvicorn api.app:app` et un `HEALTHCHECK` sur `/health`.
- **`docker/docker-compose.yml`** : orchestre en une commande les services `mlflow` (port 5000, stockage persistant via le volume `mlflow_data`) et `api` (port 8000).

## Étape 10 — Pipeline Jenkins et Webhook GitHub (Syrine Zmerli)

### Équivalence avec GitHub Actions
- **`Jenkinsfile`** : reproduit les mêmes étapes que `.github/workflows/ci.yml` (installation des dépendances, entraînement et export du modèle via `ci/entrainer_ci.py`, tests `pytest tests/ -v`, construction et validation du conteneur Docker sur `/health` et `/predict`, puis publication sur GHCR pour la branche `develop`).
- **Déclenchement par webhook** : configuré via `triggers { githubPush() }` afin que chaque push sur GitHub déclenche automatiquement le pipeline Jenkins.
- **Gestion des secrets** : l'authentification GHCR passe uniquement par `withCredentials` (`ghcr-credentials`), sans aucun jeton dans le dépôt.
