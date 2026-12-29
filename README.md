
# FlightPredict - Flight Delay Prediction

## Présentation

FlightPredict est un projet MLOps permettant de prédire les retards
de vols à partir des informations disponibles avant le départ.

## Objectif

Développer un modèle de classification binaire :

- 0 : vol à l'heure ou retard inférieur à 15 minutes.
- 1 : retard à l'arrivée de 15 minutes ou plus.

## Dataset

2015 Flight Delays and Cancellations.

Source : https://www.kaggle.com/datasets/usdot/flight-delays

## Pipeline MLOps

Dataset → Preprocessing → Entraînement → MLflow Tracking
→ Model Registry → FastAPI → Tests → Docker → CI/CD → GHCR

## Technologies

- Python
- Pandas
- Scikit-learn
- MLflow
- FastAPI
- Pytest
- Docker et Docker Compose
- GitHub Actions
- GitHub Container Registry
- Jenkins

## Répartition du travail

| Tâche | Responsable |
|---|---|
| Initialisation Git et architecture | Mariem |
| Dataset et preprocessing | Syrine |
| Entraînement des modèles | Mariem |
| MLflow Tracking | Syrine |
| MLflow Model Registry | Mariem |
| API FastAPI | Syrine |
| Tests pytest | Mariem |
| Docker et Docker Compose | Syrine |
| GitHub Actions et GHCR | Mariem |
| Jenkins et webhook | Syrine |
| Documentation et présentation | Ensemble |

## Organisation Git

La branche develop contient la dernière version intégrée du projet.
Chaque fonctionnalité est développée dans une branche dédiée,
puis fusionnée dans develop après validation.

## Membres du binôme

- Mariem Attia
- Syrine Zmerli

École Polytechnique de Sousse - Module MLOps 2026-2027.
