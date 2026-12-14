# MLOps Recommender — Système de recommandation de films

Projet MLOps de bout en bout pour un système de recommandation de films basé sur le dataset **MovieLens 1M**.
Objectif : mettre en place une structure de projet professionnelle, un pipeline reproductible et le suivi des expériences avec MLflow.

## Prérequis
- Python 3.9+
- Git
- (Docker — pour les étapes de déploiement à venir)

## Structure du projet
```
mlops-recommender/
├── src/
│   ├── data/          # ingestion et nettoyage (load_data.py)
│   ├── features/      # transformation des données
│   ├── models/        # entraînement et évaluation (train.py)
│   ├── serving/       # API de prédiction (à venir)
│   └── monitoring/    # suivi en production (à venir)
├── data/
│   ├── raw/           # données brutes MovieLens (non versionnées)
│   ├── processed/     # données nettoyées
│   └── features/      # données prêtes pour le modèle
├── models/            # modèles entraînés et métriques
├── tests/             # tests unitaires et d'intégration
├── configs/           # config.yaml : paramètres du projet
├── notebooks/         # exploration
└── .github/workflows/ # CI/CD (GitHub Actions)
```

## Installation
```bash
git clone https://github.com/dohaAz/mlops-recommender.git
cd mlops-recommender
python3 -m venv venv
source venv/bin/activate        # Windows : venv\Scripts\activate
pip install -r requirements.txt
```

## Données
Dataset **MovieLens 1M** (GroupLens) : ~1 000 000 de notes (1 à 5) données par 6 040 utilisateurs sur 3 706 films.
Format de `ratings.dat` : `user_id::movie_id::rating::timestamp`

```bash
wget --no-check-certificate -P data/raw https://files.grouplens.org/datasets/movielens/ml-1m.zip
python -m zipfile -e data/raw/ml-1m.zip data/raw/
```

> Les données et les modèles ne sont pas versionnés dans Git (voir `.gitignore`) : ils seront gérés par DVC.

## Exécution du pipeline
À lancer depuis la racine du projet :
```bash
python src/data/load_data.py    # 1. chargement, suppression des doublons, normalisation → data/processed/
python src/models/train.py      # 2. entraînement de la baseline, calcul de la RMSE, log dans MLflow
mlflow ui                       # 3. visualisation sur http://127.0.0.1:5000
```

Les paramètres (chemins, taille du test, seed, hyperparamètres) se modifient dans `configs/config.yaml`, sans toucher au code.

## Modèle et résultats
**Baseline** : la note prédite pour un film est la moyenne des notes qu'il a reçues dans le jeu d'entraînement (0.5 pour un film inconnu).

| Modèle | RMSE (notes normalisées 0–1) |
|---|---|
| Baseline (moyenne par film) | **0.1965** |

Le run est enregistré dans MLflow (expérience `recommender-baseline`, run `baseline-mean`) avec ses paramètres et sa métrique.

## Technologies
Python · pandas · scikit-learn · MLflow · DVC · pytest · Git/GitHub
