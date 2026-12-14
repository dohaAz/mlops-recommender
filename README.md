# MLOps Recommender — Système de recommandation de films

Projet MLOps de recommandation de films basé sur le dataset MovieLens 1M.

## Structure
- `src/` : code du pipeline (data, features, models, serving, monitoring)
- `data/` : raw → processed → features (gérées par DVC)
- `configs/config.yaml` : paramètres du projet
- `tests/` : tests unitaires et d'intégration

## Installation
```bash
git clone https://github.com/dohaaz/mlops-recommender.git
cd mlops-recommender
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

## Données
```bash
wget -P data/raw https://files.grouplens.org/datasets/movielens/ml-1m.zip
python -m zipfile -e data/raw/ml-1m.zip data/raw/
```

## Exécution du pipeline
```bash
python src/data/load_data.py
python src/models/train.py
mlflow ui   # http://127.0.0.1:5000
```

## Résultats
Baseline (moyenne par film) : RMSE ≈ 0.19 (sur notes normalisées)