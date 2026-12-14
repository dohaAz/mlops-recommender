import os
import json
import pickle
import logging

import numpy as np
import pandas as pd
import yaml
import mlflow
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_config():
    with open("configs/config.yaml") as f:
        return yaml.safe_load(f)


def train(config: dict):
    """Entraînement d'un modèle de recommandation basique (baseline)."""
    df = pd.read_csv(config["data"]["processed_path"])

    # Seed pour la reproductibilité
    seed = config.get("model", {}).get("seed", config.get("data", {}).get("random_seed", 42))

    # Split train/test
    train_df, test_df = train_test_split(
        df,
        test_size=config["data"]["test_size"],
        random_state=seed
    )
    test_df = test_df.copy()

    # Matrice user × film (préparée pour le futur SVD, pas utilisée par la baseline)
    train_matrix = train_df.pivot_table(
        index="user_id",
        columns="movie_id",
        values="rating_normalized",
        fill_value=0
    )

    # Baseline : la prédiction = la note moyenne du film
    movie_means = train_df.groupby("movie_id")["rating_normalized"].mean()

    # Évaluation sur le test
    test_df["predicted"] = test_df["movie_id"].map(movie_means).fillna(0.5)
    rmse = np.sqrt(mean_squared_error(test_df["rating_normalized"], test_df["predicted"]))
    logger.info(f"RMSE : {rmse:.4f}")

    # Sauvegarde du modèle et des métriques (pour DVC plus tard)
    os.makedirs("models", exist_ok=True)
    with open("models/recommender.pkl", "wb") as f:
        pickle.dump(movie_means, f)
    with open("models/metrics.json", "w") as f:
        json.dump({"rmse": float(rmse)}, f, indent=2)

    return rmse, movie_means


if __name__ == "__main__":
    mlflow.set_experiment("recommender-baseline")
    with mlflow.start_run(run_name="baseline-mean"):
        config = load_config()
        if "model" in config:
            mlflow.log_params(config["model"])
        rmse, model = train(config)
        mlflow.log_metric("rmse", rmse)
        logger.info("Run MLflow enregistré !")