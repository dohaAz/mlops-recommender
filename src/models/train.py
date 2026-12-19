"""Entraînement d'un recommandeur SVD (collaborative filtering) sur MovieLens 1M.

Entrées  : data/processed/train.csv, data/processed/test.csv, configs/config.yaml
Sorties  : models/recommender.pkl, models/metrics.json
"""
import json
import logging
import os
import pickle

import numpy as np
import pandas as pd
import yaml
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_config(path="configs/config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def ndcg_at_k(recommended, relevant, k):
    """NDCG@k binaire : 1 si le film recommandé est pertinent, 0 sinon."""
    dcg = sum(1.0 / np.log2(i + 2) for i, m in enumerate(recommended[:k]) if m in relevant)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / idcg if idcg > 0 else 0.0


def train(config):
    model_cfg = config["model"]
    k = model_cfg["top_k"]
    n_factors = model_cfg["n_factors"]
    threshold = model_cfg["relevance_threshold"]
    np.random.seed(config.get("seed", 42))

    logger.info("Chargement des données...")
    train_df = pd.read_csv("data/processed/train.csv")
    test_df = pd.read_csv("data/processed/test.csv")

    # Index utilisateurs / films (uniquement ceux vus en train)
    user_ids = np.sort(train_df["user_id"].unique())
    movie_ids = np.sort(train_df["movie_id"].unique())
    user_idx = {u: i for i, u in enumerate(user_ids)}
    movie_idx = {m: j for j, m in enumerate(movie_ids)}

    rows = train_df["user_id"].map(user_idx).values
    cols = train_df["movie_id"].map(movie_idx).values
    ratings = train_df["rating"].values.astype(np.float32)

    # Centrage par la moyenne de chaque utilisateur
    user_means = train_df.groupby("user_id")["rating"].mean().reindex(user_ids).values.astype(np.float32)
    centered = ratings - user_means[rows]
    R = csr_matrix((centered, (rows, cols)), shape=(len(user_ids), len(movie_ids)))

    logger.info(f"SVD avec {n_factors} facteurs sur une matrice {R.shape}...")
    U, s, Vt = svds(R, k=n_factors)
    user_factors = (U * s).astype(np.float32)   # (n_users, n_factors)
    item_factors = Vt.astype(np.float32)        # (n_factors, n_movies)

    # Films déjà vus par chaque utilisateur en train (à exclure des recos)
    seen = train_df.groupby("user_id")["movie_id"].apply(set).to_dict()

    # --- Évaluation sur le test (users connus uniquement) ---
    logger.info("Évaluation...")
    test_known = test_df[test_df["user_id"].isin(user_idx) & test_df["movie_id"].isin(movie_idx)]

    # RMSE sur les couples (user, film) du test
    u_t = test_known["user_id"].map(user_idx).values
    m_t = test_known["movie_id"].map(movie_idx).values
    preds = user_means[u_t] + np.einsum("ij,ji->i", user_factors[u_t], item_factors[:, m_t])
    preds = np.clip(preds, 1, 5)
    rmse = float(np.sqrt(np.mean((preds - test_known["rating"].values) ** 2)))

    # Ranking : NDCG@k et Precision@k
    relevant_by_user = (
        test_known[test_known["rating"] >= threshold].groupby("user_id")["movie_id"].apply(set).to_dict()
    )
    ndcgs, precisions, all_recos = [], [], set()
    for u, relevant in relevant_by_user.items():
        i = user_idx[u]
        scores = user_factors[i] @ item_factors
        seen_cols = [movie_idx[m] for m in seen.get(u, ())]
        scores[seen_cols] = -np.inf
        top = np.argpartition(-scores, k)[:k]
        top = top[np.argsort(-scores[top])]
        recos = [movie_ids[j] for j in top]
        all_recos.update(recos)
        ndcgs.append(ndcg_at_k(recos, relevant, k))
        precisions.append(len(set(recos) & relevant) / k)

    metrics = {
        f"ndcg_at_{k}": float(np.mean(ndcgs)) if ndcgs else 0.0,
        f"precision_at_{k}": float(np.mean(precisions)) if precisions else 0.0,
        "rmse": rmse,
        "catalog_coverage": len(all_recos) / len(movie_ids),
        "n_eval_users": len(ndcgs),
        "n_factors": n_factors,
    }
    logger.info(f"Métriques : {metrics}")

    # --- Sauvegarde ---
    os.makedirs("models", exist_ok=True)
    model = {
        "user_factors": user_factors,
        "item_factors": item_factors,
        "user_means": user_means,
        "user_ids": user_ids,
        "movie_ids": movie_ids,
        "popular_movies": train_df["movie_id"].value_counts().index[:k].tolist(),  # fallback cold-start
    }
    with open("models/recommender.pkl", "wb") as f:
        pickle.dump(model, f)
    with open("models/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # --- Suivi MLflow (optionnel : ignoré si MLflow n'est pas installé) ---
    try:
        import mlflow

        mlflow.set_tracking_uri(config.get("mlflow", {}).get("tracking_uri", "sqlite:///mlflow.db"))
        mlflow.set_experiment(config.get("mlflow", {}).get("experiment_name", "mlops-recommender"))
        with mlflow.start_run():
            mlflow.log_params({"n_factors": n_factors, "top_k": k,
                               "test_size": config["data"]["test_size"]})
            mlflow.log_metrics({key: v for key, v in metrics.items() if isinstance(v, float)})
    except Exception as e:  # noqa: BLE001
        logger.warning(f"MLflow non utilisé : {e}")

    logger.info("Entraînement terminé !")
    return metrics


if __name__ == "__main__":
    config = load_config()
    print(train(config))