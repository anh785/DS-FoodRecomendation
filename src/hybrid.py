"""Weighted Hybrid Recommendation combining Preference Score P and Nutrition Score N."""

from __future__ import annotations

from typing import Dict, Iterable, Sequence, Tuple

import numpy as np
import pandas as pd

from src.metrics import deterministic_tie_key, ndcg_at_k, precision_at_k, recall_at_k


def preference_score_from_rating(pred_ratings: Sequence[float], rating_min: float = 0.0, rating_max: float = 5.0) -> np.ndarray:
    """Normalize predicted ratings to [0, 1] via clipping and division by rating_max."""
    arr = np.asarray(pred_ratings, dtype=np.float64)
    return np.clip(arr, rating_min, rating_max) / float(rating_max)


def compute_hybrid_score(
    pref_score: Sequence[float],
    nutr_score: Sequence[float],
    alpha: float,
) -> np.ndarray:
    """
    Compute Weighted Hybrid score:
        H(u, i, g) = alpha * P(u, i) + (1 - alpha) * N_g(i) in [0, 1]
    """
    a = float(alpha)
    if not np.isfinite(a) or a < 0.0 or a > 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    p = np.asarray(pref_score, dtype=np.float64)
    n = np.asarray(nutr_score, dtype=np.float64)
    if p.shape != n.shape:
        raise ValueError(f"Shape mismatch: pref {p.shape} vs nutr {n.shape}")
    if a == 1.0:
        return np.clip(p, 0.0, 1.0)
    if a == 0.0:
        return np.clip(n, 0.0, 1.0)
    return np.clip(a * p + (1.0 - a) * n, 0.0, 1.0)


def evaluate_hybrid_ranking(
    df_eval: pd.DataFrame,
    score_col: str,
    nutr_col: str,
    user_col: str = "user_id",
    item_col: str = "food_id",
    rating_col: str = "rating",
    k_list: Iterable[int] = (5, 10, 20),
    k_top_ids: int = 10,
    relevance_threshold: float = 4.0,
    tie_break_seed: int = 42,
) -> Tuple[Dict[str, float], pd.DataFrame, pd.DataFrame]:
    """
    Evaluate Top-K ranking quality (NDCG@K, Precision@K, Recall@K) and
    Mean Nutrition Score@K under the unified held_out_rated protocol.

    Returns
    -------
    summary : dict
        User-averaged metrics across all users in df_eval.
    per_user_df : pd.DataFrame
        Per-user NDCG@K, Precision@K, Recall@K, and Mean Nutrition Score@K.
    top_k_df : pd.DataFrame
        Selected Top-`k_top_ids` rows (user_id, food_id, rank, score, nutr_score)
        for downstream raw nutrition and quality flag analysis.
    """
    k_tuple = tuple(sorted(set(int(k) for k in k_list)))
    work = df_eval[[user_col, item_col, rating_col, score_col, nutr_col]].copy()

    scores = work[score_col].to_numpy(dtype=np.float64)
    nutr = work[nutr_col].to_numpy(dtype=np.float64)
    ratings = work[rating_col].to_numpy(dtype=np.float64)

    if not np.isfinite(scores).all():
        raise ValueError(f"Non-finite values found in '{score_col}'.")
    if not np.isfinite(nutr).all():
        raise ValueError(f"Non-finite values found in '{nutr_col}'.")

    work["_rel"] = (ratings >= relevance_threshold).astype(np.int8)
    work["_tie"] = [
        deterministic_tie_key(u, i, seed=tie_break_seed)
        for u, i in zip(work[user_col].to_numpy(), work[item_col].to_numpy())
    ]

    work = work.sort_values(
        by=[user_col, score_col, "_tie", item_col],
        ascending=[True, False, True, True],
        kind="mergesort",
    )

    per_user_rows = []
    top_chunks = []
    for uid, grp in work.groupby(user_col, sort=True):
        rels = grp["_rel"].to_numpy()
        n_vals = grp[nutr_col].to_numpy(dtype=np.float64)
        row: Dict[str, float] = {
            user_col: int(uid),
            "n_candidates": int(len(rels)),
            "n_relevant": int(np.sum(rels)),
        }
        for k in k_tuple:
            eff_k = min(k, len(rels))
            row[f"ndcg@{k}"] = ndcg_at_k(rels, k)
            row[f"precision@{k}"] = precision_at_k(rels, k)
            row[f"recall@{k}"] = recall_at_k(rels, k)
            row[f"mean_nutr@{k}"] = float(np.mean(n_vals[:eff_k])) if eff_k > 0 else np.nan
        per_user_rows.append(row)

        top_sub = grp.iloc[:k_top_ids][[user_col, item_col, score_col, nutr_col]].copy()
        top_sub["rank"] = np.arange(1, len(top_sub) + 1)
        top_chunks.append(top_sub)

    per_user_df = pd.DataFrame(per_user_rows)
    top_k_df = pd.concat(top_chunks, ignore_index=True)

    summary: Dict[str, float] = {
        "n_interactions": float(len(work)),
        "n_users": float(len(per_user_df)),
        "coverage": 1.0,
    }
    for k in k_tuple:
        summary[f"ndcg@{k}"] = float(per_user_df[f"ndcg@{k}"].mean())
        summary[f"precision@{k}"] = float(per_user_df[f"precision@{k}"].mean())
        summary[f"recall@{k}"] = float(per_user_df[f"recall@{k}"].mean())
        summary[f"mean_nutr@{k}"] = float(per_user_df[f"mean_nutr@{k}"].mean())

    return summary, per_user_df, top_k_df
