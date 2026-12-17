"""Unified evaluation metrics for rating prediction and Top-K ranking."""

from __future__ import annotations

import hashlib
from typing import Dict, Iterable, Sequence, Tuple

import numpy as np
import pandas as pd


def rmse(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Root Mean Squared Error."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def mae(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Mean Absolute Error."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    return float(np.mean(np.abs(yt - yp)))


def deterministic_tie_key(user_id: int, food_id: int, seed: int = 42) -> int:
    """Label-independent deterministic tie-breaking key from (seed, user_id, food_id)."""
    payload = f"{seed}:{int(user_id)}:{int(food_id)}".encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, byteorder="big", signed=False)


def ndcg_at_k(relevances: Sequence[int | float], k: int) -> float:
    """Binary NDCG@K. Returns 0.0 when there are no relevant items."""
    rel = np.asarray(relevances, dtype=np.float64)
    n_rel = int(np.sum(rel > 0))
    if n_rel == 0 or k <= 0 or len(rel) == 0:
        return 0.0
    top_k = rel[:k]
    discounts = 1.0 / np.log2(np.arange(2, len(top_k) + 2, dtype=np.float64))
    dcg = float(np.sum(top_k * discounts))
    ideal_len = min(k, n_rel)
    idcg = float(np.sum(1.0 / np.log2(np.arange(2, ideal_len + 2, dtype=np.float64))))
    return dcg / idcg if idcg > 0.0 else 0.0


def precision_at_k(relevances: Sequence[int | float], k: int) -> float:
    """Precision@K. Denominator is min(K, number of ranked candidates)."""
    rel = np.asarray(relevances, dtype=np.float64)
    if k <= 0 or len(rel) == 0:
        return 0.0
    eff_k = min(k, len(rel))
    return float(np.sum(rel[:eff_k] > 0) / eff_k)


def recall_at_k(relevances: Sequence[int | float], k: int) -> float:
    """Recall@K. Returns 0.0 when there are no relevant items."""
    rel = np.asarray(relevances, dtype=np.float64)
    n_rel = int(np.sum(rel > 0))
    if n_rel == 0 or k <= 0 or len(rel) == 0:
        return 0.0
    return float(np.sum(rel[:k] > 0) / n_rel)


def evaluate_predictions(
    df_eval: pd.DataFrame,
    score_col: str = "score",
    user_col: str = "user_id",
    item_col: str = "food_id",
    rating_col: str = "rating",
    k_list: Iterable[int] = (5, 10, 20),
    relevance_threshold: float = 4.0,
    is_rating_prediction: bool = True,
    rating_min: float = 0.0,
    rating_max: float = 5.0,
    tie_break_seed: int = 42,
    fallback_score: float | None = None,
) -> Tuple[Dict[str, float], pd.DataFrame]:
    """
    Evaluate Top-K ranking and (optionally) rating prediction under held_out_rated policy.

    Conventions:
    - Missing/NaN scores are never silently dropped: if fallback_score is given they are
      filled with fallback_score (and coverage is reported); otherwise ValueError is raised.
    - Rating predictions outside [rating_min, rating_max] are clipped before RMSE/MAE.
    - Ties in predicted score are broken deterministically via seeded hash, then item_id asc.
    - Users with 0 relevant items contribute 0.0 to NDCG@K and Recall@K.
    """
    k_tuple = tuple(sorted(set(int(k) for k in k_list)))
    work = df_eval[[user_col, item_col, rating_col, score_col]].copy()

    n_total = len(work)
    missing_mask = work[score_col].isna() | ~np.isfinite(work[score_col].to_numpy(dtype=np.float64))
    n_missing = int(missing_mask.sum())
    coverage = 1.0 - (n_missing / n_total) if n_total > 0 else 0.0

    if n_missing > 0:
        if fallback_score is None:
            raise ValueError(
                f"Found {n_missing} missing/non-finite predictions in '{score_col}' and no fallback_score provided."
            )
        work.loc[missing_mask, score_col] = float(fallback_score)

    scores = work[score_col].to_numpy(dtype=np.float64)
    ratings = work[rating_col].to_numpy(dtype=np.float64)

    summary: Dict[str, float] = {
        "n_interactions": float(n_total),
        "n_users": float(work[user_col].nunique()),
        "coverage": float(coverage),
        "n_missing_filled": float(n_missing),
    }

    if is_rating_prediction:
        out_of_range = int(np.sum((scores < rating_min) | (scores > rating_max)))
        clipped_scores = np.clip(scores, rating_min, rating_max)
        summary["rmse"] = rmse(ratings, clipped_scores)
        summary["mae"] = mae(ratings, clipped_scores)
        summary["n_clipped"] = float(out_of_range)
        rank_scores = clipped_scores
    else:
        summary["rmse"] = np.nan
        summary["mae"] = np.nan
        summary["n_clipped"] = 0.0
        rank_scores = scores

    work["_rank_score"] = rank_scores
    work["_rel"] = (ratings >= relevance_threshold).astype(np.int8)
    work["_tie"] = [
        deterministic_tie_key(u, i, seed=tie_break_seed)
        for u, i in zip(work[user_col].to_numpy(), work[item_col].to_numpy())
    ]

    # Sort once globally: user asc, score desc, tie hash asc, item_id asc
    work = work.sort_values(
        by=[user_col, "_rank_score", "_tie", item_col],
        ascending=[True, False, True, True],
        kind="mergesort",
    )

    per_user_rows = []
    for uid, grp in work.groupby(user_col, sort=True):
        rels = grp["_rel"].to_numpy()
        row: Dict[str, float] = {
            user_col: int(uid),
            "n_candidates": int(len(rels)),
            "n_relevant": int(np.sum(rels)),
        }
        for k in k_tuple:
            row[f"ndcg@{k}"] = ndcg_at_k(rels, k)
            row[f"precision@{k}"] = precision_at_k(rels, k)
            row[f"recall@{k}"] = recall_at_k(rels, k)
        per_user_rows.append(row)

    per_user_df = pd.DataFrame(per_user_rows)
    for k in k_tuple:
        summary[f"ndcg@{k}"] = float(per_user_df[f"ndcg@{k}"].mean())
        summary[f"precision@{k}"] = float(per_user_df[f"precision@{k}"].mean())
        summary[f"recall@{k}"] = float(per_user_df[f"recall@{k}"].mean())

    return summary, per_user_df
