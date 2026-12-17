"""Synthetic Positive Control generator preserving interaction pairs and Train rating CDF."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd


def generate_positive_control_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    food_ids: np.ndarray,
    n_groups: int = 4,
    seed: int = 101,
) -> Tuple[Dict[str, pd.DataFrame], pd.Series, pd.Series]:
    """
    Generate synthetic ratings on the exact (user_id, food_id) pairs of Train/Val/Test.

    Mechanism:
    - Partition users and items into `n_groups` balanced hidden groups using `seed`.
    - Cyclic affinity: d(u, i) = (group_item[i] - group_user[u]) mod n_groups in {0, ..., n_groups-1}.
    - Independent uniform noise e ~ U[0, 1) per partition; latent quantile q = (d + e) / n_groups.
    - Map q onto the 11 discrete rating levels {0.0, 0.5, ..., 5.0} using the empirical CDF
      of REAL TRAIN ratings ONLY (never reading Validation or Test labels).

    Returns
    -------
    splits : dict with keys 'train', 'validation', 'test'
    user_groups : pd.Series mapping user_id -> hidden group (for diagnostic heatmap ONLY; never passed to models)
    item_groups : pd.Series mapping food_id -> hidden group (for diagnostic heatmap ONLY; never passed to models)
    """
    levels, counts = np.unique(train_df["rating"].to_numpy(dtype=np.float64), return_counts=True)
    cdf = np.cumsum(counts) / float(np.sum(counts))

    users = np.sort(train_df["user_id"].unique())
    items = np.sort(np.asarray(food_ids, dtype=np.int64))

    streams = np.random.SeedSequence(seed).spawn(5)
    u_groups = pd.Series(
        np.random.default_rng(streams[0]).permutation(np.arange(len(users)) % n_groups),
        index=users,
        name="user_group",
    )
    i_groups = pd.Series(
        np.random.default_rng(streams[1]).permutation(np.arange(len(items)) % n_groups),
        index=items,
        name="item_group",
    )

    splits: Dict[str, pd.DataFrame] = {}
    for (name, df), stream in zip(
        [("train", train_df), ("validation", val_df), ("test", test_df)],
        streams[2:],
    ):
        pairs = df[["user_id", "food_id"]].sort_values(["user_id", "food_id"]).reset_index(drop=True)
        affinity = (pairs["food_id"].map(i_groups).to_numpy() - pairs["user_id"].map(u_groups).to_numpy()) % n_groups
        noise = np.random.default_rng(stream).random(len(pairs))
        q = (affinity + noise) / float(n_groups)
        idx = np.clip(np.searchsorted(cdf, q, side="right"), 0, len(levels) - 1)
        splits[name] = pairs.assign(rating=levels[idx].astype(np.float64))

    return splits, u_groups, i_groups


def total_variation_distance(ratings_a: np.ndarray, ratings_b: np.ndarray) -> float:
    """Compute Total Variation distance = 0.5 * sum |p(r) - q(r)| between two discrete rating arrays."""
    levels = np.union1d(np.unique(ratings_a), np.unique(ratings_b))
    pa = np.array([(ratings_a == lv).mean() for lv in levels], dtype=np.float64)
    pb = np.array([(ratings_b == lv).mean() for lv in levels], dtype=np.float64)
    return float(0.5 * np.sum(np.abs(pa - pb)))
