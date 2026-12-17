"""Content-based Filtering (Memory-based CBF and Model-based Ridge CBF) for ViFoodRec."""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import normalize

TEXT_FIELDS = ("dish_name", "description", "ingredients", "cooking_method", "dish_tags", "dish_type")


def clean_vi_text(value: Any) -> str:
    """Normalize Vietnamese text (NFC, lowercase, collapse whitespace)."""
    if pd.isna(value):
        return ""
    return " ".join(unicodedata.normalize("NFC", str(value)).casefold().split())


def format_field_doc(field: str, value: Any) -> str:
    """Format catalog field document; treat dish_type as atomic category token."""
    text = clean_vi_text(value)
    if field == "dish_type":
        return "cat_" + re.sub(r"\W+", "_", text) if text else ""
    return text


def build_item_tfidf_matrix(
    foods_df: pd.DataFrame,
    field_weights: Dict[str, float],
    ngram_range: Tuple[int, int] = (1, 2),
    min_df: int = 2,
    max_features: int = 12000,
) -> Tuple[np.ndarray, sparse.csr_matrix, Dict[str, Any]]:
    """
    Build L2-normalized multi-field TF-IDF item matrix strictly from catalog metadata.

    Each field is vectorized and L2-normalized independently before weighting by sqrt(w_f),
    so long text fields (e.g., cooking_method) do not dominate concise fields (e.g., dish_name).
    """
    catalog = foods_df.sort_values("food_id").reset_index(drop=True)
    food_ids = catalog["food_id"].to_numpy(dtype=np.int64)

    active = {f: float(w) for f, w in field_weights.items() if w > 0}
    total_w = sum(active.values())
    norm_weights = {f: w / total_w for f, w in active.items()}

    blocks = []
    block_dims = {}
    for field, w in norm_weights.items():
        docs = [format_field_doc(field, v) for v in catalog[field].tolist()]
        if field == "dish_type":
            vec = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", ngram_range=(1, 1), min_df=1, dtype=np.float64)
        else:
            vec = TfidfVectorizer(
                token_pattern=r"(?u)\b\w+\b",
                ngram_range=ngram_range,
                min_df=min_df,
                max_features=max_features,
                dtype=np.float64,
            )
        X_f = normalize(vec.fit_transform(docs).tocsr(), norm="l2", copy=False)
        block_dims[field] = int(X_f.shape[1])
        blocks.append(X_f * np.sqrt(w))

    X = sparse.hstack(blocks, format="csr")
    X = normalize(X, norm="l2", copy=False)
    X.sort_indices()

    n_rows, n_cols = X.shape
    stats = {
        "n_items": int(n_rows),
        "n_features": int(n_cols),
        "nnz": int(X.nnz),
        "sparsity": float(1.0 - X.nnz / max(1, n_rows * n_cols)),
        "empty_rows": int((X.getnnz(axis=1) == 0).sum()),
        "block_dims": block_dims,
        "weights": norm_weights,
    }
    return food_ids, X, stats


def compute_content_similarity(X: sparse.csr_matrix, block_size: int = 512) -> np.ndarray:
    """Compute dense (n_items, n_items) cosine similarity matrix from L2-normalized features."""
    n = X.shape[0]
    sim = np.empty((n, n), dtype=np.float64)
    Xt = X.T.tocsc()
    for lo in range(0, n, block_size):
        hi = min(lo + block_size, n)
        sim[lo:hi] = np.clip((X[lo:hi] @ Xt).toarray(), 0.0, 1.0)
    np.fill_diagonal(sim, 0.0)
    return sim


class MemoryCBF:
    """Memory-based Content-based Filtering using Top-K similar items in user Train history."""

    def __init__(
        self,
        k: int = 20,
        prediction: str = "weighted_avg",
        fallback: str = "global_mean",
    ) -> None:
        if prediction not in ("weighted_avg", "item_mean_centered"):
            raise ValueError(f"Unsupported prediction mode: {prediction}")
        self.k = int(k)
        self.prediction = prediction
        self.fallback = fallback

    def fit(
        self,
        train_df: pd.DataFrame,
        food_ids: np.ndarray,
        sim_matrix: np.ndarray,
    ) -> "MemoryCBF":
        self.food_ids_ = np.asarray(food_ids, dtype=np.int64)
        self.i2idx_ = {int(fid): idx for idx, fid in enumerate(self.food_ids_)}
        self.sim_matrix_ = sim_matrix

        self.global_mean_ = float(train_df["rating"].mean())
        self.user_means_ = train_df.groupby("user_id")["rating"].mean().to_dict()
        self.item_means_ = train_df.groupby("food_id")["rating"].mean().to_dict()

        self.user_history_ = {}
        for uid, grp in train_df.groupby("user_id", sort=True):
            idx = np.array([self.i2idx_[int(f)] for f in grp["food_id"].to_numpy()], dtype=np.int64)
            r = grp["rating"].to_numpy(dtype=np.float64)
            im = np.array([self.item_means_.get(int(f), self.global_mean_) for f in grp["food_id"].to_numpy()], dtype=np.float64)
            self.user_history_[int(uid)] = (idx, r, im)
        return self

    def _fallback_val(self, uid: int, fid: int) -> float:
        if self.fallback == "global_mean":
            return self.global_mean_
        if self.fallback == "user_mean":
            return float(self.user_means_.get(uid, self.global_mean_))
        if self.fallback == "item_mean":
            return float(self.item_means_.get(fid, self.global_mean_))
        raise ValueError(f"Unsupported fallback: {self.fallback}")

    def predict_with_diagnostics(self, pairs_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        n = len(pairs_df)
        preds = np.empty(n, dtype=np.float64)
        fb_mask = np.zeros(n, dtype=bool)

        df_idx = pd.DataFrame({
            "pos": np.arange(n),
            "u": pairs_df["user_id"].to_numpy(),
            "i": pairs_df["food_id"].to_numpy(),
        })
        for uid, grp in df_idx.groupby("u", sort=False):
            uid_int = int(uid)
            positions = grp["pos"].to_numpy()
            fids = grp["i"].to_numpy()

            if uid_int not in self.user_history_:
                for p, fid in zip(positions, fids):
                    preds[p] = self._fallback_val(uid_int, int(fid))
                    fb_mask[p] = True
                continue

            h_idx, h_r, h_im = self.user_history_[uid_int]
            h_vals = h_r if self.prediction == "weighted_avg" else (h_r - h_im)

            known = np.array([int(f) in self.i2idx_ for f in fids], dtype=bool)
            if not np.all(known):
                for p, fid in zip(positions[~known], fids[~known]):
                    preds[p] = self._fallback_val(uid_int, int(fid))
                    fb_mask[p] = True

            k_pos = positions[known]
            k_fids = fids[known]
            k_it = np.array([self.i2idx_[int(f)] for f in k_fids], dtype=np.int64)
            if len(k_it) == 0:
                continue

            W = self.sim_matrix_[np.ix_(k_it, h_idx)]
            if W.shape[1] > self.k:
                top_cols = np.argpartition(W, -self.k, axis=1)[:, -self.k:]
                row_idx = np.arange(len(k_it))[:, None]
                W_top = W[row_idx, top_cols]
                V_top = h_vals[top_cols]
                num = np.sum(W_top * V_top, axis=1)
                denom = np.sum(W_top, axis=1)
            else:
                num = W @ h_vals
                denom = np.sum(W, axis=1)

            valid = denom > 1e-12
            agg = np.divide(num, denom, out=np.zeros_like(num), where=valid)
            if self.prediction == "weighted_avg":
                base = np.zeros(len(k_it), dtype=np.float64)
            else:
                base = np.array([self.item_means_.get(int(f), self.global_mean_) for f in k_fids], dtype=np.float64)

            pred_vec = base + agg
            for idx_local, (p, fid) in enumerate(zip(k_pos, k_fids)):
                if valid[idx_local]:
                    preds[p] = pred_vec[idx_local]
                else:
                    preds[p] = self._fallback_val(uid_int, int(fid))
                    fb_mask[p] = True

        return preds, fb_mask

    def predict(self, pairs_df: pd.DataFrame) -> np.ndarray:
        return self.predict_with_diagnostics(pairs_df)[0]


class RidgeCBF:
    """Model-based Content-based Filtering: per-user Ridge Regression on item content features."""

    def __init__(
        self,
        alpha: float = 10.0,
        fit_intercept: bool = True,
        tol: float = 1e-5,
        max_iter: int = 500,
    ) -> None:
        self.alpha = float(alpha)
        self.fit_intercept = bool(fit_intercept)
        self.tol = float(tol)
        self.max_iter = int(max_iter)

    def fit(
        self,
        train_df: pd.DataFrame,
        food_ids: np.ndarray,
        X_features: sparse.csr_matrix,
    ) -> "RidgeCBF":
        self.food_ids_ = np.asarray(food_ids, dtype=np.int64)
        self.i2idx_ = {int(fid): idx for idx, fid in enumerate(self.food_ids_)}
        self.X_ = X_features
        self.global_mean_ = float(train_df["rating"].mean())
        self.models_: Dict[int, Ridge] = {}

        for uid, grp in train_df.groupby("user_id", sort=True):
            idx = np.array([self.i2idx_[int(f)] for f in grp["food_id"].to_numpy()], dtype=np.int64)
            y = grp["rating"].to_numpy(dtype=np.float64)
            reg = Ridge(
                alpha=self.alpha,
                fit_intercept=self.fit_intercept,
                solver="lsqr",
                tol=self.tol,
                max_iter=self.max_iter,
            )
            reg.fit(self.X_[idx], y)
            self.models_[int(uid)] = reg
        return self

    def predict_with_diagnostics(self, pairs_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        n = len(pairs_df)
        preds = np.empty(n, dtype=np.float64)
        fb_mask = np.zeros(n, dtype=bool)

        df_idx = pd.DataFrame({
            "pos": np.arange(n),
            "u": pairs_df["user_id"].to_numpy(),
            "i": pairs_df["food_id"].to_numpy(),
        })
        for uid, grp in df_idx.groupby("u", sort=False):
            uid_int = int(uid)
            positions = grp["pos"].to_numpy()
            fids = grp["i"].to_numpy()
            model = self.models_.get(uid_int)
            if model is None:
                preds[positions] = self.global_mean_
                fb_mask[positions] = True
                continue

            known = np.array([int(f) in self.i2idx_ for f in fids], dtype=bool)
            if not np.all(known):
                preds[positions[~known]] = self.global_mean_
                fb_mask[positions[~known]] = True
            k_pos = positions[known]
            k_it = np.array([self.i2idx_[int(f)] for f in fids[known]], dtype=np.int64)
            if len(k_it) > 0:
                preds[k_pos] = model.predict(self.X_[k_it])

        return preds, fb_mask

    def predict(self, pairs_df: pd.DataFrame) -> np.ndarray:
        return self.predict_with_diagnostics(pairs_df)[0]
