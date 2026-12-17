"""User-based and Item-based Collaborative Filtering models for DS300 ViFoodRec."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd


def compute_pairwise_similarity_and_overlap(
    R_raw: np.ndarray,
    axis: str,
    similarity: str,
    user_means: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute exact co-rated pairwise similarity and overlap count matrix.

    Parameters
    ----------
    R_raw : np.ndarray of shape (n_users, n_items)
        Rating matrix with NaN for unobserved cells (0.0 is a valid observed rating).
    axis : {'user', 'item'}
        'user' -> returns (n_users, n_users) matrices.
        'item' -> returns (n_items, n_items) matrices.
    similarity : {'cosine', 'pearson', 'adjusted_cosine'}
        - 'cosine': cosine similarity on raw ratings over co-rated entries.
        - 'pearson': exact Pearson correlation using pairwise co-rated means.
        - 'adjusted_cosine': cosine on user-mean-centered ratings (Item-CF only).
    """
    M = (~np.isnan(R_raw)).astype(np.float64)
    R0 = np.where(np.isnan(R_raw), 0.0, R_raw)

    if axis == "user":
        X_mat = R0.T  # (n_items, n_users)
        M_mat = M.T   # (n_items, n_users)
    elif axis == "item":
        X_mat = R0    # (n_users, n_items)
        M_mat = M     # (n_users, n_items)
    else:
        raise ValueError(f"Unsupported axis: {axis}")

    overlap = (M_mat.T @ M_mat).astype(np.float64)

    if similarity == "cosine":
        X = X_mat * M_mat
        num = X.T @ X
        sq = (X ** 2).T @ M_mat
        denom = np.sqrt(np.maximum(sq * sq.T, 0.0))
        sim = np.divide(num, denom, out=np.zeros_like(num), where=denom > 1e-12)

    elif similarity == "pearson":
        X = X_mat * M_mat
        s_i = X.T @ M_mat
        s_j = s_i.T
        s_ij = X.T @ X
        s_i2 = (X ** 2).T @ M_mat
        s_j2 = s_i2.T
        valid_o = overlap > 0
        cov = np.zeros_like(s_ij)
        var_i = np.zeros_like(s_i2)
        var_j = np.zeros_like(s_j2)
        cov[valid_o] = s_ij[valid_o] - (s_i[valid_o] * s_j[valid_o]) / overlap[valid_o]
        var_i[valid_o] = np.maximum(s_i2[valid_o] - (s_i[valid_o] ** 2) / overlap[valid_o], 0.0)
        var_j[valid_o] = np.maximum(s_j2[valid_o] - (s_j[valid_o] ** 2) / overlap[valid_o], 0.0)
        denom = np.sqrt(var_i * var_j)
        sim = np.divide(cov, denom, out=np.zeros_like(cov), where=denom > 1e-12)

    elif similarity == "adjusted_cosine":
        if axis != "item":
            raise ValueError("adjusted_cosine is defined for Item-CF (axis='item').")
        X = (R0 - user_means[:, None]) * M
        num = X.T @ X
        sq = (X ** 2).T @ M_mat
        denom = np.sqrt(np.maximum(sq * sq.T, 0.0))
        sim = np.divide(num, denom, out=np.zeros_like(num), where=denom > 1e-12)

    else:
        raise ValueError(f"Unsupported similarity: {similarity}")

    sim = np.clip(sim, -1.0, 1.0)
    np.fill_diagonal(sim, 0.0)
    return sim, overlap


def apply_overlap_and_shrinkage(
    sim: np.ndarray,
    overlap: np.ndarray,
    min_overlap: int = 1,
    shrinkage: float = 0.0,
) -> np.ndarray:
    """Apply min_overlap threshold and significance shrinkage to a raw similarity matrix."""
    out = sim.copy()
    if shrinkage > 0.0:
        out = out * (overlap / (overlap + float(shrinkage)))
    if min_overlap > 1:
        out = np.where(overlap >= min_overlap, out, 0.0)
    np.fill_diagonal(out, 0.0)
    return out


class BaseNeighborhoodCF:
    """Shared base class for User-CF and Item-CF with clean fit/predict interface."""

    axis: str = "user"

    def __init__(
        self,
        similarity: str = "pearson",
        k: int = 20,
        min_overlap: int = 5,
        shrinkage: float = 0.0,
        prediction: str = "mean_centered",
        positive_only: bool = True,
        fallback: str = "global_mean",
    ) -> None:
        self.similarity = similarity
        self.k = int(k)
        self.min_overlap = int(min_overlap)
        self.shrinkage = float(shrinkage)
        self.prediction = prediction
        self.positive_only = bool(positive_only)
        self.fallback = fallback

    def get_params(self) -> Dict[str, Any]:
        return {
            "similarity": self.similarity,
            "k": self.k,
            "min_overlap": self.min_overlap,
            "shrinkage": self.shrinkage,
            "prediction": self.prediction,
            "positive_only": self.positive_only,
            "fallback": self.fallback,
        }

    def _prepare_train_state(self, train_df: pd.DataFrame) -> None:
        users = np.sort(train_df["user_id"].unique())
        items = np.sort(train_df["food_id"].unique())
        self.user_ids_ = users
        self.item_ids_ = items
        self.u2idx_ = {int(u): idx for idx, u in enumerate(users)}
        self.i2idx_ = {int(it): idx for idx, it in enumerate(items)}

        n_u, n_i = len(users), len(items)
        u_idx = train_df["user_id"].map(self.u2idx_).to_numpy()
        i_idx = train_df["food_id"].map(self.i2idx_).to_numpy()
        r = train_df["rating"].to_numpy(dtype=np.float64)

        self.R_raw_ = np.full((n_u, n_i), np.nan, dtype=np.float64)
        self.R_raw_[u_idx, i_idx] = r
        self.M_ = ~np.isnan(self.R_raw_)
        self.R0_ = np.where(self.M_, self.R_raw_, 0.0)

        self.global_mean_ = float(np.mean(r))
        u_counts = self.M_.sum(axis=1)
        i_counts = self.M_.sum(axis=0)
        self.user_means_ = np.divide(
            self.R0_.sum(axis=1), u_counts, out=np.full(n_u, self.global_mean_), where=u_counts > 0
        )
        self.item_means_ = np.divide(
            self.R0_.sum(axis=0), i_counts, out=np.full(n_i, self.global_mean_), where=i_counts > 0
        )

    def _fallback_value(self, u_i: int | None, it_i: int | None) -> float:
        if self.fallback == "global_mean":
            return self.global_mean_
        if self.fallback == "user_mean":
            return float(self.user_means_[u_i]) if u_i is not None else self.global_mean_
        if self.fallback == "item_mean":
            return float(self.item_means_[it_i]) if it_i is not None else self.global_mean_
        raise ValueError(f"Unsupported fallback: {self.fallback}")

    def fit(
        self,
        train_df: pd.DataFrame,
        precomputed_state: Dict[str, Any] | None = None,
        precomputed_sim: Tuple[np.ndarray, np.ndarray] | None = None,
    ) -> "BaseNeighborhoodCF":
        """Fit model from train_df (optionally reusing precomputed matrices for fast tuning)."""
        if precomputed_state is not None:
            for k, v in precomputed_state.items():
                setattr(self, k, v)
        else:
            self._prepare_train_state(train_df)

        if precomputed_sim is not None:
            raw_sim, overlap = precomputed_sim
        else:
            raw_sim, overlap = compute_pairwise_similarity_and_overlap(
                self.R_raw_,
                axis=self.axis,
                similarity=self.similarity,
                user_means=self.user_means_,
            )

        self.sim_matrix_ = apply_overlap_and_shrinkage(
            raw_sim, overlap, min_overlap=self.min_overlap, shrinkage=self.shrinkage
        )
        return self

    def export_train_state(self) -> Dict[str, Any]:
        """Export reusable training arrays so multiple configs avoid rebuilding matrices."""
        keys = [
            "user_ids_", "item_ids_", "u2idx_", "i2idx_",
            "R_raw_", "M_", "R0_", "global_mean_",
            "user_means_", "item_means_",
        ]
        return {k: getattr(self, k) for k in keys}


class UserCF(BaseNeighborhoodCF):
    """User-based Collaborative Filtering."""

    axis = "user"

    def predict_with_diagnostics(self, pairs_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Return (predicted_scores, used_fallback_mask) aligned with pairs_df."""
        n = len(pairs_df)
        preds = np.empty(n, dtype=np.float64)
        fb_mask = np.zeros(n, dtype=bool)

        u_arr = pairs_df["user_id"].to_numpy()
        i_arr = pairs_df["food_id"].to_numpy()

        if self.prediction == "weighted_avg":
            val_mat = self.R0_
        elif self.prediction == "mean_centered":
            val_mat = (self.R0_ - self.user_means_[:, None]) * self.M_
        else:
            raise ValueError(f"Unsupported prediction mode: {self.prediction}")

        df_idx = pd.DataFrame({"pos": np.arange(n), "u": u_arr, "i": i_arr})
        for uid, grp in df_idx.groupby("u", sort=False):
            positions = grp["pos"].to_numpy()
            fids = grp["i"].to_numpy()
            u_i = self.u2idx_.get(int(uid))
            if u_i is None:
                for p, fid in zip(positions, fids):
                    it_i = self.i2idx_.get(int(fid))
                    preds[p] = self._fallback_value(None, it_i)
                    fb_mask[p] = True
                continue

            sim_u = self.sim_matrix_[u_i]
            for p, fid in zip(positions, fids):
                it_i = self.i2idx_.get(int(fid))
                if it_i is None:
                    preds[p] = self._fallback_value(u_i, None)
                    fb_mask[p] = True
                    continue

                raters = self.M_[:, it_i]
                w = np.where(raters, sim_u, 0.0)
                if self.positive_only:
                    valid_idx = np.flatnonzero(w > 0.0)
                    if len(valid_idx) == 0:
                        preds[p] = self._fallback_value(u_i, it_i)
                        fb_mask[p] = True
                        continue
                    w_v = w[valid_idx]
                    if len(valid_idx) > self.k:
                        top_local = np.argpartition(w_v, -self.k)[-self.k:]
                        valid_idx = valid_idx[top_local]
                        w_v = w_v[top_local]
                else:
                    valid_idx = np.flatnonzero(w != 0.0)
                    if len(valid_idx) == 0:
                        preds[p] = self._fallback_value(u_i, it_i)
                        fb_mask[p] = True
                        continue
                    w_v = w[valid_idx]
                    if len(valid_idx) > self.k:
                        top_local = np.argpartition(np.abs(w_v), -self.k)[-self.k:]
                        valid_idx = valid_idx[top_local]
                        w_v = w_v[top_local]

                denom = float(np.sum(np.abs(w_v)))
                if denom <= 1e-12:
                    preds[p] = self._fallback_value(u_i, it_i)
                    fb_mask[p] = True
                    continue

                agg = float(np.dot(w_v, val_mat[valid_idx, it_i]) / denom)
                preds[p] = agg if self.prediction == "weighted_avg" else self.user_means_[u_i] + agg

        return preds, fb_mask

    def predict(self, pairs_df: pd.DataFrame) -> np.ndarray:
        scores, _ = self.predict_with_diagnostics(pairs_df)
        return scores


class ItemCF(BaseNeighborhoodCF):
    """Item-based Collaborative Filtering."""

    axis = "item"

    def predict_with_diagnostics(self, pairs_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Return (predicted_scores, used_fallback_mask) aligned with pairs_df."""
        n = len(pairs_df)
        preds = np.empty(n, dtype=np.float64)
        fb_mask = np.zeros(n, dtype=bool)

        u_arr = pairs_df["user_id"].to_numpy()
        i_arr = pairs_df["food_id"].to_numpy()

        if self.prediction == "weighted_avg":
            val_mat = self.R0_
        elif self.prediction == "mean_centered":
            val_mat = (self.R0_ - self.item_means_[None, :]) * self.M_
        else:
            raise ValueError(f"Unsupported prediction mode: {self.prediction}")

        df_idx = pd.DataFrame({"pos": np.arange(n), "u": u_arr, "i": i_arr})
        for uid, grp in df_idx.groupby("u", sort=False):
            positions = grp["pos"].to_numpy()
            fids = grp["i"].to_numpy()
            u_i = self.u2idx_.get(int(uid))
            if u_i is None:
                for p, fid in zip(positions, fids):
                    it_i = self.i2idx_.get(int(fid))
                    preds[p] = self._fallback_value(None, it_i)
                    fb_mask[p] = True
                continue

            rated_items = np.flatnonzero(self.M_[u_i])
            if len(rated_items) == 0:
                for p, fid in zip(positions, fids):
                    it_i = self.i2idx_.get(int(fid))
                    preds[p] = self._fallback_value(u_i, it_i)
                    fb_mask[p] = True
                continue

            u_vals = val_mat[u_i, rated_items]
            known_mask = np.array([int(fid) in self.i2idx_ for fid in fids], dtype=bool)
            if not np.all(known_mask):
                for p, fid in zip(positions[~known_mask], fids[~known_mask]):
                    preds[p] = self._fallback_value(u_i, None)
                    fb_mask[p] = True

            k_pos = positions[known_mask]
            k_it = np.array([self.i2idx_[int(fid)] for fid in fids[known_mask]], dtype=np.int64)
            if len(k_it) == 0:
                continue

            S_sub = self.sim_matrix_[np.ix_(k_it, rated_items)]
            if self.positive_only:
                W = np.where(S_sub > 0.0, S_sub, 0.0)
                score_for_topk = W
            else:
                W = S_sub
                score_for_topk = np.abs(W)

            if W.shape[1] > self.k:
                top_cols = np.argpartition(score_for_topk, -self.k, axis=1)[:, -self.k:]
                row_idx = np.arange(len(k_it))[:, None]
                W_top = W[row_idx, top_cols]
                V_top = u_vals[top_cols]
                num = np.sum(W_top * V_top, axis=1)
                denom = np.sum(np.abs(W_top), axis=1)
            else:
                num = W @ u_vals
                denom = np.sum(np.abs(W), axis=1)

            valid = denom > 1e-12
            agg = np.divide(num, denom, out=np.zeros_like(num), where=valid)
            base = np.zeros(len(k_it), dtype=np.float64) if self.prediction == "weighted_avg" else self.item_means_[k_it]
            pred_vec = base + agg

            for idx_local, p in enumerate(k_pos):
                if valid[idx_local]:
                    preds[p] = pred_vec[idx_local]
                else:
                    preds[p] = self._fallback_value(u_i, int(k_it[idx_local]))
                    fb_mask[p] = True

        return preds, fb_mask

    def predict(self, pairs_df: pd.DataFrame) -> np.ndarray:
        scores, _ = self.predict_with_diagnostics(pairs_df)
        return scores
