"""Biased SVD (Matrix Factorization with user/item biases) optimized via mini-batch SGD on observed ratings."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd


class BiasedSVD:
    """
    Explicit-feedback Biased SVD:
        r_hat(u, i) = mu + b_u + b_i + p_u^T q_i

    Optimized strictly on observed ratings (0.0 is valid; unobserved entries are excluded)
    using vectorized mini-batch Stochastic Gradient Descent with L2 regularization.
    """

    def __init__(
        self,
        n_factors: int = 16,
        lr: float = 0.005,
        reg: float = 0.05,
        n_epochs: int = 25,
        batch_size: int = 512,
        init_std: float = 0.05,
        seed: int = 42,
    ) -> None:
        self.n_factors = int(n_factors)
        self.lr = float(lr)
        self.reg = float(reg)
        self.n_epochs = int(n_epochs)
        self.batch_size = int(batch_size)
        self.init_std = float(init_std)
        self.seed = int(seed)

    def get_params(self) -> Dict[str, Any]:
        return {
            "n_factors": self.n_factors,
            "lr": self.lr,
            "reg": self.reg,
            "n_epochs": self.n_epochs,
            "batch_size": self.batch_size,
            "init_std": self.init_std,
            "seed": self.seed,
        }

    def fit(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame | None = None,
    ) -> "BiasedSVD":
        users = np.sort(train_df["user_id"].unique())
        items = np.sort(train_df["food_id"].unique())
        self.user_ids_ = users
        self.item_ids_ = items
        self.u2idx_ = {int(u): idx for idx, u in enumerate(users)}
        self.i2idx_ = {int(it): idx for idx, it in enumerate(items)}

        u_arr = train_df["user_id"].map(self.u2idx_).to_numpy(dtype=np.int64)
        i_arr = train_df["food_id"].map(self.i2idx_).to_numpy(dtype=np.int64)
        r_arr = train_df["rating"].to_numpy(dtype=np.float64)

        n_u, n_i = len(users), len(items)
        n_obs = len(r_arr)

        self.mu_ = float(np.mean(r_arr))
        self.bu_ = np.zeros(n_u, dtype=np.float64)
        self.bi_ = np.zeros(n_i, dtype=np.float64)

        rng = np.random.default_rng(self.seed)
        self.P_ = rng.normal(0.0, self.init_std, size=(n_u, self.n_factors))
        self.Q_ = rng.normal(0.0, self.init_std, size=(n_i, self.n_factors))

        self.history_: List[Dict[str, float]] = []
        lr = self.lr
        reg = self.reg
        bs = self.batch_size

        for epoch in range(1, self.n_epochs + 1):
            order = rng.permutation(n_obs)
            for start in range(0, n_obs, bs):
                idx = order[start : start + bs]
                ub = u_arr[idx]
                ib = i_arr[idx]
                rb = r_arr[idx]

                pu = self.P_[ub]
                qi = self.Q_[ib]
                preds = self.mu_ + self.bu_[ub] + self.bi_[ib] + np.einsum("ij,ij->i", pu, qi)
                err = rb - preds

                # Accumulate updates per unique user/item in the mini-batch
                d_bu = lr * (err - reg * self.bu_[ub])
                d_bi = lr * (err - reg * self.bi_[ib])
                d_pu = lr * (err[:, None] * qi - reg * pu)
                d_qi = lr * (err[:, None] * pu - reg * qi)

                np.add.at(self.bu_, ub, d_bu)
                np.add.at(self.bi_, ib, d_bi)
                np.add.at(self.P_, ub, d_pu)
                np.add.at(self.Q_, ib, d_qi)

            # Compute training RMSE after epoch
            tr_preds = self.mu_ + self.bu_[u_arr] + self.bi_[i_arr] + np.einsum("ij,ij->i", self.P_[u_arr], self.Q_[i_arr])
            if not np.all(np.isfinite(tr_preds)):
                raise FloatingPointError(f"Divergent SGD at epoch {epoch} (lr={lr}, reg={reg})")
            tr_rmse = float(np.sqrt(np.mean((r_arr - np.clip(tr_preds, 0.0, 5.0)) ** 2)))
            row = {"epoch": float(epoch), "train_rmse": tr_rmse}

            if val_df is not None:
                v_preds = self.predict(val_df)
                v_rmse = float(np.sqrt(np.mean((val_df["rating"].to_numpy(dtype=np.float64) - np.clip(v_preds, 0.0, 5.0)) ** 2)))
                row["val_rmse"] = v_rmse
            self.history_.append(row)

        return self

    def predict_with_diagnostics(self, pairs_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        n = len(pairs_df)
        preds = np.empty(n, dtype=np.float64)
        fb_mask = np.zeros(n, dtype=bool)

        u_arr = pairs_df["user_id"].to_numpy()
        i_arr = pairs_df["food_id"].to_numpy()
        u_idx = np.array([self.u2idx_.get(int(u), -1) for u in u_arr], dtype=np.int64)
        i_idx = np.array([self.i2idx_.get(int(i), -1) for i in i_arr], dtype=np.int64)

        known_u = u_idx >= 0
        known_i = i_idx >= 0
        both = known_u & known_i

        preds[both] = (
            self.mu_
            + self.bu_[u_idx[both]]
            + self.bi_[i_idx[both]]
            + np.einsum("ij,ij->i", self.P_[u_idx[both]], self.Q_[i_idx[both]])
        )

        # Partial or full cold-start fallback
        not_both = ~both
        if np.any(not_both):
            fb_mask[not_both] = True
            for pos in np.flatnonzero(not_both):
                val = self.mu_
                if known_u[pos]:
                    val += self.bu_[u_idx[pos]]
                if known_i[pos]:
                    val += self.bi_[i_idx[pos]]
                preds[pos] = val

        return preds, fb_mask

    def predict(self, pairs_df: pd.DataFrame) -> np.ndarray:
        return self.predict_with_diagnostics(pairs_df)[0]
