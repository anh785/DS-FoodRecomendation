"""Nutrition attribute scoring independent of user ratings (Min-Max & Percentile Rank)."""

from __future__ import annotations

from typing import Any, Dict, Iterable, Tuple

import numpy as np
import pandas as pd

NUTRITION_FIELDS = ("calories", "fat", "fiber", "sugar", "protein")
VALID_METHODS = ("minmax", "percentile")


def validate_goals(goals: Dict[str, Dict[str, Any]]) -> None:
    """Validate that all nutrition goals have non-negative weights summing to 1 and valid directions."""
    if not goals:
        raise ValueError("Goals dictionary must not be empty.")
    for name, spec in goals.items():
        weights = spec.get("weights", {})
        directions = spec.get("directions", {})
        if not weights or set(weights.keys()) != set(directions.keys()):
            raise ValueError(f"Goal '{name}' must have matching non-empty weights and directions.")
        if not set(weights.keys()).issubset(set(NUTRITION_FIELDS)):
            raise ValueError(f"Goal '{name}' contains unknown nutrition fields.")
        for f, d in directions.items():
            if d not in ("higher", "lower"):
                raise ValueError(f"Goal '{name}' has invalid direction '{d}' for field '{f}'.")
        w_vals = [float(v) for v in weights.values()]
        if any((not np.isfinite(v)) or v < 0.0 for v in w_vals):
            raise ValueError(f"Goal '{name}' has invalid/negative weights.")
        if not np.isclose(sum(w_vals), 1.0, atol=1e-9, rtol=0.0):
            raise ValueError(f"Goal '{name}' weights must sum to 1.0 (got {sum(w_vals)}).")


class NutritionScorer:
    """
    Catalog-level Nutrition Score calculator:
        N_g(i) = sum_j w_{g,j} * s_{g,j}(i) in [0, 1]

    Methods:
    - 'minmax': linear scaling (x - min) / (max - min), inverted for lower-is-better.
    - 'percentile': empirical midrank percentile (count_less + 0.5 * count_equal) / n,
      inverted for lower-is-better (handles ties explicitly and resists extreme outliers).

    Edge cases:
    - Constant feature (min == max): component score is 0.5 for all finite values.
    - Missing or negative attribute values: component score is NaN (never silently imputed).
    """

    def __init__(self, goals: Dict[str, Dict[str, Any]], method: str = "percentile") -> None:
        if method not in VALID_METHODS:
            raise ValueError(f"Unsupported method '{method}'. Expected one of {VALID_METHODS}.")
        validate_goals(goals)
        self.goals = goals
        self.method = method

    def fit(self, foods_df: pd.DataFrame) -> "NutritionScorer":
        if foods_df["food_id"].duplicated().any():
            raise ValueError("foods_df contains duplicate food_id.")
        self.catalog_ = foods_df.sort_values("food_id").reset_index(drop=True).copy()
        self.food_ids_ = self.catalog_["food_id"].to_numpy(dtype=np.int64)
        self.id_to_pos_ = {int(fid): idx for idx, fid in enumerate(self.food_ids_)}

        self.stats_: Dict[str, Dict[str, Any]] = {}
        self.sorted_ref_: Dict[str, np.ndarray] = {}
        for f in NUTRITION_FIELDS:
            vals = pd.to_numeric(self.catalog_[f], errors="coerce").to_numpy(dtype=np.float64)
            valid = vals[np.isfinite(vals) & (vals >= 0.0)]
            if len(valid) == 0:
                raise ValueError(f"No valid non-negative values found for nutrition field '{f}'.")
            valid_sorted = np.sort(valid)
            self.sorted_ref_[f] = valid_sorted
            self.stats_[f] = {
                "n_valid": int(len(valid_sorted)),
                "n_missing": int(len(vals) - len(valid_sorted)),
                "min": float(valid_sorted[0]),
                "max": float(valid_sorted[-1]),
                "constant": bool(valid_sorted[0] == valid_sorted[-1]),
            }

        self.components_ = self._compute_components(self.catalog_)
        return self

    def _score_feature(self, field: str, values: np.ndarray, direction: str) -> np.ndarray:
        x = np.asarray(values, dtype=np.float64)
        valid_mask = np.isfinite(x) & (x >= 0.0)
        st = self.stats_[field]

        if st["constant"]:
            z = np.full(x.shape, 0.5, dtype=np.float64)
        elif self.method == "minmax":
            lo, hi = st["min"], st["max"]
            z = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
            if direction == "lower":
                z = 1.0 - z
        elif self.method == "percentile":
            ref = self.sorted_ref_[field]
            left = np.searchsorted(ref, x, side="left")
            right = np.searchsorted(ref, x, side="right")
            z = (left + right) / (2.0 * len(ref))
            if direction == "lower":
                z = 1.0 - z
        else:
            raise ValueError(f"Unknown method: {self.method}")

        return np.where(valid_mask, np.clip(z, 0.0, 1.0), np.nan)

    def _compute_components(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df["food_id"].to_numpy(dtype=np.int64))
        out.index.name = "food_id"
        for f in NUTRITION_FIELDS:
            vals = pd.to_numeric(df[f], errors="coerce").to_numpy(dtype=np.float64)
            out[f"{f}__higher"] = self._score_feature(f, vals, "higher")
            out[f"{f}__lower"] = self._score_feature(f, vals, "lower")
        return out

    def score(self, food_ids: Iterable[int], goal_name: str) -> np.ndarray:
        if goal_name not in self.goals:
            raise KeyError(f"Unknown goal '{goal_name}'. Available: {list(self.goals.keys())}")
        req = np.asarray(list(food_ids), dtype=np.int64)
        if not np.isin(req, self.food_ids_).all():
            raise KeyError("Some requested food_ids are not in the fitted catalog.")

        spec = self.goals[goal_name]
        comp_sub = self.components_.loc[req]
        total = np.zeros(len(req), dtype=np.float64)
        for f, w in spec["weights"].items():
            if w > 0:
                d = spec["directions"][f]
                total += float(w) * comp_sub[f"{f}__{d}"].to_numpy(dtype=np.float64)
        return np.clip(total, 0.0, 1.0)

    def score_all_goals(self) -> pd.DataFrame:
        out = pd.DataFrame({"food_id": self.food_ids_})
        if "dish_name" in self.catalog_.columns:
            out["dish_name"] = self.catalog_["dish_name"].values
        if "energy_flag" in self.catalog_.columns:
            out["energy_flag"] = self.catalog_["energy_flag"].values
        for goal_name in self.goals:
            out[goal_name] = self.score(self.food_ids_, goal_name)
        return out

    def explain(self, food_id: int, goal_name: str) -> Dict[str, Any]:
        """Return transparent per-attribute breakdown for a single food and goal."""
        fid = int(food_id)
        if fid not in self.id_to_pos_:
            raise KeyError(f"Unknown food_id: {fid}")
        pos = self.id_to_pos_[fid]
        row = self.catalog_.iloc[pos]
        spec = self.goals[goal_name]
        total_score = float(self.score([fid], goal_name)[0])
        breakdown = []
        for f, w in spec["weights"].items():
            if w <= 0:
                continue
            d = spec["directions"][f]
            comp = float(self.components_.at[fid, f"{f}__{d}"])
            breakdown.append({
                "attribute": f,
                "raw_value": float(row[f]),
                "direction": d,
                "component_score": comp,
                "weight": float(w),
                "contribution": float(w) * comp,
            })
        return {
            "food_id": fid,
            "dish_name": str(row.get("dish_name", "")),
            "goal": goal_name,
            "method": self.method,
            "nutrition_score": total_score,
            "energy_flag": bool(row.get("energy_flag", False)),
            "breakdown": breakdown,
        }
