"""
Feature engineering and preprocessing pipeline.

Adds 13 engineered features to 13 raw features → 26 total.
Must be fit() on training data only, then saved and reused at inference time.
"""
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

from addoha.config import (
    REGION_ORDER, EQUITY_RATIO, LOAN_RATIO,
    FEATURE_NAMES, RAW_FEATURE_NAMES, ENGINEERED_FEATURE_NAMES,
    VELOCITY_ABSORPTION_ANCHORS,
)


def _velocity_to_absorption_series(velocity: pd.Series) -> pd.Series:
    """Vectorized piecewise linear interpolation for absorption rate."""
    anchors = sorted(VELOCITY_ABSORPTION_ANCHORS.items())
    vs  = np.array([a[0] for a in anchors], dtype=float)
    as_ = np.array([a[1] for a in anchors], dtype=float)
    return pd.Series(np.interp(velocity.values, vs, as_), index=velocity.index)


class AddohaPreprocessor:
    """
    Stateful transformer — must be fit on training data, then saved/reloaded.
    Handles feature engineering, ordinal encoding, and standard scaling.
    """

    def __init__(self):
        self.region_encoder  = None
        self.type_encoder    = None
        self.scaler          = None
        self._is_fitted      = False

    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add 13 engineered columns derived from the raw inputs."""
        d = df.copy()

        total_cost     = (d["land_price_per_m2"] + d["construction_cost_per_m2"]) * d["total_area_m2"]
        financing_cost = (total_cost * LOAN_RATIO
                          * d["financing_rate"]
                          * (d["project_duration_months"] / 12))
        total_inv      = total_cost + financing_cost
        absorption     = _velocity_to_absorption_series(d["sales_velocity_score"])
        revenue        = d["expected_selling_price_per_m2"] * d["total_area_m2"] * absorption

        d["gross_margin_ratio"] = (
            (d["expected_selling_price_per_m2"]
             - d["land_price_per_m2"]
             - d["construction_cost_per_m2"])
            / d["expected_selling_price_per_m2"].clip(lower=1)
        )
        d["price_to_cost_ratio"] = (
            d["expected_selling_price_per_m2"]
            / (d["land_price_per_m2"] + d["construction_cost_per_m2"]).clip(lower=1)
        )
        d["land_to_construction_ratio"] = (
            d["land_price_per_m2"]
            / d["construction_cost_per_m2"].clip(lower=1)
        )
        d["total_project_cost"]    = total_cost
        d["financing_burden"]      = financing_cost
        d["total_investment"]      = total_inv
        d["break_even_price"]      = total_inv / d["total_area_m2"].clip(lower=1)
        d["safety_margin"]         = d["expected_selling_price_per_m2"] - d["break_even_price"]
        d["safety_margin_pct"]     = d["safety_margin"] / d["break_even_price"].clip(lower=1)
        d["projected_roi_pct"]     = (revenue - total_inv) / total_inv.clip(lower=1) * 100
        d["demand_infra_composite"] = (
            0.40 * d["market_demand_score"]
            + 0.30 * d["infrastructure_score"]
            + 0.20 * d["demographic_score"]
            + 0.10 * d["sales_velocity_score"]
        )
        d["cost_per_unit"]         = total_cost / d["num_units"].clip(lower=1)
        d["avg_unit_size"]         = d["total_area_m2"] / d["num_units"].clip(lower=1)

        return d

    def _encode(self, df: pd.DataFrame, fit: bool) -> pd.DataFrame:
        d = df.copy()
        if fit:
            self.region_encoder = OrdinalEncoder(
                categories=[REGION_ORDER],
                handle_unknown="use_encoded_value",
                unknown_value=-1,
            )
            self.type_encoder = OrdinalEncoder(
                categories=[["social", "mid_range", "premium"]],
                handle_unknown="use_encoded_value",
                unknown_value=-1,
            )
            d["region_encoded"]       = self.region_encoder.fit_transform(d[["region"]])
            d["project_type_encoded"] = self.type_encoder.fit_transform(d[["project_type"]])
        else:
            d["region_encoded"]       = self.region_encoder.transform(d[["region"]])
            d["project_type_encoded"] = self.type_encoder.transform(d[["project_type"]])
        return d

    def _scale(self, X: np.ndarray, fit: bool) -> np.ndarray:
        if fit:
            self.scaler = StandardScaler()
            return self.scaler.fit_transform(X)
        return self.scaler.transform(X)

    def fit_transform(self, df: pd.DataFrame):
        """Fit on training data. Returns (X_scaled, df_with_all_features)."""
        df = self.engineer_features(df)
        df = self._encode(df, fit=True)
        X  = df[FEATURE_NAMES].values.astype(float)
        X_scaled = self._scale(X, fit=True)
        self._is_fitted = True
        return X_scaled, df

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform new data. Accepts DataFrame or single dict."""
        if not self._is_fitted:
            raise RuntimeError("Preprocessor must be fit before transform.")
        if isinstance(df, dict):
            df = pd.DataFrame([df])
        df = self.engineer_features(df)
        df = self._encode(df, fit=False)
        X = df[FEATURE_NAMES].values.astype(float)
        return self._scale(X, fit=False)

    def get_engineered_features(self, input_dict: dict) -> dict:
        """Return all engineered features for a single project (for explainer)."""
        if not self._is_fitted:
            raise RuntimeError("Preprocessor must be fit first.")
        df = pd.DataFrame([input_dict])
        df = self.engineer_features(df)
        df = self._encode(df, fit=False)
        return df[FEATURE_NAMES].iloc[0].to_dict()

    def save(self, path: Path) -> None:
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> "AddohaPreprocessor":
        return joblib.load(path)
