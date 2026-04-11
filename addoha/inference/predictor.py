"""
Inference engine — non-circular architecture:

  1. ML model predicts actual_roi, risk, TTP from observable features
  2. Projected ROI is computed deterministically (accounting formula)
  3. ROI gap = predicted - projected (the genuine value the model adds)
  4. Recommendation comes from the ML classifier (primary)
  5. Decision matrix acts as guardrails (override only on extreme disagreement)
  6. SHAP values provide per-prediction explanations
"""
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from addoha.config import (
    MODEL_FILES, DECISION_MATRIX, EQUITY_RATIO, LOAN_RATIO,
    VELOCITY_ABSORPTION_ANCHORS, FEATURE_NAMES, REGIONS,
)
from addoha.data.schemas import ProjectInput, PredictionOutput
from addoha.data.preprocessor import AddohaPreprocessor
from addoha.inference import explainer as exp_module

logger = logging.getLogger(__name__)


def _velocity_to_absorption(velocity: float) -> float:
    anchors = sorted(VELOCITY_ABSORPTION_ANCHORS.items())
    vs  = [a[0] for a in anchors]
    as_ = [a[1] for a in anchors]
    return float(np.interp(velocity, vs, as_))


def _apply_guardrails(ml_rec: str, roi: float, risk: str, ttp: int) -> str:
    """
    Decision matrix as guardrails — overrides ML recommendation
    only if the ML prediction is obviously inconsistent with the financials.
    """
    # Hard safety overrides
    if roi < -10 and ml_rec == "Pursue":
        return "Reject"
    if roi > 40 and risk == "Low" and ml_rec == "Reject":
        return "Pursue"
    if risk == "High" and ml_rec == "Pursue":
        return "Adjust"
    return ml_rec


class AddohaPredictor:
    """
    Lazy-loads all models on first .predict() call.
    ML-first architecture: models are primary, rules are guardrails.
    """

    def __init__(self, models_dir: Path):
        self.models_dir = Path(models_dir)
        self._loaded    = False
        self.preprocessor         = None
        self.roi_model            = None
        self.risk_model           = None
        self.ttp_model            = None
        self.recommendation_model = None
        self.shap_explainer       = None
        self.metadata             = {}

    def _load(self) -> None:
        if self._loaded:
            return
        md = self.models_dir
        self.preprocessor          = AddohaPreprocessor.load(md / MODEL_FILES["preprocessor"])
        self.roi_model             = joblib.load(md / MODEL_FILES["roi_model"])
        self.risk_model            = joblib.load(md / MODEL_FILES["risk_model"])
        self.ttp_model             = joblib.load(md / MODEL_FILES["ttp_model"])
        self.recommendation_model  = joblib.load(md / MODEL_FILES["recommendation_model"])

        # SHAP explainer — build from the roi_model directly so it is always
        # compatible with the installed shap/numpy versions on the host.
        try:
            import shap
            self.shap_explainer = shap.TreeExplainer(self.roi_model)
        except Exception:
            # Fall back to the saved explainer if shap is unavailable
            shap_path = md / MODEL_FILES["shap_explainer"]
            if shap_path.exists():
                try:
                    self.shap_explainer = joblib.load(shap_path)
                except Exception:
                    self.shap_explainer = None

        meta_path = md / MODEL_FILES["metadata"]
        if meta_path.exists():
            with open(meta_path) as f:
                self.metadata = json.load(f)
        self._loaded = True

    def predict(self, project_input: dict) -> PredictionOutput:
        """Full prediction with ML models, SHAP, and explanations."""
        self._load()

        # ── Validate ──────────────────────────────────────────────────────
        validated = ProjectInput(**project_input)
        input_dict = validated.model_dump()

        # ── Preprocess ────────────────────────────────────────────────────
        X = self.preprocessor.transform(input_dict)

        # ── ML predictions (primary) ──────────────────────────────────────
        predicted_roi  = float(self.roi_model.predict(X)[0])
        predicted_risk = str(self.risk_model.predict(X)[0])
        predicted_ttp  = int(round(float(self.ttp_model.predict(X)[0])))
        predicted_ttp  = max(12, min(84, predicted_ttp))

        # ML recommendation + confidence
        ml_rec = str(self.recommendation_model.predict(X)[0])
        ml_proba = self.recommendation_model.predict_proba(X)[0]
        confidence = float(max(ml_proba))

        # Apply guardrails (override only on extreme inconsistency)
        final_rec = _apply_guardrails(ml_rec, predicted_roi, predicted_risk, predicted_ttp)
        if final_rec != ml_rec:
            logger.info(f"Guardrail override: ML={ml_rec} → Final={final_rec} "
                        f"(ROI={predicted_roi:.1f}%, Risk={predicted_risk})")

        # ── Projected financials (deterministic accounting) ───────────────
        land  = input_dict["land_price_per_m2"]
        const = input_dict["construction_cost_per_m2"]
        sell  = input_dict["expected_selling_price_per_m2"]
        area  = input_dict["total_area_m2"]
        rate  = input_dict["financing_rate"]
        dur   = input_dict["project_duration_months"]
        vel   = input_dict["sales_velocity_score"]

        total_cost      = (land + const) * area
        financing_cost  = total_cost * LOAN_RATIO * rate * (dur / 12)
        total_inv       = total_cost + financing_cost
        absorption      = _velocity_to_absorption(vel)
        revenue         = sell * area * absorption
        projected_roi   = (revenue - total_inv) / max(total_inv, 1) * 100
        break_even      = total_inv / max(area, 1)
        safety_margin   = (sell - break_even) / max(break_even, 1) * 100

        # ROI gap = what the model sees vs what the formula says
        roi_gap = predicted_roi - projected_roi

        # ── SHAP values (per-prediction) ──────────────────────────────────
        shap_dict = None
        if self.shap_explainer is not None:
            try:
                sv_raw = self.shap_explainer.shap_values(X)
                # TreeExplainer on a regressor returns shape (n_samples, n_features)
                # On a classifier it may return a list of arrays — take the first.
                if isinstance(sv_raw, list):
                    sv = sv_raw[0][0]
                else:
                    sv = sv_raw[0]
                shap_dict = {
                    name: round(float(val), 4)
                    for name, val in sorted(
                        zip(FEATURE_NAMES, sv),
                        key=lambda x: -abs(x[1])
                    )
                }
            except Exception as e:
                logger.warning(f"SHAP computation failed: {e}")

        # ── Feature importances (global) ──────────────────────────────────
        feature_importances = {}
        try:
            imps = self.roi_model.feature_importances_
            feature_importances = {
                name: round(float(imp), 4)
                for name, imp in sorted(
                    zip(FEATURE_NAMES, imps), key=lambda x: -x[1]
                )
            }
        except Exception:
            pass

        # ── Engineered features for explainer ─────────────────────────────
        eng_features = self.preprocessor.get_engineered_features(input_dict)

        # ── Explanation ───────────────────────────────────────────────────
        explanation = exp_module.generate_explanation(
            features=eng_features,
            prediction={
                "predicted_roi_pct": predicted_roi,
                "projected_roi_pct": projected_roi,
                "roi_gap":           roi_gap,
                "risk_level":        predicted_risk,
                "ttp_months":        predicted_ttp,
                "recommendation":    final_rec,
                "confidence":        confidence,
            },
            region=validated.region,
            project_type=validated.project_type,
            shap_values=shap_dict,
        )

        # ── Benchmark ─────────────────────────────────────────────────────
        bench_roi = REGIONS[validated.region]["benchmark_roi"].get(validated.project_type)
        bench_gap = round(predicted_roi - bench_roi, 1) if bench_roi else None

        return PredictionOutput(
            project_name            = validated.project_name,
            predicted_roi_pct       = round(predicted_roi, 1),
            predicted_risk_level    = predicted_risk,
            predicted_ttp_months    = predicted_ttp,
            recommendation          = final_rec,
            confidence              = round(confidence, 3),
            projected_roi_pct       = round(projected_roi, 1),
            roi_gap                 = round(roi_gap, 1),
            explanation             = explanation,
            shap_values             = shap_dict,
            feature_importances     = feature_importances,
            total_investment_mad    = round(total_inv),
            estimated_revenue_mad   = round(revenue),
            break_even_price_per_m2 = round(break_even, 2),
            safety_margin_pct       = round(safety_margin, 1),
            benchmark_roi           = bench_roi,
            benchmark_gap           = bench_gap,
        )

    def predict_batch(self, projects: list[dict]) -> list[PredictionOutput]:
        return [self.predict(p) for p in projects]
