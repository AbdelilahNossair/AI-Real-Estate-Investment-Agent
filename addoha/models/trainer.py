"""
Training orchestrator with proper ML pipeline:
  - Multiple model comparison (XGBoost, RF, LightGBM, GBM, DecisionTree)
  - RandomizedSearchCV hyperparameter tuning
  - SHAP feature importance analysis
  - Learning curves, confusion matrices, ROC curves → saved to reports/
  - Strict train/test separation
"""
import json
import logging
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # headless backend for server environments
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    RandomizedSearchCV, train_test_split, learning_curve, StratifiedKFold,
)
from sklearn.metrics import (
    mean_absolute_error, r2_score, mean_squared_error,
    f1_score, accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay,
    roc_curve, auc, RocCurveDisplay,
)
from sklearn.ensemble import (
    RandomForestRegressor, RandomForestClassifier,
    GradientBoostingRegressor, GradientBoostingClassifier,
)
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.preprocessing import label_binarize
from xgboost import XGBRegressor, XGBClassifier
from lightgbm import LGBMRegressor, LGBMClassifier

from addoha.config import (
    MODEL_FILES, FEATURE_NAMES, RECOMMENDATION_LABELS, RISK_LABELS,
    FIGURES_DIR, TARGET_COLUMNS, MODEL_CONFIGS,
)
from addoha.data.preprocessor import AddohaPreprocessor

logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore", category=UserWarning)

FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Model factory
# ─────────────────────────────────────────────────────────────────────────────

def _make_regressor(model_type: str, **kwargs):
    return {
        "xgboost":           XGBRegressor(random_state=42, n_jobs=-1, verbosity=0, **kwargs),
        "random_forest":     RandomForestRegressor(random_state=42, n_jobs=-1, **kwargs),
        "lightgbm":          LGBMRegressor(random_state=42, n_jobs=-1, verbose=-1, **kwargs),
        "gradient_boosting": GradientBoostingRegressor(random_state=42, **kwargs),
        "decision_tree":     DecisionTreeRegressor(random_state=42, **kwargs),
    }[model_type]


def _make_classifier(model_type: str, **kwargs):
    return {
        "xgboost":           XGBClassifier(random_state=42, n_jobs=-1, verbosity=0,
                                           use_label_encoder=False, eval_metric="mlogloss", **kwargs),
        "random_forest":     RandomForestClassifier(random_state=42, n_jobs=-1, class_weight="balanced", **kwargs),
        "lightgbm":          LGBMClassifier(random_state=42, n_jobs=-1, verbose=-1, **kwargs),
        "gradient_boosting": GradientBoostingClassifier(random_state=42, **kwargs),
        "decision_tree":     DecisionTreeClassifier(random_state=42, class_weight="balanced", **kwargs),
    }[model_type]


# ─────────────────────────────────────────────────────────────────────────────
# Trainer
# ─────────────────────────────────────────────────────────────────────────────

class AddohaTrainer:

    def __init__(self, models_dir: Path):
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.metrics = {}
        self.comparison_results = []

    def train_all(self, data_path: Path, cv_folds: int = 5, n_search_iter: int = 30) -> dict:
        """
        Full training pipeline:
        1. Load data, stratified split
        2. Fit preprocessor on train only
        3. Compare multiple architectures for each target
        4. Select best model, run hyperparameter search
        5. Generate all evaluation artifacts (SHAP, plots, reports)
        6. Save everything
        """
        print(f"\n{'='*65}")
        print("  ADDOHA AI INVESTMENT AGENT — MODEL TRAINING")
        print(f"{'='*65}")

        # ── Load and split ────────────────────────────────────────────────
        print(f"\n[1/7] Loading data from {data_path}")
        df = pd.read_csv(data_path)
        print(f"  Dataset: {len(df)} samples")

        df_train, df_test = train_test_split(
            df, test_size=0.20, random_state=42,
            stratify=df["recommendation"],
        )
        print(f"  Train: {len(df_train)}, Test: {len(df_test)}")

        # ── Preprocess ────────────────────────────────────────────────────
        print(f"\n[2/7] Fitting preprocessor (train set only)")
        preprocessor = AddohaPreprocessor()
        X_train, df_train_eng = preprocessor.fit_transform(df_train)
        X_test = preprocessor.transform(df_test)
        preprocessor.save(self.models_dir / MODEL_FILES["preprocessor"])
        print(f"  Feature matrix: {X_train.shape}")

        # Extract targets
        y = {
            "roi_train":  df_train["actual_roi_pct"].values,
            "roi_test":   df_test["actual_roi_pct"].values,
            "risk_train": df_train["risk_level"].values,
            "risk_test":  df_test["risk_level"].values,
            "ttp_train":  df_train["actual_ttp_months"].values,
            "ttp_test":   df_test["actual_ttp_months"].values,
            "rec_train":  df_train["recommendation"].values,
            "rec_test":   df_test["recommendation"].values,
        }

        # ── Model comparison (all architectures) ─────────────────────────
        print(f"\n[3/7] Comparing model architectures")
        self._compare_all_models(X_train, X_test, y, cv_folds)

        # ── Train best models with hyperparameter tuning ──────────────────
        print(f"\n[4/7] Training final models with hyperparameter search (n_iter={n_search_iter})")
        best_roi = self._train_roi(X_train, y["roi_train"], X_test, y["roi_test"], cv_folds, n_search_iter)
        best_risk = self._train_risk(X_train, y["risk_train"], X_test, y["risk_test"], cv_folds, n_search_iter)
        best_ttp = self._train_ttp(X_train, y["ttp_train"], X_test, y["ttp_test"], cv_folds, n_search_iter)
        best_rec = self._train_recommendation(X_train, y["rec_train"], X_test, y["rec_test"], cv_folds, n_search_iter)

        # ── SHAP analysis ─────────────────────────────────────────────────
        print(f"\n[5/7] SHAP feature importance analysis")
        self._compute_shap(best_roi, X_train, "ROI")

        # ── Learning curves ───────────────────────────────────────────────
        print(f"\n[6/7] Generating learning curves and evaluation plots")
        self._plot_learning_curves(best_roi, X_train, y["roi_train"], "ROI_Regression")
        self._plot_learning_curves(best_risk, X_train, y["risk_train"], "Risk_Classification")

        # Confusion matrices
        self._plot_confusion_matrix(best_risk, X_test, y["risk_test"], RISK_LABELS, "Risk")
        self._plot_confusion_matrix(best_rec, X_test, y["rec_test"], RECOMMENDATION_LABELS, "Recommendation")

        # ROC curves
        self._plot_roc_curves(best_risk, X_test, y["risk_test"], RISK_LABELS, "Risk")
        self._plot_roc_curves(best_rec, X_test, y["rec_test"], RECOMMENDATION_LABELS, "Recommendation")

        # Prediction scatter plots
        self._plot_prediction_scatter(best_roi, X_test, y["roi_test"], "ROI")
        self._plot_prediction_scatter(best_ttp, X_test, y["ttp_test"], "TTP")

        # ── Save metadata ─────────────────────────────────────────────────
        print(f"\n[7/7] Saving models and metadata")
        comparison_df = pd.DataFrame(self.comparison_results)
        comparison_df.to_csv(self.models_dir / MODEL_FILES["model_comparison"], index=False)

        metadata = {
            "training_date":    datetime.now().isoformat(),
            "n_train":          len(df_train),
            "n_test":           len(df_test),
            "n_features":       X_train.shape[1],
            "feature_names":    FEATURE_NAMES,
            "metrics":          self.metrics,
            "class_distribution": {
                "recommendation": df["recommendation"].value_counts().to_dict(),
                "risk_level":     df["risk_level"].value_counts().to_dict(),
            },
            "data_stats": {
                "actual_roi_mean":  round(df["actual_roi_pct"].mean(), 1),
                "actual_roi_std":   round(df["actual_roi_pct"].std(), 1),
                "projected_roi_mean": round(df["projected_roi_pct"].mean(), 1),
            },
        }
        with open(self.models_dir / MODEL_FILES["metadata"], "w") as f:
            json.dump(metadata, f, indent=2)

        print(f"\n{'='*65}")
        print("  TRAINING COMPLETE")
        print(f"  Models saved to: {self.models_dir}")
        print(f"  Reports saved to: {FIGURES_DIR}")
        print(f"{'='*65}\n")
        return self.metrics

    # ──────────────────────────────────────────────────────────────────────
    # Model comparison across all architectures
    # ──────────────────────────────────────────────────────────────────────

    def _compare_all_models(self, X_train, X_test, y, cv_folds):
        """Quick comparison of all architectures (default params) on all targets."""
        targets = [
            ("ROI (regression)",            "roi_train",  "roi_test",  "regression"),
            ("Risk (classification)",       "risk_train", "risk_test", "classification"),
            ("TTP (regression)",            "ttp_train",  "ttp_test",  "regression"),
            ("Recommendation (classification)", "rec_train",  "rec_test",  "classification"),
        ]

        for target_name, train_key, test_key, task_type in targets:
            print(f"\n  --- {target_name} ---")
            for model_name, cfg in MODEL_CONFIGS.items():
                try:
                    if task_type == "regression":
                        model = _make_regressor(cfg["type"])
                        model.fit(X_train, y[train_key])
                        pred = model.predict(X_test)
                        r2  = round(r2_score(y[test_key], pred), 4)
                        mae = round(mean_absolute_error(y[test_key], pred), 3)
                        print(f"    {model_name:25s}  R²={r2:.4f}  MAE={mae:.3f}")
                        self.comparison_results.append({
                            "target": target_name, "model": model_name,
                            "R2": r2, "MAE": mae, "F1": None, "Accuracy": None,
                        })
                    else:
                        model = _make_classifier(cfg["type"])
                        model.fit(X_train, y[train_key])
                        pred = model.predict(X_test)
                        f1  = round(f1_score(y[test_key], pred, average="macro"), 4)
                        acc = round(accuracy_score(y[test_key], pred), 4)
                        print(f"    {model_name:25s}  F1={f1:.4f}  Acc={acc:.4f}")
                        self.comparison_results.append({
                            "target": target_name, "model": model_name,
                            "R2": None, "MAE": None, "F1": f1, "Accuracy": acc,
                        })
                except Exception as e:
                    print(f"    {model_name:25s}  FAILED: {e}")

    # ──────────────────────────────────────────────────────────────────────
    # Individual model training with hyperparameter search
    # ──────────────────────────────────────────────────────────────────────

    def _train_roi(self, X_train, y_train, X_test, y_test, cv, n_iter):
        print("\n  Training ROI model (XGBoost + RandomizedSearchCV)...")
        base = XGBRegressor(random_state=42, n_jobs=-1, verbosity=0)
        search = RandomizedSearchCV(
            base, MODEL_CONFIGS["XGBoost"]["param_grid"],
            n_iter=n_iter, cv=cv, scoring="r2", random_state=42, n_jobs=-1,
        )
        search.fit(X_train, y_train)
        best = search.best_estimator_
        pred = best.predict(X_test)
        self.metrics["roi"] = {
            "r2":  round(r2_score(y_test, pred), 4),
            "mae": round(mean_absolute_error(y_test, pred), 3),
            "rmse": round(np.sqrt(mean_squared_error(y_test, pred)), 3),
            "best_params": {k: (int(v) if isinstance(v, (np.integer,)) else v)
                           for k, v in search.best_params_.items()},
        }
        joblib.dump(best, self.models_dir / MODEL_FILES["roi_model"])
        print(f"    R²={self.metrics['roi']['r2']:.4f}, "
              f"MAE={self.metrics['roi']['mae']:.2f}%, "
              f"RMSE={self.metrics['roi']['rmse']:.2f}%")
        return best

    def _train_risk(self, X_train, y_train, X_test, y_test, cv, n_iter):
        print("\n  Training Risk model (LightGBM + RandomizedSearchCV)...")
        base = LGBMClassifier(random_state=42, n_jobs=-1, verbose=-1)
        search = RandomizedSearchCV(
            base, MODEL_CONFIGS["LightGBM"]["param_grid"],
            n_iter=n_iter, cv=cv, scoring="f1_macro", random_state=42, n_jobs=-1,
        )
        search.fit(X_train, y_train)
        best = search.best_estimator_
        pred = best.predict(X_test)
        self.metrics["risk"] = {
            "f1_macro":  round(f1_score(y_test, pred, average="macro"), 4),
            "accuracy":  round(accuracy_score(y_test, pred), 4),
            "report":    classification_report(y_test, pred, labels=RISK_LABELS, output_dict=True),
        }
        joblib.dump(best, self.models_dir / MODEL_FILES["risk_model"])
        print(f"    F1-macro={self.metrics['risk']['f1_macro']:.4f}, "
              f"Accuracy={self.metrics['risk']['accuracy']:.4f}")
        print(classification_report(y_test, pred, labels=RISK_LABELS))
        return best

    def _train_ttp(self, X_train, y_train, X_test, y_test, cv, n_iter):
        print("\n  Training TTP model (XGBoost + RandomizedSearchCV)...")
        base = XGBRegressor(random_state=42, n_jobs=-1, verbosity=0, objective="reg:absoluteerror")
        search = RandomizedSearchCV(
            base, MODEL_CONFIGS["XGBoost"]["param_grid"],
            n_iter=n_iter, cv=cv, scoring="neg_mean_absolute_error",
            random_state=42, n_jobs=-1,
        )
        search.fit(X_train, y_train)
        best = search.best_estimator_
        pred = best.predict(X_test)
        self.metrics["ttp"] = {
            "mae": round(mean_absolute_error(y_test, pred), 2),
            "r2":  round(r2_score(y_test, pred), 4),
        }
        joblib.dump(best, self.models_dir / MODEL_FILES["ttp_model"])
        print(f"    MAE={self.metrics['ttp']['mae']:.1f} months, "
              f"R²={self.metrics['ttp']['r2']:.4f}")
        return best

    def _train_recommendation(self, X_train, y_train, X_test, y_test, cv, n_iter):
        print("\n  Training Recommendation model (LightGBM + RandomizedSearchCV)...")
        base = LGBMClassifier(random_state=42, n_jobs=-1, verbose=-1)
        search = RandomizedSearchCV(
            base, MODEL_CONFIGS["LightGBM"]["param_grid"],
            n_iter=n_iter, cv=cv, scoring="f1_macro", random_state=42, n_jobs=-1,
        )
        search.fit(X_train, y_train)
        best = search.best_estimator_
        pred = best.predict(X_test)
        self.metrics["recommendation"] = {
            "f1_macro":  round(f1_score(y_test, pred, average="macro"), 4),
            "accuracy":  round(accuracy_score(y_test, pred), 4),
            "report":    classification_report(y_test, pred, labels=RECOMMENDATION_LABELS, output_dict=True),
        }
        joblib.dump(best, self.models_dir / MODEL_FILES["recommendation_model"])
        print(f"    F1-macro={self.metrics['recommendation']['f1_macro']:.4f}, "
              f"Accuracy={self.metrics['recommendation']['accuracy']:.4f}")
        print(classification_report(y_test, pred, labels=RECOMMENDATION_LABELS))
        return best

    # ──────────────────────────────────────────────────────────────────────
    # SHAP analysis
    # ──────────────────────────────────────────────────────────────────────

    def _compute_shap(self, model, X_train, name):
        try:
            import shap
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_train[:500])

            # Save explainer for inference
            joblib.dump(explainer, self.models_dir / MODEL_FILES["shap_explainer"])

            # Summary plot
            fig, ax = plt.subplots(figsize=(10, 8))
            shap.summary_plot(shap_values, X_train[:500],
                              feature_names=FEATURE_NAMES,
                              show=False, max_display=20)
            plt.tight_layout()
            plt.savefig(FIGURES_DIR / "shap" / f"shap_summary_{name}.png", dpi=150, bbox_inches="tight")
            plt.close()

            # Bar plot (mean absolute SHAP)
            fig, ax = plt.subplots(figsize=(10, 8))
            shap.summary_plot(shap_values, X_train[:500],
                              feature_names=FEATURE_NAMES, plot_type="bar",
                              show=False, max_display=20)
            plt.tight_layout()
            plt.savefig(FIGURES_DIR / "shap" / f"shap_bar_{name}.png", dpi=150, bbox_inches="tight")
            plt.close()
            print(f"    SHAP plots saved for {name}")
        except Exception as e:
            print(f"    SHAP failed (non-critical): {e}")

    # ──────────────────────────────────────────────────────────────────────
    # Evaluation plots
    # ──────────────────────────────────────────────────────────────────────

    def _plot_learning_curves(self, model, X, y, title):
        try:
            train_sizes, train_scores, val_scores = learning_curve(
                model, X, y, cv=5,
                train_sizes=np.linspace(0.1, 1.0, 8),
                scoring="r2" if hasattr(model, "predict") and not hasattr(model, "predict_proba") or "Regression" in title else "f1_macro",
                n_jobs=-1, random_state=42,
            )
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.fill_between(train_sizes,
                            train_scores.mean(axis=1) - train_scores.std(axis=1),
                            train_scores.mean(axis=1) + train_scores.std(axis=1), alpha=0.1, color="blue")
            ax.fill_between(train_sizes,
                            val_scores.mean(axis=1) - val_scores.std(axis=1),
                            val_scores.mean(axis=1) + val_scores.std(axis=1), alpha=0.1, color="orange")
            ax.plot(train_sizes, train_scores.mean(axis=1), "o-", color="blue", label="Training score")
            ax.plot(train_sizes, val_scores.mean(axis=1), "o-", color="orange", label="Cross-validation score")
            ax.set_xlabel("Training set size")
            ax.set_ylabel("Score")
            ax.set_title(f"Learning Curve — {title}")
            ax.legend(loc="best")
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(FIGURES_DIR / "learning_curves" / f"lc_{title}.png", dpi=150)
            plt.close()
            print(f"    Learning curve saved: {title}")
        except Exception as e:
            print(f"    Learning curve failed for {title}: {e}")

    def _plot_confusion_matrix(self, model, X_test, y_test, labels, name):
        pred = model.predict(X_test)
        cm = confusion_matrix(y_test, pred, labels=labels)
        fig, ax = plt.subplots(figsize=(7, 6))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=labels, yticklabels=labels, ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"Confusion Matrix — {name}")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "confusion_matrices" / f"cm_{name}.png", dpi=150)
        plt.close()
        print(f"    Confusion matrix saved: {name}")

    def _plot_roc_curves(self, model, X_test, y_test, labels, name):
        try:
            y_bin = label_binarize(y_test, classes=labels)
            if hasattr(model, "predict_proba"):
                y_score = model.predict_proba(X_test)
            else:
                return
            fig, ax = plt.subplots(figsize=(8, 6))
            for i, label in enumerate(labels):
                fpr, tpr, _ = roc_curve(y_bin[:, i], y_score[:, i])
                roc_auc = auc(fpr, tpr)
                ax.plot(fpr, tpr, label=f"{label} (AUC={roc_auc:.3f})")
            ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
            ax.set_xlabel("False Positive Rate")
            ax.set_ylabel("True Positive Rate")
            ax.set_title(f"ROC Curves — {name}")
            ax.legend(loc="lower right")
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(FIGURES_DIR / "roc_curves" / f"roc_{name}.png", dpi=150)
            plt.close()
            print(f"    ROC curves saved: {name}")
        except Exception as e:
            print(f"    ROC curve failed for {name}: {e}")

    def _plot_prediction_scatter(self, model, X_test, y_test, name):
        pred = model.predict(X_test)
        fig, ax = plt.subplots(figsize=(7, 7))
        ax.scatter(y_test, pred, alpha=0.3, s=10, c="steelblue")
        mn, mx = min(y_test.min(), pred.min()), max(y_test.max(), pred.max())
        ax.plot([mn, mx], [mn, mx], "r--", linewidth=2, label="Perfect prediction")
        ax.set_xlabel(f"Actual {name}")
        ax.set_ylabel(f"Predicted {name}")
        ax.set_title(f"Actual vs Predicted — {name}")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / f"scatter_{name}.png", dpi=150)
        plt.close()
        print(f"    Scatter plot saved: {name}")
