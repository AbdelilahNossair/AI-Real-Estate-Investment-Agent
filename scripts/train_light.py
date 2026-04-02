"""
Lightweight training script — memory-friendly.
Trains one model at a time, no parallel jobs, minimal hyperparameter search.
Run: python scripts/train_light.py
"""
import sys, json, warnings, gc
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import (
    mean_absolute_error, r2_score, mean_squared_error,
    f1_score, accuracy_score, classification_report,
    confusion_matrix, roc_curve, auc,
)
from sklearn.preprocessing import label_binarize
from xgboost import XGBRegressor, XGBClassifier
from lightgbm import LGBMRegressor, LGBMClassifier

from addoha.config import (
    MODEL_FILES, FEATURE_NAMES, RECOMMENDATION_LABELS, RISK_LABELS,
    FIGURES_DIR,
)
from addoha.data.preprocessor import AddohaPreprocessor


# ── Paths ──────────────────────────────────────────────────────
DATA_PATH  = Path("data/raw/training.csv")
MODELS_DIR = Path("models/saved")
MODELS_DIR.mkdir(parents=True, exist_ok=True)
for sub in ["shap", "confusion_matrices", "roc_curves", "learning_curves"]:
    (FIGURES_DIR / sub).mkdir(parents=True, exist_ok=True)


def main():
    print(f"\n{'='*60}")
    print("  ADDOHA AI — LIGHTWEIGHT TRAINING")
    print(f"{'='*60}")

    # ── 1. Load & split ──────────────────────────────────────────
    print("\n[1/6] Loading data...")
    df = pd.read_csv(DATA_PATH)
    print(f"  {len(df)} samples loaded")

    df_train, df_test = train_test_split(
        df, test_size=0.20, random_state=42,
        stratify=df["recommendation"],
    )
    print(f"  Train: {len(df_train)}, Test: {len(df_test)}")

    # ── 2. Preprocess ────────────────────────────────────────────
    print("\n[2/6] Preprocessing...")
    preprocessor = AddohaPreprocessor()
    X_train, df_train_eng = preprocessor.fit_transform(df_train)
    X_test = preprocessor.transform(df_test)
    preprocessor.save(MODELS_DIR / MODEL_FILES["preprocessor"])
    print(f"  Feature matrix: {X_train.shape}")

    y_roi_tr   = df_train["actual_roi_pct"].values
    y_roi_te   = df_test["actual_roi_pct"].values
    y_risk_tr  = df_train["risk_level"].values
    y_risk_te  = df_test["risk_level"].values
    y_ttp_tr   = df_train["actual_ttp_months"].values
    y_ttp_te   = df_test["actual_ttp_months"].values
    y_rec_tr   = df_train["recommendation"].values
    y_rec_te   = df_test["recommendation"].values

    metrics = {}

    # ── 3. Train ROI model (XGBoost) ─────────────────────────────
    print("\n[3/6] Training ROI model (XGBoost)...")
    roi_params = {
        "n_estimators": [200, 400],
        "max_depth": [4, 6],
        "learning_rate": [0.05, 0.1],
        "subsample": [0.8],
        "colsample_bytree": [0.8],
    }
    roi_model = XGBRegressor(random_state=42, n_jobs=1, verbosity=0)
    roi_search = RandomizedSearchCV(
        roi_model, roi_params, n_iter=8, cv=3,
        scoring="r2", random_state=42, n_jobs=1,
    )
    roi_search.fit(X_train, y_roi_tr)
    best_roi = roi_search.best_estimator_
    roi_pred = best_roi.predict(X_test)
    metrics["roi"] = {
        "r2":  round(r2_score(y_roi_te, roi_pred), 4),
        "mae": round(mean_absolute_error(y_roi_te, roi_pred), 3),
        "rmse": round(float(np.sqrt(mean_squared_error(y_roi_te, roi_pred))), 3),
        "best_params": {k: (int(v) if isinstance(v, np.integer) else v)
                        for k, v in roi_search.best_params_.items()},
    }
    joblib.dump(best_roi, MODELS_DIR / MODEL_FILES["roi_model"])
    print(f"  R2={metrics['roi']['r2']:.4f}, MAE={metrics['roi']['mae']:.2f}%, RMSE={metrics['roi']['rmse']:.2f}%")
    del roi_search; gc.collect()

    # ── 4. Train Risk model (LightGBM) ───────────────────────────
    print("\n[4/6] Training Risk model (LightGBM)...")
    risk_params = {
        "n_estimators": [200, 400],
        "max_depth": [5, 7],
        "learning_rate": [0.05, 0.1],
        "num_leaves": [15, 31],
    }
    risk_model = LGBMClassifier(random_state=42, n_jobs=1, verbose=-1)
    risk_search = RandomizedSearchCV(
        risk_model, risk_params, n_iter=8, cv=3,
        scoring="f1_macro", random_state=42, n_jobs=1,
    )
    risk_search.fit(X_train, y_risk_tr)
    best_risk = risk_search.best_estimator_
    risk_pred = best_risk.predict(X_test)
    metrics["risk"] = {
        "f1_macro": round(f1_score(y_risk_te, risk_pred, average="macro"), 4),
        "accuracy": round(accuracy_score(y_risk_te, risk_pred), 4),
        "report":   classification_report(y_risk_te, risk_pred, labels=RISK_LABELS, output_dict=True),
    }
    joblib.dump(best_risk, MODELS_DIR / MODEL_FILES["risk_model"])
    print(f"  F1={metrics['risk']['f1_macro']:.4f}, Acc={metrics['risk']['accuracy']:.4f}")
    print(classification_report(y_risk_te, risk_pred, labels=RISK_LABELS))
    del risk_search; gc.collect()

    # ── 5. Train TTP model (XGBoost) ─────────────────────────────
    print("\n[5/6] Training TTP model (XGBoost)...")
    ttp_model = XGBRegressor(
        random_state=42, n_jobs=1, verbosity=0,
        objective="reg:absoluteerror",
        n_estimators=300, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
    )
    ttp_model.fit(X_train, y_ttp_tr)
    ttp_pred = ttp_model.predict(X_test)
    metrics["ttp"] = {
        "mae": round(mean_absolute_error(y_ttp_te, ttp_pred), 2),
        "r2":  round(r2_score(y_ttp_te, ttp_pred), 4),
    }
    joblib.dump(ttp_model, MODELS_DIR / MODEL_FILES["ttp_model"])
    print(f"  MAE={metrics['ttp']['mae']:.1f} months, R2={metrics['ttp']['r2']:.4f}")
    gc.collect()

    # ── 5b. Train Recommendation model (LightGBM) ────────────────
    print("\n  Training Recommendation model (LightGBM)...")
    rec_params = {
        "n_estimators": [200, 400],
        "max_depth": [5, 7],
        "learning_rate": [0.05, 0.1],
        "num_leaves": [15, 31],
    }
    rec_model = LGBMClassifier(random_state=42, n_jobs=1, verbose=-1)
    rec_search = RandomizedSearchCV(
        rec_model, rec_params, n_iter=8, cv=3,
        scoring="f1_macro", random_state=42, n_jobs=1,
    )
    rec_search.fit(X_train, y_rec_tr)
    best_rec = rec_search.best_estimator_
    rec_pred = best_rec.predict(X_test)
    metrics["recommendation"] = {
        "f1_macro": round(f1_score(y_rec_te, rec_pred, average="macro"), 4),
        "accuracy": round(accuracy_score(y_rec_te, rec_pred), 4),
        "report":   classification_report(y_rec_te, rec_pred, labels=RECOMMENDATION_LABELS, output_dict=True),
    }
    joblib.dump(best_rec, MODELS_DIR / MODEL_FILES["recommendation_model"])
    print(f"  F1={metrics['recommendation']['f1_macro']:.4f}, Acc={metrics['recommendation']['accuracy']:.4f}")
    print(classification_report(y_rec_te, rec_pred, labels=RECOMMENDATION_LABELS))
    del rec_search; gc.collect()

    # ── 6. SHAP + plots ──────────────────────────────────────────
    print("\n[6/6] Generating SHAP & evaluation plots...")

    # SHAP (small sample to save memory)
    try:
        import shap
        explainer = shap.TreeExplainer(best_roi)
        shap_vals = explainer.shap_values(X_train[:200])
        joblib.dump(explainer, MODELS_DIR / MODEL_FILES["shap_explainer"])

        plt.figure(figsize=(10, 7))
        shap.summary_plot(shap_vals, X_train[:200], feature_names=FEATURE_NAMES, show=False, max_display=15)
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "shap" / "shap_summary_ROI.png", dpi=120, bbox_inches="tight")
        plt.close()

        plt.figure(figsize=(10, 7))
        shap.summary_plot(shap_vals, X_train[:200], feature_names=FEATURE_NAMES, plot_type="bar", show=False, max_display=15)
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "shap" / "shap_bar_ROI.png", dpi=120, bbox_inches="tight")
        plt.close()
        print("  SHAP plots saved")
        del shap_vals; gc.collect()
    except Exception as e:
        print(f"  SHAP skipped: {e}")

    # Confusion matrices
    for name, model, X_te, y_te, labels in [
        ("Risk", best_risk, X_test, y_risk_te, RISK_LABELS),
        ("Recommendation", best_rec, X_test, y_rec_te, RECOMMENDATION_LABELS),
    ]:
        pred = model.predict(X_te)
        cm = confusion_matrix(y_te, pred, labels=labels)
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=labels, yticklabels=labels, ax=ax)
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        ax.set_title(f"Confusion Matrix — {name}")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "confusion_matrices" / f"cm_{name}.png", dpi=120)
        plt.close()
        print(f"  Confusion matrix saved: {name}")

    # ROC curves
    for name, model, X_te, y_te, labels in [
        ("Risk", best_risk, X_test, y_risk_te, RISK_LABELS),
        ("Recommendation", best_rec, X_test, y_rec_te, RECOMMENDATION_LABELS),
    ]:
        try:
            y_bin = label_binarize(y_te, classes=labels)
            y_score = model.predict_proba(X_te)
            fig, ax = plt.subplots(figsize=(7, 5))
            for i, label in enumerate(labels):
                fpr, tpr, _ = roc_curve(y_bin[:, i], y_score[:, i])
                roc_auc = auc(fpr, tpr)
                ax.plot(fpr, tpr, label=f"{label} (AUC={roc_auc:.3f})")
            ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
            ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
            ax.set_title(f"ROC — {name}")
            ax.legend(loc="lower right"); ax.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(FIGURES_DIR / "roc_curves" / f"roc_{name}.png", dpi=120)
            plt.close()
            print(f"  ROC curve saved: {name}")
        except Exception as e:
            print(f"  ROC skipped for {name}: {e}")

    # Scatter plots (actual vs predicted)
    for name, model, X_te, y_te in [("ROI", best_roi, X_test, y_roi_te), ("TTP", ttp_model, X_test, y_ttp_te)]:
        pred = model.predict(X_te)
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.scatter(y_te, pred, alpha=0.3, s=8, c="steelblue")
        mn, mx = min(y_te.min(), pred.min()), max(y_te.max(), pred.max())
        ax.plot([mn, mx], [mn, mx], "r--", lw=2, label="Perfect")
        ax.set_xlabel(f"Actual {name}"); ax.set_ylabel(f"Predicted {name}")
        ax.set_title(f"Actual vs Predicted — {name}")
        ax.legend(); ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / f"scatter_{name}.png", dpi=120)
        plt.close()
        print(f"  Scatter plot saved: {name}")

    # ── Save metadata ─────────────────────────────────────────────
    metadata = {
        "training_date": datetime.now().isoformat(),
        "n_train": len(df_train),
        "n_test": len(df_test),
        "n_features": X_train.shape[1],
        "feature_names": FEATURE_NAMES,
        "metrics": metrics,
        "class_distribution": {
            "recommendation": df["recommendation"].value_counts().to_dict(),
            "risk_level": df["risk_level"].value_counts().to_dict(),
        },
        "data_stats": {
            "actual_roi_mean": round(df["actual_roi_pct"].mean(), 1),
            "actual_roi_std": round(df["actual_roi_pct"].std(), 1),
            "projected_roi_mean": round(df["projected_roi_pct"].mean(), 1),
        },
    }
    # Save empty model comparison CSV (for web app compatibility)
    pd.DataFrame(columns=["target", "model", "R2", "MAE", "F1", "Accuracy"]).to_csv(
        MODELS_DIR / MODEL_FILES["model_comparison"], index=False
    )
    with open(MODELS_DIR / MODEL_FILES["metadata"], "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\n{'='*60}")
    print("  TRAINING COMPLETE")
    print(f"  Models: {MODELS_DIR}")
    print(f"  Plots:  {FIGURES_DIR}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
