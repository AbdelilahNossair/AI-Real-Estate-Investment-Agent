"""
Model evaluation, reporting, and sanity checks.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from addoha.config import MODEL_FILES, FIGURES_DIR


def load_metadata(models_dir: Path) -> dict:
    meta_path = Path(models_dir) / MODEL_FILES["metadata"]
    if not meta_path.exists():
        return {}
    with open(meta_path) as f:
        return json.load(f)


def load_comparison(models_dir: Path) -> pd.DataFrame:
    cmp_path = Path(models_dir) / MODEL_FILES["model_comparison"]
    if not cmp_path.exists():
        return pd.DataFrame()
    return pd.read_csv(cmp_path)


def print_metrics_report(models_dir: Path) -> None:
    metadata = load_metadata(models_dir)
    if not metadata:
        print("No metadata found. Train models first.")
        return

    print(f"\n{'='*65}")
    print("  ADDOHA AI INVESTMENT AGENT — MODEL PERFORMANCE REPORT")
    print(f"{'='*65}")
    print(f"  Training date   : {metadata.get('training_date', 'N/A')}")
    print(f"  Train / Test    : {metadata.get('n_train', '?')} / {metadata.get('n_test', '?')}")
    print(f"  Features        : {metadata.get('n_features', '?')}")

    stats = metadata.get("data_stats", {})
    print(f"  Actual ROI mean : {stats.get('actual_roi_mean', '?')}%")
    print(f"  Projected ROI   : {stats.get('projected_roi_mean', '?')}%")
    print(f"{'─'*65}")

    metrics = metadata.get("metrics", {})

    sections = [
        ("roi",            "ROI Prediction (Regression)",
         ["r2", "mae", "rmse"]),
        ("risk",           "Risk Classification",
         ["f1_macro", "accuracy"]),
        ("ttp",            "Time to Profit (Regression)",
         ["mae", "r2"]),
        ("recommendation", "Recommendation Classification",
         ["f1_macro", "accuracy"]),
    ]

    for key, title, metric_keys in sections:
        if key not in metrics:
            continue
        m = metrics[key]
        print(f"\n  {title}")
        for mk in metric_keys:
            if mk in m:
                label = mk.upper().replace("_", "-")
                print(f"    {label:12s}: {m[mk]}")
        if "best_params" in m:
            print(f"    Best params: {m['best_params']}")

    if "class_distribution" in metadata:
        cd = metadata["class_distribution"]
        print(f"\n  Training Data Distribution")
        print(f"    Recommendation: {cd.get('recommendation', {})}")
        print(f"    Risk Level:     {cd.get('risk_level', {})}")

    # ── Model comparison table ────────────────────────────────────────────
    cmp = load_comparison(models_dir)
    if not cmp.empty:
        print(f"\n  Model Comparison (all architectures, default params)")
        print(f"  {'─'*55}")
        for target in cmp["target"].unique():
            sub = cmp[cmp["target"] == target]
            print(f"\n  {target}:")
            for _, row in sub.iterrows():
                if pd.notna(row.get("R2")):
                    print(f"    {row['model']:25s}  R²={row['R2']:.4f}  MAE={row['MAE']:.3f}")
                elif pd.notna(row.get("F1")):
                    print(f"    {row['model']:25s}  F1={row['F1']:.4f}  Acc={row['Accuracy']:.4f}")

    # ── Report files ──────────────────────────────────────────────────────
    print(f"\n  Generated Report Files:")
    figs = FIGURES_DIR
    if figs.exists():
        for f in sorted(figs.rglob("*.png")):
            print(f"    {f.relative_to(figs.parent)}")

    print(f"\n{'='*65}\n")
