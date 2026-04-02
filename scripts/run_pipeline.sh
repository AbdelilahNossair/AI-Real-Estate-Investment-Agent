#!/bin/bash
# Full pipeline: install → generate data → train → evaluate → serve
set -e

echo "=================================================="
echo " Addoha AI Investment Agent — Full Pipeline"
echo "=================================================="

echo ""
echo "[1/5] Installing dependencies..."
pip install -e . --quiet

echo ""
echo "[2/5] Generating 5,000 synthetic training samples..."
addoha generate-data --samples 5000 --output data/raw/training.csv --seed 42

echo ""
echo "[3/5] Training all models (this may take 5–15 minutes)..."
addoha train --data data/raw/training.csv --models-dir models/saved

echo ""
echo "[4/5] Evaluating model performance..."
addoha evaluate --models-dir models/saved

echo ""
echo "[5/5] Launching web application on http://localhost:8501 ..."
addoha serve --port 8501
