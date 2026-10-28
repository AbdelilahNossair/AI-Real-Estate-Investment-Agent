# Addoha AI Investment Decision Agent

A Python capstone prototype for exploring Moroccan real-estate investment scenarios. It combines synthetic lifecycle simulation, feature engineering, four predictive targets, rule-based guardrails, SHAP explanations, a CLI, and a Streamlit interface.

The system estimates ROI, risk level, time to profitability, and a Pursue/Adjust/Reject recommendation. **Its training workflow uses simulated outcomes. Results describe that simulation and are not validated forecasts of real investment returns.**

## Features

- Region-aware scenarios for Casablanca, Rabat, Marrakech, Tangier, Agadir, Fes, Meknes, and Oujda.
- Social, mid-range, and premium project types.
- 13 model input features expanded to a 26-feature representation.
- ROI, risk, time-to-profit, and recommendation models.
- Deterministic financial projections alongside model predictions.
- Explanations, batch analysis, regional comparisons, and sensitivity views.

## Setup and quick start

Use a Python environment compatible with the dependency set. setup.py declares Python ≥3.9, but newer versions of the unbounded dependencies can impose a higher minimum; Python 3.11 is a practical starting point.

```bash
git clone https://github.com/AbdelilahNossair/AI-Real-Estate-Investment-Agent.git
cd AI-Real-Estate-Investment-Agent
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/demo.py
```

requirements.txt installs the local package in editable mode and adds the reporting/explanation dependencies. LightGBM/XGBoost may need platform-specific native runtime support. Saved joblib artifacts also depend on compatible library versions.

Launch the web interface:

```bash
streamlit run addoha/interface/web_app.py
# Or:
addoha serve --port 8501
```

The repository includes saved models under `models/saved/`. The generated training CSV and report figures are not present in the reviewed tree; generate/train before expecting those resources.

## CLI reference

```bash
addoha --help
addoha generate-data --samples 8000 --seed 42
addoha train --data data/raw/training.csv --search-iter 30
addoha predict --interactive
addoha predict --input project.json
addoha batch-predict --input projects.csv --output results.csv
addoha evaluate
```

Data generation defaults to `data/raw/training.csv`; model operations default to `models/saved/`. Run from the project root or provide explicit paths.

For lighter training, generate data first, then run:

```bash
python scripts/train_light.py
```

This uses sequential training and a smaller search configuration. Training overwrites saved artifacts, so preserve a copy when comparing runs. `scripts/run_pipeline.sh` is an alternative end-to-end workflow; it generates **5,000** samples, whereas the CLI generation default is 8,000.

## Example input

Save as `project.json`:

```json
{
  "project_name": "Example Mid-Range Project",
  "region": "Casablanca",
  "project_type": "mid_range",
  "land_price_per_m2": 5000,
  "construction_cost_per_m2": 5500,
  "expected_selling_price_per_m2": 18000,
  "num_units": 100,
  "total_area_m2": 12000,
  "demographic_score": 7.5,
  "infrastructure_score": 8.0,
  "market_demand_score": 7.8,
  "sales_velocity_score": 7.0,
  "financing_rate": 0.06,
  "project_duration_months": 30
}
```

| Field group | Units / validation |
| --- | --- |
| Region/project type | One of the supported region/type strings |
| Land price | MAD/m², 0–50,000 |
| Construction cost | MAD/m², 1,500–15,000 |
| Selling price | MAD/m², 1,500–80,000 |
| Units | Integer, 5–1,000 |
| Area | m², at least 500 |
| Four contextual scores | 1–10 |
| Financing rate | Decimal annual rate, 0.03–0.15 |
| Duration | Integer months, 12–84 |

The Pydantic validator also rejects selling prices below 70% of land-plus-construction unit cost. See `addoha/data/schemas.py` for the authoritative contract.

## Architecture

```text
Synthetic lifecycle generator -> training CSV
                               -> feature engineering
                               -> model fitting/evaluation
                               -> saved artifacts

New scenario -> validation -> feature engineering -> four predictions
             -> guardrails + financial calculations -> explanations/output
```

| Module | Responsibility |
| --- | --- |
| `addoha/config.py` | Regions, financial/model settings, feature names |
| `addoha/data/generator.py` | Stochastic outcome simulation |
| `addoha/data/preprocessor.py` | Derived features and transformations |
| `addoha/models/trainer.py` | Model comparison/tuning/export |
| `addoha/inference/predictor.py` | Prediction and decision orchestration |
| `addoha/inference/explainer.py` | SHAP and domain explanations |
| `addoha/evaluation/metrics.py` | Saved-metric reporting |
| `addoha/interface/` | Click CLI and Streamlit application |
| `scripts/` | Demo, lighter training, pipeline runner |

Web views cover Home, Predict, Batch Analysis, Regional Compare, Sensitivity, Model Performance, and About.

## Recorded model performance

The committed [metadata.json](models/saved/metadata.json) records a training date of 2026-04-01, 6,400 training rows, 1,600 test rows, and 26 features. Its recorded values are:

| Target | Metric | Saved value |
| --- | --- | --- |
| ROI | R² | 0.5176 |
| ROI | MAE | 19.196 percentage points |
| Risk | Macro F1 / accuracy | 0.7554 / 0.8044 |
| Time to profitability | R² / MAE | 0.8601 / 3.43 months |
| Recommendation | Macro F1 / accuracy | 0.4920 / 0.6831 |

These are existing metadata values, not a freshly rerun benchmark. The recommendation report's Adjust-class recall is approximately 0.0594, so aggregate accuracy masks substantial class-specific weakness. The saved artifacts and metadata should be regenerated together to establish a reproducible release.

## Reading predictions responsibly

Predicted ROI is the model estimate; projected ROI is a deterministic accounting calculation. The ROI gap is their difference in percentage points. Recommendation confidence is a model probability, not calibrated investment certainty. SHAP describes model attribution rather than proving causal financial drivers.

Regional assumptions and synthetic hidden variables shape the learned results. External outcome validation, calibration, sensitivity checks, dated source provenance, and a locked environment are necessary before operational use. Roadmap or revenue scenarios in supporting material should be treated as proposals/assumptions, not verified commercial outcomes.

## Further documentation and checks

- [Project context](CONTEXT.md)
- [Financial analysis](FINANCIAL_ANALYSIS.md)
- [Feature engineering and SHAP](FEATURE_ENGINEERING_AND_SHAP.md)

After setup, run the demo, inspect `addoha --help`, validate one JSON input, compare a batch export, and open Streamlit. pytest is listed in requirements, but no tests directory is included in the reviewed tree. No production deployment or external financial validation is asserted.

## Rights

The previous README identifies this as a capstone project for Addoha Group and states “All rights reserved.” No standalone license file is included. This documentation does not change that rights statement or imply official endorsement.
