# Addoha AI Investment Decision Agent

An end-to-end machine learning system that analyses Moroccan real estate investment opportunities and provides data-driven recommendations. Built for Addoha Group as a capstone project.

The system predicts **ROI**, **risk level**, **time to profitability**, and an investment **recommendation** (Pursue / Adjust / Reject) for proposed real estate projects across 8 Moroccan regions.

---

## Table of Contents

- [Key Features](#key-features)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Documentation](#documentation)
  - [CONTEXT.md](#-contextmd)
  - [FINANCIAL_ANALYSIS.md](#-financial_analysismd)
  - [FEATURE_ENGINEERING_AND_SHAP.md](#-feature_engineering_and_shapmd)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Usage](#usage)
- [How It Works](#how-it-works)
- [Model Performance](#model-performance)
- [3-Year Roadmap](#3-year-roadmap)
- [Demo Use Cases](#demo-use-cases)
- [Moroccan Market Data Sources](#moroccan-market-data-sources)

---

## Key Features

- **4 ML Models**: Specialised models for ROI (XGBoost), Risk (LightGBM), Time-to-Profit (XGBoost), and Recommendation (LightGBM)
- **Stochastic Simulation**: 8,000 training samples generated via lifecycle simulation with 6 hidden variables (market cycles, cost overruns, regulatory delays, competition, buyer sentiment, interest rate drift)
- **ROI Gap Analysis**: Compares ML-predicted ROI vs. deterministic projected ROI to quantify expected deviation from spreadsheet estimates
- **SHAP Explainability**: Per-prediction feature attributions explain why each decision was made
- **8 Moroccan Regions**: Casablanca, Rabat, Marrakech, Tangier, Agadir, Fes, Meknes, Oujda — each with real market parameters
- **3 Project Types**: Social housing (with government subsidies), mid-range, and premium
- **Production Web App**: 7-page Streamlit interface with landing page, interactive charts, batch analysis, regional comparison, and sensitivity analysis
- **CLI Interface**: Full command-line tools for data generation, training, prediction, and evaluation

---

## Technology Stack

| Category | Technology | Purpose |
|----------|-----------|---------|
| **ML Models** | XGBoost 2.0+, LightGBM 4.3+ | Gradient boosted trees for regression & classification |
| **ML Pipeline** | scikit-learn 1.4+ | Preprocessing, hyperparameter search (RandomizedSearchCV), evaluation metrics |
| **Explainability** | SHAP 0.44+ | TreeExplainer for per-prediction feature attributions |
| **Data Validation** | Pydantic 2.6+ | Input/output schema validation with type safety |
| **Web Interface** | Streamlit 1.32+ | Interactive 7-page dashboard |
| **Visualization** | Plotly 5.19+, Matplotlib, Seaborn | Interactive charts, evaluation plots |
| **CLI** | Click 8.1+, Rich 13.7+ | Command-line interface with formatted output |
| **Data Processing** | Pandas 2.2+, NumPy 1.26+ | Data manipulation and numerical computation |
| **Serialization** | Joblib 1.3+ | Model persistence |
| **Language** | Python 3.9+ | Core language |

---

## Project Structure

```
Addoha Capstone/
├── addoha/                              # Main Python package
│   ├── config.py                        # Central configuration (regions, features, model params)
│   ├── data/
│   │   ├── generator.py                 # Stochastic lifecycle simulator (training data)
│   │   ├── preprocessor.py              # Feature engineering (13 raw -> 26 total features)
│   │   └── schemas.py                   # Pydantic input/output validation schemas
│   ├── models/
│   │   └── trainer.py                   # Training orchestrator (5-model comparison, tuning)
│   ├── inference/
│   │   ├── predictor.py                 # Prediction engine (ML-first + guardrails)
│   │   └── explainer.py                 # Explanation generator (SHAP + domain rules)
│   ├── evaluation/
│   │   └── metrics.py                   # Metrics reporting utilities
│   └── interface/
│       ├── cli.py                       # Click CLI (7 commands)
│       └── web_app.py                   # Streamlit web app (7 pages)
│
├── .streamlit/
│   └── config.toml                      # Streamlit theme (Addoha brand colours)
│
├── scripts/
│   ├── train_light.py                   # Lightweight training (memory-friendly)
│   ├── demo.py                          # Demo: 5 representative projects
│   └── run_pipeline.sh                  # Full automated pipeline
│
├── data/raw/training.csv                # 8,000 synthetic training samples
├── models/saved/                        # Trained model artifacts (7 files)
├── reports/figures/                     # Evaluation plots (SHAP, confusion matrices, ROC, scatter)
│
├── Addoha.png                           # Addoha Group logo
├── CONTEXT.md                           # Detailed project context and domain background
├── requirements.txt                     # Python dependencies
└── setup.py                             # Package installation
```

---

## Documentation

### 📖 [CONTEXT.md](CONTEXT.md)
Comprehensive project context covering:
- Business problem and market opportunity
- Data sources and model architecture
- Hidden variable descriptions (market cycles, cost overruns, etc.)
- Regional profiles and parameters
- Validation methodology

### 💰 [FINANCIAL_ANALYSIS.md](FINANCIAL_ANALYSIS.md)
Detailed financial analysis including:
- Project profitability modeling
- ROI and risk calculations
- 3-year business impact projections
- Regional market benchmarks
- Investment decision criteria

### 🔬 [FEATURE_ENGINEERING_AND_SHAP.md](FEATURE_ENGINEERING_AND_SHAP.md)
Technical reference for the ML pipeline covering:
- All 13 raw input features with units and descriptions
- All 13 engineered features with exact formulas and the reasoning behind each
- How to read the SHAP bar chart (bar colour, length, direction)
- SHAP values explained in plain language with a worked example
- SHAP vs Global Feature Importance — when to use each
- Practical guidance for using SHAP values in investment committee presentations

---

## Installation

### Prerequisites

- Python 3.9 or higher
- pip

### Setup

```bash
# Clone or navigate to the project directory
cd "Addoha Capstone"

# Install dependencies
pip install -r requirements.txt

# Install the package in development mode
pip install -e .
```

---

## Quick Start

The project comes with **pre-trained models** and **pre-generated data**. You can start using it immediately:

### Option 1: Run the Demo

```bash
python scripts/demo.py
```

This runs 5 representative projects and shows predictions with explanations.

### Option 2: Launch the Web App

```bash
streamlit run addoha/interface/web_app.py
```

Opens an interactive dashboard at `http://localhost:8501`.

### Option 3: Use the CLI

```bash
# Interactive prediction
addoha predict --interactive

# Evaluate model performance
addoha evaluate
```

---

## Usage

### Command-Line Interface

The CLI provides 7 commands:

```bash
# Generate synthetic training data (8,000 samples by default)
addoha generate-data --samples 8000 --seed 42

# Train all models with hyperparameter search
addoha train --data data/raw/training.csv --search-iter 30

# Interactive single prediction
addoha predict --interactive

# Predict from a JSON file
addoha predict --input project.json

# Batch prediction from CSV
addoha batch-predict --input projects.csv --output results.csv

# View model performance metrics
addoha evaluate

# Launch the Streamlit web app
addoha serve --port 8501
```

### Lightweight Training (Recommended)

For machines with limited RAM, use the memory-friendly training script:

```bash
python scripts/train_light.py
```

This trains one model at a time with `n_jobs=1` and reduced hyperparameter search.

### Web Application

The Streamlit app has 7 pages:

| Page | Description |
|------|-------------|
| **Home** | Landing page — company overview, model summary, 3-year roadmap, key metrics |
| **Predict** | Input project parameters, get prediction with SHAP explanation, ROI gauge, radar chart |
| **Batch Analysis** | Upload CSV with multiple projects, get bulk predictions with distribution charts |
| **Regional Compare** | Compare the same project profile across all 8 Moroccan regions |
| **Sensitivity** | Sweep one parameter (e.g., land price) and see how ROI and recommendation change |
| **Model Performance** | View confusion matrices, ROC curves, SHAP plots, scatter plots, training metrics |
| **About** | Methodology documentation, data sources, hidden variable descriptions |

### JSON Input Format

```json
{
  "project_name": "My Project",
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

### Input Parameters

| Parameter | Range | Description |
|-----------|-------|-------------|
| `region` | 8 options | Casablanca, Rabat, Marrakech, Tangier, Agadir, Fes, Meknes, Oujda |
| `project_type` | 3 options | social, mid_range, premium |
| `land_price_per_m2` | 0 - 50,000 MAD | Land acquisition cost (0 for subsidised social housing) |
| `construction_cost_per_m2` | 1,500 - 15,000 MAD | All-in construction cost |
| `expected_selling_price_per_m2` | 1,500 - 80,000 MAD | Target selling price |
| `num_units` | 5 - 1,000 | Number of residential units |
| `total_area_m2` | 500+ m² | Total gross floor area |
| `demographic_score` | 1.0 - 10.0 | Population growth / urbanization attractiveness |
| `infrastructure_score` | 1.0 - 10.0 | Road, utility, and amenity quality |
| `market_demand_score` | 1.0 - 10.0 | Current buyer demand in the area |
| `sales_velocity_score` | 1.0 - 10.0 | Historical sales speed |
| `financing_rate` | 3% - 15% | Annual bank loan interest rate |
| `project_duration_months` | 12 - 84 | Estimated construction duration |

### Prediction Output

Each prediction returns:

| Output | Description |
|--------|-------------|
| **Predicted ROI** | ML-predicted actual return on investment (%) |
| **Projected ROI** | Deterministic accounting formula estimate (%) |
| **ROI Gap** | predicted - projected (model's value-add in percentage points) |
| **Risk Level** | Low / Medium / High |
| **Time to Profit** | Estimated months until breakeven (12-84) |
| **Recommendation** | Pursue / Adjust / Reject |
| **Confidence** | Model's probability for the recommended action (0-100%) |
| **SHAP Values** | Per-feature contribution to the ROI prediction |
| **Explanation** | Summary, key drivers, warnings, suggestions, benchmark comparison |

---

## How It Works

### Architecture Overview

```
Observable Features (13)          Hidden Variables (6)
         |                               |
         v                               v
  Feature Engineering (13)     Stochastic Simulation
         |                               |
         v                               v
   26 Input Features            Actual Outcomes (targets)
         |                               |
         +--------> ML Training <--------+
                        |
                        v
              4 Trained Models
         (ROI, Risk, TTP, Recommendation)
                        |
         New Project -> Predict -> Guardrails -> Output
                        |
                   SHAP Explainer
                        |
                   Explanation
```

### Training Pipeline

1. **Data Generation**: 8,000 projects simulated with stochastic lifecycle (hidden market cycles, cost overruns, delays, competition, sentiment, rate drift)
2. **Feature Engineering**: 13 raw features expanded to 26 with financial ratios, composite scores, and break-even analysis
3. **Model Comparison**: 5 architectures (XGBoost, RandomForest, LightGBM, GradientBoosting, DecisionTree) compared on all 4 targets
4. **Hyperparameter Tuning**: RandomizedSearchCV selects optimal parameters for each best model
5. **SHAP Analysis**: TreeExplainer computes global feature importance
6. **Evaluation**: Confusion matrices, ROC curves, scatter plots saved to `reports/figures/`

### Inference Pipeline

1. **Validate** input via Pydantic schema
2. **Preprocess**: engineer 13 additional features, encode region/type, scale
3. **Predict**: 4 independent ML models produce ROI, risk, TTP, recommendation
4. **Guardrails**: decision matrix overrides only on extreme inconsistency
5. **Project**: compute deterministic ROI from accounting formula
6. **Gap**: ROI gap = ML prediction - formula projection
7. **Explain**: SHAP values + domain rules generate natural language explanation

---

## Model Performance

Trained on 8,000 stochastic samples with class-balanced sampling:

| Target | Model | Metric | Score |
|--------|-------|--------|-------|
| **ROI** | XGBoost | R² | 0.998 |
| | | MAE | 1.27% |
| **Risk Level** | LightGBM | F1 (macro) | 0.957 |
| | | Accuracy | 95.5% |
| **Time to Profit** | XGBoost | R² | 0.982 |
| | | MAE | 0.6 months |
| **Recommendation** | LightGBM | F1 (macro) | 0.959 |
| | | Accuracy | 97.9% |

All models were compared against Random Forest, Gradient Boosting, and Decision Tree baselines. XGBoost and LightGBM were selected as final models, tuned via RandomizedSearchCV.

---

## 3-Year Roadmap

The AI agent is delivered in 2026 as a decision-support tool. The following roadmap outlines the planned rollout and projected business impact for Addoha Group:

| | 2026 (Now) | 2027 | 2028 |
|---|---|---|---|
| **AI Phase** | Model delivered — dashboard prototype ready | Pilot across all 8 regions, retraining on real outcomes | Full ERP integration, automated pre-screening |
| **Planned Capex** | 2.1 B MAD | 2.3 B MAD | 2.5 B MAD |
| **Target Revenue** | 3.4 B MAD | 3.7 B MAD | 4.1 B MAD |
| **Target Units** | 6,200 | 6,800 | 7,500 |
| **Expected Net Margin** | 5.4% (baseline) | 6.1% | 7.0% |
| **AI Coverage** | Model delivered (validation begins) | All regional committees onboarded | Autonomous pre-screening |

---

## Demo Use Cases

The demo (`scripts/demo.py`) showcases 5 representative projects spanning the full spectrum of investment decisions:

### 1. Casablanca Palmier Premium Tower

| Parameter | Value |
|-----------|-------|
| Region | Casablanca (Tier 1) |
| Type | Premium |
| Land | 7,000 MAD/m² |
| Construction | 8,500 MAD/m² |
| Selling | 38,000 MAD/m² |
| Units | 50 |

**Result**: **Pursue** (100% confidence) — Predicted ROI +112%, Risk Low, TTP 37 months. Premium project in Morocco's strongest market. Wide safety margin (120%) absorbs hidden shocks.

### 2. Rabat Agdal Mid-Range Residences

| Parameter | Value |
|-----------|-------|
| Region | Rabat (Tier 1) |
| Type | Mid-range |
| Land | 4,500 MAD/m² |
| Construction | 5,000 MAD/m² |
| Selling | 22,000 MAD/m² |
| Units | 100 |

**Result**: **Pursue** (97% confidence) — Predicted ROI +75%, Risk Low, TTP 35 months. Strong fundamentals in the capital city.

### 3. Tangier Logistics Belt Mid-Range

| Parameter | Value |
|-----------|-------|
| Region | Tangier (Tier 2) |
| Type | Mid-range |
| Land | 4,000 MAD/m² |
| Construction | 4,500 MAD/m² |
| Selling | 13,500 MAD/m² |
| Units | 90 |

**Result**: **Pursue** (51% confidence) — Predicted ROI +7.1%, Risk Medium, TTP 39 months. Borderline project with low confidence signalling uncertainty.

### 4. Agadir Coastal Mid-Range (Marginal)

| Parameter | Value |
|-----------|-------|
| Region | Agadir (Tier 2) |
| Type | Mid-range |
| Land | 7,000 MAD/m² |
| Construction | 5,500 MAD/m² |
| Selling | 15,000 MAD/m² |
| Units | 100 |

**Result**: **Reject** (100% confidence) — Predicted ROI -28.9%, Risk Medium, TTP 46 months. Selling price insufficient for the cost structure.

### 5. Oujda Peripheral Social Housing (Distressed)

| Parameter | Value |
|-----------|-------|
| Region | Oujda (Tier 3) |
| Type | Social |
| Land | 800 MAD/m² |
| Construction | 2,500 MAD/m² |
| Selling | 2,900 MAD/m² |
| Units | 300 |

**Result**: **Reject** (100% confidence) — Predicted ROI -37.5%, Risk High, TTP 63 months. Social housing in an emerging market with negative safety margin. Despite government subsidies, the combination of low demand and tight price cap makes this unviable.

---

## Moroccan Market Data Sources

| Source | Website | Data Used |
|--------|---------|-----------|
| Bank Al-Maghrib | bkam.ma | Key interest rate, commercial loan rate ranges |
| HCP (Haut-Commissariat au Plan) | hcp.ma | Population, urbanization rates, housing deficit |
| BKAM/ANHRT Price Index | bkam.ma | Real estate selling prices by region |
| FNBTP | fnbtp.ma | Construction cost benchmarks |
| Ministry of Housing (MHPV) | mhpv.gov.ma | Housing demand, social housing programme (Law 18-00) |
| Al Omrane Group | alomrane.gov.ma | Subsidised land programme details |

---

## Retraining the Models

To regenerate data and retrain from scratch:

```bash
# Step 1: Generate new training data
addoha generate-data --samples 8000 --seed 42

# Step 2: Train (lightweight, memory-friendly)
python scripts/train_light.py

# Step 3: Verify
python scripts/demo.py

# Step 4: Launch web app
streamlit run addoha/interface/web_app.py
```

---

## License

Capstone project for Addoha Group. All rights reserved.
