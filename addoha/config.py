"""
Domain configuration for the Addoha AI Investment Agent.

All numbers are anchored to real Moroccan market data:
  - Bank Al-Maghrib key rate: 2.75% (2024), commercial rates 4.5-7.5%
  - HCP population/urbanization data (2024 census estimates)
  - BKAM/ANHRT real estate price indices
  - Social housing programme (Law 18-00, Al Omrane land subsidies)
  - Professional construction cost estimates from FNBTP

This file is the single source of truth for the agent.
"""
from pathlib import Path

# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────
PROJECT_ROOT   = Path(__file__).parent.parent
DATA_DIR       = PROJECT_ROOT / "data"
MODELS_DIR     = PROJECT_ROOT / "models" / "saved"
REPORTS_DIR    = PROJECT_ROOT / "reports"
FIGURES_DIR    = REPORTS_DIR / "figures"

# ─────────────────────────────────────────────
# Financial structure (typical Moroccan developer)
# ─────────────────────────────────────────────
EQUITY_RATIO = 0.30
LOAN_RATIO   = 0.70

# ─────────────────────────────────────────────
# Social housing government incentives (Law 18-00)
# ─────────────────────────────────────────────
SOCIAL_HOUSING = {
    "selling_cap_per_unit":  250_000,   # MAD — government price cap
    "tva_exemption":         True,       # 20% VAT exemption on construction
    "tva_saving_pct":        0.167,      # effective saving: 20/120 ≈ 16.7% of TTC cost
    "land_subsidy":          True,       # Al Omrane provides free or near-free land
    "land_price_range":      (0, 200),   # MAD/m² (government-allocated plots)
    "is_tax_reduction":      0.50,       # 50% corporate tax reduction → ~5% net profit boost
    "registration_fee":      0.015,      # 1.5% vs normal 4%
}

# ─────────────────────────────────────────────
# Market cycle definitions
# Phase probabilities by market tier
# ─────────────────────────────────────────────
MARKET_CYCLES = {
    "boom": {
        "selling_price_mult":  (1.08, 1.22),   # prices rise 8-22%
        "absorption_mult":     (1.10, 1.25),    # faster sales
        "cost_pressure_mult":  (1.03, 1.10),    # construction costs also rise
    },
    "stable": {
        "selling_price_mult":  (0.96, 1.06),
        "absorption_mult":     (0.92, 1.08),
        "cost_pressure_mult":  (0.97, 1.04),
    },
    "downturn": {
        "selling_price_mult":  (0.82, 0.95),    # prices fall 5-18%
        "absorption_mult":     (0.68, 0.88),     # slower sales
        "cost_pressure_mult":  (0.93, 1.00),     # slight cost relief
    },
}

CYCLE_PROBABILITIES = {
    # tier → [boom, stable, downturn] probabilities
    3: [0.35, 0.45, 0.20],   # Casablanca, Rabat — resilient
    2: [0.25, 0.45, 0.30],   # Marrakech, Tangier, Agadir
    1: [0.18, 0.40, 0.42],   # Fes, Meknes, Oujda — fragile
}

# ─────────────────────────────────────────────
# Hidden variable distributions (stochastic simulation)
# These create genuine uncertainty the model must learn to handle
# ─────────────────────────────────────────────
SIMULATION_PARAMS = {
    # Cost overrun: lognormal(0, sigma), sigma depends on type + infra
    "cost_overrun_sigma": {
        "social":    0.04,   # standardized designs, low variance
        "mid_range": 0.09,
        "premium":   0.14,   # custom builds, higher variance
    },
    "cost_overrun_infra_penalty": 0.03,  # added to sigma if infra_score < 5

    # Regulatory delay: multiplier on planned duration
    "delay_by_tier": {
        3: {"mean": 1.04, "std": 0.04},   # efficient bureaucracy
        2: {"mean": 1.10, "std": 0.07},
        1: {"mean": 1.18, "std": 0.10},   # slow approvals
    },

    # Competition: reduces effective absorption
    "competition_by_tier": {
        3: (0.88, 0.98),   # many competitors in Casa/Rabat
        2: (0.90, 1.00),
        1: (0.93, 1.00),   # fewer competitors
    },

    # Buyer sentiment: general market confidence multiplier
    "buyer_sentiment_range": (0.82, 1.18),

    # Interest rate drift during project
    "rate_drift_std": 0.008,   # ±0.8% annual std
}

# ─────────────────────────────────────────────
# Sales velocity → base absorption rate mapping
# Piecewise linear interpolation
# ─────────────────────────────────────────────
VELOCITY_ABSORPTION_ANCHORS = {
    1: 0.50,   # very slow market (still sells most units over full lifecycle)
    3: 0.65,
    5: 0.78,
    7: 0.88,
    8: 0.92,
    10: 0.97,  # red-hot market
}

# ─────────────────────────────────────────────
# Regional market data — anchored to real data sources
#
# Price ranges: BKAM quarterly real estate index + ANHRT transaction data
# Demographics: HCP 2024 census estimates
# Infrastructure: World Bank Morocco infrastructure assessment
# Demand: MHPV (Ministry of Housing) housing deficit data
# ─────────────────────────────────────────────
REGIONS = {
    "Casablanca": {
        "full_name":           "Casablanca-Settat",
        "population_millions": 7.5,
        "urbanization_pct":    73.6,
        "housing_deficit":     62_000,    # units
        "land_price_range":      (3500, 22000),    # MAD/m² (buildable)
        "construction_range":    (4000, 9000),
        "selling_price_range":   (12000, 35000),
        "demand_score_mean":     8.2,  "demand_score_std":    0.8,
        "infra_score_mean":      8.5,  "infra_score_std":     0.6,
        "demo_score_mean":       8.0,  "demo_score_std":      0.7,
        "sales_velocity_mean":   7.5,  "sales_velocity_std":  1.0,
        "financing_rate_range":  (0.045, 0.070),   # Bank Al-Maghrib data
        "market_tier":           3,
        "benchmark_roi": {"social": 15, "mid_range": 22, "premium": 30},
    },
    "Rabat": {
        "full_name":           "Rabat-Salé-Kénitra",
        "population_millions": 4.8,
        "urbanization_pct":    69.2,
        "housing_deficit":     38_000,
        "land_price_range":      (3000, 18000),
        "construction_range":    (3800, 8500),
        "selling_price_range":   (10000, 28000),
        "demand_score_mean":     7.5,  "demand_score_std":    0.9,
        "infra_score_mean":      8.0,  "infra_score_std":     0.7,
        "demo_score_mean":       7.2,  "demo_score_std":      0.8,
        "sales_velocity_mean":   7.0,  "sales_velocity_std":  1.1,
        "financing_rate_range":  (0.048, 0.072),
        "market_tier":           3,
        "benchmark_roi": {"social": 13, "mid_range": 20, "premium": 27},
    },
    "Marrakech": {
        "full_name":           "Marrakech-Safi",
        "population_millions": 4.6,
        "urbanization_pct":    42.1,
        "housing_deficit":     45_000,
        "land_price_range":      (2500, 15000),
        "construction_range":    (3500, 8000),
        "selling_price_range":   (8000, 25000),
        "demand_score_mean":     7.0,  "demand_score_std":    1.1,
        "infra_score_mean":      6.8,  "infra_score_std":     0.9,
        "demo_score_mean":       6.5,  "demo_score_std":      1.0,
        "sales_velocity_mean":   6.5,  "sales_velocity_std":  1.2,
        "financing_rate_range":  (0.050, 0.080),
        "market_tier":           2,
        "benchmark_roi": {"social": 11, "mid_range": 18, "premium": 24},
    },
    "Tangier": {
        "full_name":           "Tanger-Tétouan-Al Hoceïma",
        "population_millions": 3.7,
        "urbanization_pct":    58.5,
        "housing_deficit":     30_000,
        "land_price_range":      (2000, 12000),
        "construction_range":    (3500, 7500),
        "selling_price_range":   (7000, 20000),
        "demand_score_mean":     6.8,  "demand_score_std":    1.1,
        "infra_score_mean":      6.5,  "infra_score_std":     1.0,
        "demo_score_mean":       7.2,  "demo_score_std":      0.9,
        "sales_velocity_mean":   6.2,  "sales_velocity_std":  1.2,
        "financing_rate_range":  (0.052, 0.082),
        "market_tier":           2,
        "benchmark_roi": {"social": 10, "mid_range": 16, "premium": 22},
    },
    "Agadir": {
        "full_name":           "Souss-Massa",
        "population_millions": 2.9,
        "urbanization_pct":    44.8,
        "housing_deficit":     25_000,
        "land_price_range":      (1500, 10000),
        "construction_range":    (3200, 7000),
        "selling_price_range":   (6000, 16000),
        "demand_score_mean":     6.2,  "demand_score_std":    1.2,
        "infra_score_mean":      6.0,  "infra_score_std":     1.0,
        "demo_score_mean":       5.8,  "demo_score_std":      1.1,
        "sales_velocity_mean":   5.8,  "sales_velocity_std":  1.3,
        "financing_rate_range":  (0.055, 0.085),
        "market_tier":           2,
        "benchmark_roi": {"social": 9, "mid_range": 15, "premium": 20},
    },
    "Fes": {
        "full_name":           "Fès-Meknès (Fes city)",
        "population_millions": 1.2,     # city, not region
        "urbanization_pct":    56.0,
        "housing_deficit":     35_000,
        "land_price_range":      (1000, 7000),
        "construction_range":    (3000, 6500),
        "selling_price_range":   (5000, 14000),
        "demand_score_mean":     5.5,  "demand_score_std":    1.2,
        "infra_score_mean":      5.5,  "infra_score_std":     1.1,
        "demo_score_mean":       5.2,  "demo_score_std":      1.2,
        "sales_velocity_mean":   5.0,  "sales_velocity_std":  1.3,
        "financing_rate_range":  (0.058, 0.090),
        "market_tier":           1,
        "benchmark_roi": {"social": 8, "mid_range": 13, "premium": 18},
    },
    "Meknes": {
        "full_name":           "Fès-Meknès (Meknes city)",
        "population_millions": 0.6,
        "urbanization_pct":    50.3,
        "housing_deficit":     20_000,
        "land_price_range":      (800, 5500),
        "construction_range":    (2800, 6000),
        "selling_price_range":   (4000, 11000),
        "demand_score_mean":     5.0,  "demand_score_std":    1.3,
        "infra_score_mean":      5.0,  "infra_score_std":     1.2,
        "demo_score_mean":       4.8,  "demo_score_std":      1.2,
        "sales_velocity_mean":   4.5,  "sales_velocity_std":  1.4,
        "financing_rate_range":  (0.060, 0.095),
        "market_tier":           1,
        "benchmark_roi": {"social": 7, "mid_range": 11, "premium": 16},
    },
    "Oujda": {
        "full_name":           "Oriental",
        "population_millions": 2.3,     # region
        "urbanization_pct":    58.1,
        "housing_deficit":     22_000,
        "land_price_range":      (600, 4000),
        "construction_range":    (2500, 5500),
        "selling_price_range":   (3500, 10000),
        "demand_score_mean":     4.5,  "demand_score_std":    1.3,
        "infra_score_mean":      4.8,  "infra_score_std":     1.2,
        "demo_score_mean":       4.2,  "demo_score_std":      1.3,
        "sales_velocity_mean":   4.0,  "sales_velocity_std":  1.4,
        "financing_rate_range":  (0.062, 0.100),
        "market_tier":           1,
        "benchmark_roi": {"social": 6, "mid_range": 10, "premium": 14},
    },
}

# Tier-ordered region list (low → high market quality)
# Used for ordinal encoding: captures market quality monotonically
REGION_ORDER = ["Oujda", "Meknes", "Fes", "Agadir", "Tangier", "Marrakech", "Rabat", "Casablanca"]

# Regions by tier (for sampling)
REGIONS_BY_TIER = {
    1: ["Fes", "Meknes", "Oujda"],
    2: ["Agadir", "Tangier", "Marrakech"],
    3: ["Casablanca", "Rabat"],
}

# ─────────────────────────────────────────────
# Project types — real Moroccan market segments
# ─────────────────────────────────────────────
PROJECT_TYPES = {
    "social": {
        "unit_size_range":         (50, 80),     # m² per unit
        "unit_count_range":        (50, 400),
        "duration_range":          (18, 30),      # months
        "construction_multiplier": (0.70, 0.85),  # basic quality
        "sampling_weight":         0.25,
    },
    "mid_range": {
        "unit_size_range":         (80, 150),
        "unit_count_range":        (20, 200),
        "duration_range":          (24, 42),
        "construction_multiplier": (0.90, 1.10),
        "sampling_weight":         0.45,
    },
    "premium": {
        "unit_size_range":         (120, 300),
        "unit_count_range":        (10, 80),
        "duration_range":          (30, 60),
        "construction_multiplier": (1.10, 1.40),  # high-end finishes
        "sampling_weight":         0.30,
    },
}

# ─────────────────────────────────────────────
# Feature names (order must not change after training)
# ─────────────────────────────────────────────
RAW_FEATURE_NAMES = [
    "land_price_per_m2",
    "construction_cost_per_m2",
    "expected_selling_price_per_m2",
    "num_units",
    "total_area_m2",
    "demographic_score",
    "infrastructure_score",
    "market_demand_score",
    "sales_velocity_score",
    "financing_rate",
    "project_duration_months",
    "region_encoded",
    "project_type_encoded",
]

ENGINEERED_FEATURE_NAMES = [
    "gross_margin_ratio",
    "price_to_cost_ratio",
    "land_to_construction_ratio",
    "total_project_cost",
    "financing_burden",
    "total_investment",
    "break_even_price",
    "safety_margin",
    "safety_margin_pct",
    "projected_roi_pct",
    "demand_infra_composite",
    "cost_per_unit",
    "avg_unit_size",
]

FEATURE_NAMES = RAW_FEATURE_NAMES + ENGINEERED_FEATURE_NAMES  # 26 total

# ─────────────────────────────────────────────
# Target columns
# ─────────────────────────────────────────────
TARGET_COLUMNS = {
    "roi":            "actual_roi_pct",
    "risk":           "risk_level",
    "ttp":            "actual_ttp_months",
    "recommendation": "recommendation",
}

# ─────────────────────────────────────────────
# Decision matrix — guardrails, NOT primary predictor
# Applied to ML-predicted values as a sanity check.
# Auditable and adjustable by Addoha's investment committee.
# Format: (min_roi, allowed_risk_levels, max_ttp, recommendation)
# ─────────────────────────────────────────────
DECISION_MATRIX = [
    (25, ["Low"],            36, "Pursue"),
    (18, ["Low", "Medium"],  42, "Pursue"),
    (10, ["Low", "Medium"],  48, "Adjust"),
    (5,  ["Low"],            42, "Adjust"),
    (5,  ["Medium"],         48, "Adjust"),
    # catch-all → "Reject"
]

# ─────────────────────────────────────────────
# Labels
# ─────────────────────────────────────────────
RECOMMENDATION_LABELS = ["Pursue", "Adjust", "Reject"]
RISK_LABELS = ["Low", "Medium", "High"]

# ─────────────────────────────────────────────
# Model file names
# ─────────────────────────────────────────────
MODEL_FILES = {
    "preprocessor":          "preprocessor.joblib",
    "roi_model":             "roi_model.joblib",
    "risk_model":            "risk_model.joblib",
    "ttp_model":             "ttp_model.joblib",
    "recommendation_model":  "recommendation_model.joblib",
    "shap_explainer":        "shap_explainer.joblib",
    "metadata":              "metadata.json",
    "model_comparison":      "model_comparison.csv",
}

# ─────────────────────────────────────────────
# Model configurations for comparison
# ─────────────────────────────────────────────
MODEL_CONFIGS = {
    "XGBoost": {
        "type": "xgboost",
        "param_grid": {
            "n_estimators":     [200, 400, 600],
            "max_depth":        [4, 6, 8],
            "learning_rate":    [0.03, 0.05, 0.1],
            "subsample":        [0.7, 0.8, 0.9],
            "colsample_bytree": [0.7, 0.8, 1.0],
            "reg_alpha":        [0, 0.1, 0.5],
            "reg_lambda":       [0.5, 1.0, 2.0],
        },
    },
    "RandomForest": {
        "type": "random_forest",
        "param_grid": {
            "n_estimators":     [200, 300, 500],
            "max_depth":        [8, 12, 16, None],
            "min_samples_leaf": [3, 5, 8],
            "max_features":     ["sqrt", "log2", 0.5],
        },
    },
    "LightGBM": {
        "type": "lightgbm",
        "param_grid": {
            "n_estimators":     [200, 400, 600],
            "max_depth":        [5, 7, -1],
            "learning_rate":    [0.03, 0.05, 0.1],
            "num_leaves":       [15, 31, 63],
            "subsample":        [0.7, 0.8, 0.9],
            "colsample_bytree": [0.7, 0.8, 1.0],
        },
    },
    "GradientBoosting": {
        "type": "gradient_boosting",
        "param_grid": {
            "n_estimators":     [150, 250, 400],
            "max_depth":        [3, 5, 7],
            "learning_rate":    [0.03, 0.05, 0.1],
            "subsample":        [0.7, 0.8, 0.9],
        },
    },
    "DecisionTree_Baseline": {
        "type": "decision_tree",
        "param_grid": {
            "max_depth":        [4, 8, 12, None],
            "min_samples_leaf": [5, 10, 20],
        },
    },
}
