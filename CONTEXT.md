# Project Context: Addoha AI Investment Decision Agent

## Background

Addoha Group is one of Morocco's largest real estate developers, operating across 8 major regions with projects spanning social housing, mid-range residential, and premium developments. Investment decisions in Moroccan real estate are complex, involving regional market dynamics, government subsidies, financing structures, and hidden risk factors that are difficult to quantify using traditional financial analysis alone.

This project was developed as a capstone for Addoha to address the challenge of **data-driven investment decision-making** in the Moroccan real estate market.

## Problem Statement

Traditional real estate investment analysis relies on deterministic financial formulas (projected ROI = revenue - cost / cost). These projections can overestimate or underestimate returns because they do not account for hidden variables that affect actual project outcomes:

- **Market cycles** (boom/stable/downturn) shift selling prices and absorption rates
- **Construction cost overruns** are common, especially for premium and infrastructure-poor projects
- **Regulatory delays** vary significantly by region (Casablanca processes permits faster than Oujda)
- **Competition** from other developers reduces effective absorption rates
- **Buyer sentiment** fluctuates with economic conditions
- **Interest rate drift** changes financing costs during multi-year projects

The gap between projected and actual ROI is the genuine uncertainty that this system learns to predict.

## Solution Architecture

The Addoha AI Investment Agent uses an **ML-first architecture**:

1. **Stochastic Lifecycle Simulation** generates 8,000 realistic training samples where targets reflect hidden shocks, not just deterministic formulas
2. **Four specialised ML models** predict actual ROI, risk level, time-to-profitability, and recommendation
3. **Projected ROI** is computed separately as a deterministic baseline (accounting formula)
4. **ROI Gap** (predicted - projected) quantifies how much reality is expected to deviate from naive projections
5. **SHAP explainability** provides per-prediction feature attributions
6. **Decision matrix guardrails** override ML only on extreme inconsistency (e.g., ROI < -10% but model says "Pursue")

## Data Anchoring

All parameters are anchored to real Moroccan economic data:

| Source | Data Used |
|--------|-----------|
| **Bank Al-Maghrib** | Key interest rate (2.75%), commercial loan rates (4.5-7.5%) |
| **HCP (Census 2024)** | Population, urbanization rates, housing deficit per region |
| **BKAM/ANHRT** | Real estate price indices by region |
| **FNBTP** | Professional construction cost benchmarks |
| **Law 18-00** | Social housing incentives (TVA exemption, Al Omrane land subsidies, IS tax reduction) |
| **MHPV** | Housing demand scores by region |

## Moroccan Market Context

### Regional Tiers

| Tier | Regions | Characteristics |
|------|---------|-----------------|
| **Tier 1** (Prime) | Casablanca, Rabat, Marrakech | Strong demand, high prices, efficient bureaucracy, competitive market |
| **Tier 2** (Secondary) | Tangier, Agadir, Fes | Growing markets, moderate competition, solid infrastructure |
| **Tier 3** (Emerging) | Meknes, Oujda | Lower demand, cheaper land, slower approvals, higher cycle risk |

### Social Housing Programme

Morocco's social housing programme (Law 18-00) provides significant incentives:
- **TVA exemption**: 16.7% effective saving on construction costs
- **Al Omrane land**: Free or near-free government-allocated plots (0-200 MAD/m²)
- **IS tax reduction**: 50% corporate tax break
- **Price cap**: 250,000 MAD per unit maximum selling price
- **Registration fee**: 1.5% (vs normal 4%)

These incentives make social housing viable despite thin per-unit margins, but only when properly modelled.

### Market Cycle Dynamics

The simulation models three market phases with region-tier-dependent probabilities:
- **Boom** (prices +8-22%, absorption +10-25%): More likely in Tier 1 (35%) than Tier 3 (18%)
- **Stable** (prices +/-5%, absorption +/-8%): Base case across all tiers
- **Downturn** (prices -5-18%, absorption -12-32%): More likely in Tier 3 (42%) than Tier 1 (20%)

## Hidden Variables (Stochastic Simulation)

These 6 variables are simulated but NOT given to the model as features. They represent the genuine uncertainty the model must learn to approximate from observable features:

| Hidden Variable | Distribution | What It Captures |
|----------------|-------------|------------------|
| **Market Cycle** | Categorical (boom/stable/downturn) | Macroeconomic phase during project |
| **Cost Overrun** | Lognormal (sigma by project type) | Construction cost surprises |
| **Regulatory Delay** | Normal (mean/std by tier) | Permit and approval delays |
| **Competition** | Uniform (range by tier) | Other developers reducing absorption |
| **Buyer Sentiment** | Uniform (0.82-1.18) | General market confidence |
| **Interest Rate Drift** | Normal (std=0.008) | Rate changes during project |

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

All models were compared against Random Forest, Gradient Boosting, and Decision Tree baselines. XGBoost and LightGBM consistently outperformed and were selected as the final models, tuned via RandomizedSearchCV.

## 3-Year Roadmap (2026 – 2028)

The AI agent is being delivered in 2026. The following roadmap outlines the planned rollout and projected business impact for Addoha Group:

| | 2026 (Now) | 2027 | 2028 |
|---|---|---|---|
| **AI Phase** | Model ready — dashboard prototype delivered | Pilot across all 8 regions, retraining on real outcomes | Full ERP integration, automated pre-screening |
| **Planned Capex** | 2.1 B MAD | 2.3 B MAD | 2.5 B MAD |
| **Target Revenue** | 3.4 B MAD | 3.7 B MAD | 4.1 B MAD |
| **Target Units** | 6,200 | 6,800 | 7,500 |
| **Expected Net Margin** | 5.4% (baseline) | 6.1% | 7.0% |
| **AI Coverage** | Model delivered (validation phase) | All regional committees onboarded | Autonomous pre-screening |

The margin improvement from 5.4% to 7.0% (+1.6pp) is expected through AI-assisted capital redeployment — redirecting investment away from Reject-flagged projects toward higher-yield Pursue-rated sites.

## Key Design Decisions

1. **Why synthetic data?** No public dataset exists for Moroccan real estate project outcomes with the required detail. The simulation is anchored to real distributions and captures domain-specific dynamics that generic datasets would miss.

2. **Why 4 separate models?** Each target (ROI, risk, TTP, recommendation) has different characteristics. ROI is continuous (best for XGBoost regression). Risk is ordinal (best for gradient boosting classification). This allows each model to be optimised independently.

3. **Why 8,000 samples?** This size provides sufficient class balance across 3 recommendation labels and 3 risk levels while keeping training fast. The stochastic generator ensures diversity through randomised hidden variables.

4. **Why guardrails?** The decision matrix provides auditability for Addoha's investment committee. It also catches edge cases where ML predictions are inconsistent with basic financial logic.

5. **Why ROI gap?** The gap between ML-predicted and formula-projected ROI is the model's unique contribution. A negative gap means "this project will likely underperform your spreadsheet projections" — actionable insight that a committee can use.

6. **Why total-investment ROI?** ROI is computed as (revenue - total_investment) / total_investment x 100, not equity-based. Equity-based ROI with 30% leverage caused wild ±300% swings that made the model unstable. Total-investment ROI is more interpretable and directly comparable across projects.
