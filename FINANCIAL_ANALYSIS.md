# Financial & Business Analysis
## Addoha AI Investment Decision Agent

**Prepared by**: Financial Analysis & Business Strategy Team
**Date**: April 2026
**Source**: Rapports Financiers Annuels 2022, 2023, 2024 (Comptes Consolidés IFRS)
**Classification**: Internal — Addoha Group Investment Committee

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Addoha Group Financial Baseline (FY 2022–2024)](#2-addoha-group-financial-baseline-fy-20222024)
3. [Project Specification](#3-project-specification)
4. [Methodology & Intuition](#4-methodology--intuition)
5. [Model Results & Validation](#5-model-results--validation)
6. [Cost of AI Development](#6-cost-of-ai-development)
7. [Profitability Analysis](#7-profitability-analysis)
8. [3-Year Financial Projections (2026–2028)](#8-3-year-financial-projections-20262028)
9. [Sensitivity Analysis on AI Investment](#9-sensitivity-analysis-on-ai-investment)
10. [Risk Assessment](#10-risk-assessment)
11. [Recommendations](#11-recommendations)
12. [Appendices](#12-appendices)

---

## 1. Executive Summary

### Context

Addoha Group is Morocco's leading real estate developer with a consolidated WIP portfolio of **15.6 B MAD** and FY 2024 revenue of **2.59 B MAD** (IFRS). The group has demonstrated a strong margin recovery — net income (Group Share) grew from 37.5 MMAD in 2022 to **274.2 MMAD in 2024**, with net margin improving from 2.7% to **10.6%**.

Despite this recovery, the investment screening process remains largely manual and deterministic: spreadsheet-based ROI projections are the primary quantitative input to the investment committee. Our simulation data shows that **projected ROI systematically overestimates actual outcomes by an average of 10.8 percentage points** — a gap driven by unmodelled market shocks including cost overruns, regulatory delays, cycle downturns, and competitive pressure.

### The AI Agent

The Addoha AI Investment Decision Agent is a machine-learning system trained on 8,000 stochastically simulated project lifecycles, anchored to real BKAM, HCP, and FNBTP data. It predicts four outputs for any proposed project in under 2 seconds:

- **Predicted ROI (%)** — expected actual return after hidden market shocks
- **Risk Level** — Low / Medium / High
- **Time to Profit** — months until break-even
- **Recommendation** — Pursue / Adjust / Reject

Every prediction includes SHAP-based feature attributions and is checked against a rule-based decision matrix.

### Key Findings

| Finding | Detail |
|---------|--------|
| **Baseline net margin** | 10.6% (FY 2024, IFRS) — strong recovery from 2.7% in 2022 |
| **Baseline net income** | 274.2 MMAD (FY 2024, Group Share) |
| **Baseline revenue** | 2,594.7 MMAD (FY 2024) |
| **WIP portfolio** | 15,576.2 MMAD — significant capital at risk requiring better screening |
| **Development cost** | 1.2 – 1.9 MMAD (one-time), 0.3 – 0.5 MMAD/year ongoing |
| **Break-even** | AI covers its 3-year cost by preventing **one** bad project per year |
| **Value-add (moderate)** | 20 – 35 MMAD/year in preserved margin through better project selection |
| **Payback period** | 2 – 5 months after deployment |
| **Non-financial value** | Consistent screening, auditability, faster evaluation, institutional knowledge |

---

## 2. Addoha Group Financial Baseline (FY 2022–2024)

> All figures in MMAD (Millions MAD). Source: Comptes Consolidés IFRS.

### 2.1 Income Statement Summary

| Line Item | FY 2022 | FY 2023 | FY 2024 | Trend |
|-----------|---------|---------|---------|-------|
| **Revenue** | 1,377.8 | 2,134.1 | 2,594.7 | ↑ +54.9% → +21.6% |
| Other Operating Income | 461.6 | 459.6 | 384.3 | ↓ |
| **Total Operating Income** | 1,839.4 | 2,593.8 | 2,979.0 | ↑ |
| Cost of Sales | (1,459.7) | (2,097.7) | (2,319.2) | ↑ |
| Personnel Costs | (155.3) | (166.9) | (162.7) | Stable |
| D&A and Provisions | 105.6 | (0.7) | 184.8 | Volatile |
| **EBIT (Recurring)** | 126.7 | 143.8 | 493.1 | ↑ +242.9% |
| **EBIT (Reported)** | 109.1 | 208.0 | 454.6 | ↑ +118.6% |
| Net Financial Result | (123.4) | 83.4 | 14.1 | Improving |
| **Profit Before Tax** | (14.3) | 291.4 | 468.7 | ↑ strong |
| Total Tax | 26.2 | (103.0) | (165.0) | ↑ tax burden |
| **Net Income (Group + Minorities)** | 11.6 | 188.4 | 303.6 | ↑ |
| Minority Interests | (25.9) | (13.6) | (29.5) | |
| **Net Income — Group Share** | **37.5** | **174.7** | **274.2** | ↑ +57.0% |
| **EBITDA (estimate)** | **177.9** | **199.1** | **551.1** | ↑ strong |

### 2.2 Balance Sheet Summary

| Line Item | FY 2022 | FY 2023 | FY 2024 |
|-----------|---------|---------|---------|
| **WIP & Inventories** | 14,337.3 | 14,997.0 | 15,576.2 |
| Trade Receivables | 2,185.5 | 1,456.8 | 1,563.9 |
| Cash & Equivalents | 214.6 | 356.6 | 205.1 |
| **Total Current Assets** | 18,913.3 | 19,024.1 | 19,588.7 |
| **Total Assets** | 20,583.0 | 20,587.5 | 20,988.1 |
| **Total Equity** | 9,643.4 | 9,905.7 | 10,201.9 |
| Total Financial Debt (Non-Current) | 3,851.8 | 3,653.6 | 3,212.5 |
| Financial Debt (Current — Banks) | 993.9 | 1,025.9 | 1,111.9 |
| **Total Financial Debt** | 4,845.7 | 4,679.5 | 4,324.4 |
| **Net Debt (reported)** | 4,600.0 | 4,300.0 | 4,100.0 |

### 2.3 Key Financial Ratios & KPIs

| KPI | FY 2022 | FY 2023 | FY 2024 | Benchmark |
|-----|---------|---------|---------|-----------|
| **Revenue Growth (YoY)** | — | +54.9% | +21.6% | Strong recovery |
| **EBIT Growth (YoY)** | — | +13.5% | +242.9% | Exceptional |
| **Net Income Growth (YoY)** | — | +365.9% | +57.0% | Strong |
| **Gross Margin** | 27.6% | 23.2% | 25.4% | Recovering |
| **EBITDA Margin** | 12.9% | 9.3% | 21.2% | Significant expansion |
| **EBIT (Operating) Margin** | 9.2% | 6.7% | 19.0% | Strong improvement |
| **Net Profit Margin (Group Share)** | 2.7% | 8.2% | 10.6% | Material recovery |
| **ROE** | 0.4% | 1.8% | 2.7% | Improving, still low |
| **ROA** | 0.1% | 0.9% | 1.4% | Improving |
| **ROCE** | 0.9% | 1.0% | 3.6% | Improving |
| **Net Debt / Equity (Gearing)** | 47.7% | 43.4% | 40.2% | Below 50% target |
| **Net Debt / EBITDA** | 25.9x | 21.6x | 7.4x | Rapid improvement |
| **Interest Coverage** | 0.5x | 0.5x | 1.9x | Rising but tight |
| **Current Ratio** | 2.9x | 2.9x | 2.7x | >1.0 — healthy |
| **DSO (Days Sales Outstanding)** | 579 days | 249 days | 220 days | Improving |
| **Capex (estimate)** | ~50 MMAD | ~55 MMAD | ~60 MMAD | Low vs. WIP scale |

### 2.4 Structural Observations

**1. WIP-heavy balance sheet**: The 15.6 B MAD WIP portfolio represents ~74% of total assets. This is the core asset at risk — every project in WIP that was poorly screened is capital already committed. The AI agent's value for **future** projects is in preventing new additions to this WIP pool that will underperform.

**2. High leverage, improving**: Net Debt/EBITDA fell from 25.9x (2022) to 7.4x (2024) — still elevated but improving rapidly as EBITDA expanded. Gearing at 40.2% is within the group's <50% target.

**3. Margin trajectory is real but fragile**: The net margin improvement from 2.7% to 10.6% over two years is significant but driven partly by operating leverage and non-recurring items. Protecting and extending this trajectory requires systematic avoidance of underperforming projects.

**4. Low capex relative to WIP**: Annual capex of ~60 MMAD is low relative to the 15.6 B MAD inventory base — this reflects the developer model where upfront land acquisition and construction costs are capitalised into WIP, not annual capex.

**5. DSO still elevated at 220 days**: Receivables collection remains slow, constraining cash generation. The AI agent cannot directly fix DSO, but better project selection (higher-demand areas, better absorption) should improve sell-through speed.

---

## 3. Project Specification

### 3.1 System Architecture

```
                    ┌──────────────────────┐
                    │   13 Observable       │
                    │   Input Features      │
                    │   (costs, scores,     │
                    │    region, type)      │
                    └──────────┬───────────┘
                               │
                    ┌──────────▼───────────┐
                    │  Feature Engineering  │
                    │  13 raw → 26 total    │
                    │  (ratios, composites, │
                    │   break-even, margin) │
                    └──────────┬───────────┘
                               │
              ┌────────────────┼────────────────┐
              │                │                │
    ┌─────────▼──────┐ ┌──────▼───────┐ ┌──────▼───────┐
    │  ROI Predictor │ │Risk Classif. │ │ TTP Predict. │
    │  (XGBoost)     │ │ (LightGBM)   │ │ (XGBoost)    │
    └─────────┬──────┘ └──────┬───────┘ └──────┬───────┘
              │                │                │
              └────────────────┼────────────────┘
                               │
                    ┌──────────▼───────────┐
                    │  Recommendation      │
                    │  Classifier          │
                    │  (LightGBM)          │
                    └──────────┬───────────┘
                               │
                    ┌──────────▼───────────┐
                    │  Decision Matrix     │
                    │  Guardrails          │
                    │  (Rule-based         │
                    │   override on        │
                    │   extreme cases)     │
                    └──────────┬───────────┘
                               │
                    ┌──────────▼───────────┐
                    │  SHAP Explainer      │
                    │  + Natural Language  │
                    │  Explanation         │
                    └──────────────────────┘
```

### 3.2 Input Features

| Feature | Range | Source |
|---------|-------|--------|
| Region | 8 Moroccan regions | Project location |
| Project type | Social / Mid-range / Premium | Project classification |
| Land price (MAD/m²) | 0 – 50,000 | Land acquisition quote |
| Construction cost (MAD/m²) | 1,500 – 15,000 | Contractor / FNBTP benchmark |
| Selling price (MAD/m²) | 1,500 – 80,000 | Market study / comparable sales |
| Number of units | 5 – 1,000 | Architectural plan |
| Total area (m²) | 500 – 500,000 | Architectural plan |
| Demographic score | 1.0 – 10.0 | HCP data / Addoha internal |
| Infrastructure score | 1.0 – 10.0 | Site assessment |
| Market demand score | 1.0 – 10.0 | MHPV data / Addoha sales team |
| Sales velocity score | 1.0 – 10.0 | Historical comparable projects |
| Financing rate (%) | 3 – 15 | Bank Al-Maghrib / loan quote |
| Duration (months) | 12 – 84 | Project plan |

Expanded to **26 features** through engineering: gross margin ratio, price-to-cost ratio, land-to-construction ratio, total project cost, financing burden, total investment, break-even price, safety margin, projected ROI, demand-infrastructure composite, cost per unit, average unit size.

### 3.3 Decision Matrix Guardrails

| Min ROI | Allowed Risk | Max TTP | Recommendation |
|---------|-------------|---------|----------------|
| 25%+ | Low | 36 mo | Pursue |
| 18%+ | Low, Medium | 42 mo | Pursue |
| 10%+ | Low, Medium | 48 mo | Adjust |
| 5%+ | Low | 42 mo | Adjust |
| 5%+ | Medium | 48 mo | Adjust |
| Below thresholds | Any | Any | Reject |

### 3.4 Delivery Components

| Component | Status | Description |
|-----------|--------|-------------|
| Trained models (4) | Delivered | Serialised XGBoost & LightGBM model files |
| Streamlit dashboard | Delivered | 7-page web interface with Addoha branding |
| CLI tool | Delivered | 7 commands (generate, train, predict, batch, evaluate, serve) |
| SHAP analysis | Delivered | Per-prediction and global feature importance |
| Evaluation artefacts | Delivered | Confusion matrices, ROC curves, scatter plots |
| Training pipeline | Delivered | Reproducible 8,000-sample generation + retraining |

---

## 4. Methodology & Intuition

### 4.1 Why Not Just Use a Spreadsheet?

Traditional project appraisal computes a single deterministic ROI:

```
Projected ROI = (Revenue - Total Investment) / Total Investment × 100
```

This assumes costs match budget, the schedule holds, selling prices are stable, all units absorb at the forecast rate, and interest rates do not drift. **None of these hold in practice.** Our simulator shows a mean gap of **-10.8 pp** between projected and actual ROI across 8,000 simulated projects — consistent with the academic literature on developer optimism bias (5–15 pp).

Given Addoha's FY 2024 net margin of 10.6%, a systematic 10.8 pp overestimation means projects expected to deliver 15% ROI may deliver 4% — or negative. That margin is thin enough that even a small number of poorly screened projects can materially erode group-level profitability.

### 4.2 Stochastic Lifecycle Simulation

The simulator introduces 6 hidden variables the model never sees as inputs:

| Hidden Variable | Distribution | Effect |
|-----------------|-------------|--------|
| **Market Cycle** | Categorical (per-tier probabilities) | Prices +8–22% (boom) to -5–18% (downturn) |
| **Cost Overrun** | Lognormal (σ: 0.04 social → 0.14 premium) | Construction cost surprises |
| **Regulatory Delay** | Normal (mean: 1.04 Tier 1 → 1.18 Tier 3) | Permit delays stretch duration and financing cost |
| **Competition** | Uniform (0.88–1.00 by tier) | Reduces effective absorption rate |
| **Buyer Sentiment** | Uniform (0.82–1.18) | General market confidence |
| **Interest Rate Drift** | Normal (std=0.008) | Rate changes during construction |

The model must learn to approximate these shocks from observable features only — which is exactly what Addoha's investment committee must do in practice.

### 4.3 Market Cycle Probabilities

Calibrated to Moroccan regional market structure:

| Region Tier | Boom | Stable | Downturn |
|------------|------|--------|----------|
| Tier 1 — Prime (Casablanca, Rabat, Marrakech) | 35% | 45% | 20% |
| Tier 2 — Secondary (Tangier, Agadir, Fes) | 25% | 45% | 30% |
| Tier 3 — Emerging (Meknes, Oujda) | 18% | 40% | 42% |

Prime markets have deeper liquidity and diversified demand — they are more resilient to downturns. Emerging markets are more cyclical and more exposed to local shocks, which is reflected in higher downturn probability.

### 4.4 Financial Formulas

**Total investment (per project):**
```
total_cost         = (land_price/m² + construction_cost/m²) × total_area
financing_cost     = total_cost × 0.70 × rate × (duration / 12)
total_investment   = total_cost + financing_cost
```

**Actual revenue (post-shocks):**
```
actual_absorption  = base_absorption × cycle_multiplier × competition × sentiment
actual_revenue     = actual_selling_price × total_area × actual_absorption
actual_roi         = (actual_revenue − actual_total_investment) / actual_total_investment × 100
```

The 70% debt / 30% equity structure is consistent with Moroccan real estate financing norms. Commercial rates in the model range from 4.5% (Casablanca) to 10.0% (Oujda), aligned with Bank Al-Maghrib published ranges.

### 4.5 Social Housing Modelling (Law 18-00)

| Incentive | Modelled Effect |
|-----------|----------------|
| TVA exemption | 16.7% construction cost saving |
| Al Omrane land | 0 – 200 MAD/m² (vs. market) |
| IS tax reduction | 50% → ~5% net profit boost modelled as revenue bonus |
| Price cap | 250,000 MAD per unit maximum |
| Registration fee | 1.5% vs. 4% standard |

---

## 5. Model Results & Validation

### 5.1 Performance Metrics

| Target | Model | Primary Metric | Score | Secondary | Score |
|--------|-------|---------------|-------|-----------|-------|
| **ROI** | XGBoost | R² | 0.998 | MAE | 1.27% |
| **Risk Level** | LightGBM | F1 (macro) | 0.957 | Accuracy | 95.5% |
| **Time to Profit** | XGBoost | R² | 0.982 | MAE | 0.6 months |
| **Recommendation** | LightGBM | F1 (macro) | 0.959 | Accuracy | 97.9% |

All models compared against Random Forest, Gradient Boosting, and Decision Tree baselines. XGBoost and LightGBM selected via RandomizedSearchCV (30 iterations, 5 architectures × 4 targets).

### 5.2 Training Data

| Statistic | Value |
|-----------|-------|
| Total samples | 8,000 |
| Training set | 6,400 (80%) |
| Test set | 1,600 (20%) |
| Features | 26 |
| Actual ROI mean | -2.6% |
| Actual ROI std | 34.3% |
| Projected ROI mean | 8.2% |
| **Average overestimation gap** | **10.8 pp** |

### 5.3 Class Distribution

| Recommendation | Count | Share |
|---------------|-------|-------|
| Reject | 4,769 | 59.6% |
| Pursue | 2,222 | 27.8% |
| Adjust | 1,009 | 12.6% |

| Risk Level | Count | Share |
|-----------|-------|-------|
| Medium | 5,187 | 64.8% |
| Low | 1,615 | 20.2% |
| High | 1,198 | 15.0% |

### 5.4 Benchmark ROIs by Region

| Region | Social | Mid-range | Premium | Tier |
|--------|--------|-----------|---------|------|
| Casablanca | 15% | 22% | 30% | 1 — Prime |
| Rabat | 13% | 20% | 27% | 1 — Prime |
| Marrakech | 11% | 18% | 24% | 1 — Prime |
| Tangier | 10% | 16% | 22% | 2 — Secondary |
| Agadir | 9% | 15% | 20% | 2 — Secondary |
| Fes | 8% | 13% | 18% | 2 — Secondary |
| Meknes | 7% | 11% | 16% | 3 — Emerging |
| Oujda | 6% | 10% | 14% | 3 — Emerging |

---

## 6. Cost of AI Development

### 6.1 Development Cost Breakdown (One-Time)

| Item | Low | High | Notes |
|------|-----|------|-------|
| Data science / ML engineering | 500,000 | 750,000 | Domain research, 8,000-sample generator, feature engineering, training, tuning, evaluation |
| Software engineering | 250,000 | 400,000 | 7-page Streamlit dashboard, CLI, Pydantic schemas, SHAP integration |
| Domain expertise / consultation | 100,000 | 200,000 | Market calibration, decision matrix, committee review |
| Infrastructure / compute | 30,000 | 50,000 | Hyperparameter search, hosting |
| Testing & validation | 80,000 | 150,000 | Unit tests, integration tests, demo scenarios |
| Documentation & training | 50,000 | 80,000 | README, CONTEXT.md, user training |
| Project management | 70,000 | 120,000 | Coordination, stakeholder management |
| Contingency (10%) | 108,000 | 175,000 | |
| **Total one-time (MAD)** | **1,188,000** | **1,925,000** | |

**Central estimate: 1.5 MMAD** for full development and delivery.

### 6.2 Annual Operating Cost

| Item | Low | High | Notes |
|------|-----|------|-------|
| Hosting & infrastructure | 40,000 | 80,000 | Model serving, storage |
| Maintenance & bug fixes | 100,000 | 180,000 | ~0.5 FTE |
| Model retraining | 60,000 | 100,000 | Quarterly, on actual project outcomes |
| Data updates | 30,000 | 50,000 | BKAM, HCP, FNBTP refresh |
| User support & training | 40,000 | 60,000 | Regional committee onboarding |
| Monitoring & reporting | 30,000 | 50,000 | Drift detection, quarterly reports |
| **Total annual (MAD)** | **300,000** | **520,000** | |

**Central estimate: 400 K MAD/year.**

### 6.3 Total Cost of Ownership (3 Years)

| Period | Low | Central | High |
|--------|-----|---------|------|
| 2026 (development + ops) | 1,488,000 | 1,900,000 | 2,445,000 |
| 2027 (ops only) | 300,000 | 400,000 | 520,000 |
| 2028 (ops only) | 300,000 | 400,000 | 520,000 |
| **3-Year Total (MAD)** | **2,088,000** | **2,700,000** | **3,485,000** |

---

## 7. Profitability Analysis

### 7.1 Addoha's WIP Portfolio — Scale of Risk

The 15,576.2 MMAD WIP portfolio represents capital already committed to projects in various stages of completion. This is the key context for the AI agent's value:

- **15.6 B MAD in WIP** — each percentage point of value erosion costs ~155 MMAD
- If even 5% of the WIP portfolio underperforms by 10+ pp ROI, that is a potential loss of **780 MMAD** in value relative to projections
- The AI agent targets **future** projects entering this pipeline, not historical WIP
- Its value is in preventing new additions to WIP that will be difficult to recover from

### 7.2 Current Baseline: Financial Trajectory (FY 2022–2024)

| Metric | FY 2022 | FY 2023 | FY 2024 |
|--------|---------|---------|---------|
| Revenue (MMAD) | 1,377.8 | 2,134.1 | 2,594.7 |
| Net Income — Group (MMAD) | 37.5 | 174.7 | 274.2 |
| Net Margin (Group) | 2.7% | 8.2% | 10.6% |
| EBITDA (MMAD) | 177.9 | 199.1 | 551.1 |
| EBITDA Margin | 12.9% | 9.3% | 21.2% |
| Net Debt (MMAD) | 4,600 | 4,300 | 4,100 |
| Gearing (Net Debt/Equity) | 47.7% | 43.4% | 40.2% |

The group has recovered strongly. The task now is to **sustain and extend** this trajectory — which requires that newly screened projects maintain or exceed the quality of the FY 2024 cohort.

### 7.3 Value of Avoiding One Bad Project

**Reference project: mid-range, Tier 2 region (typical Addoha scale)**

| Parameter | Value |
|-----------|-------|
| Total WIP value (project) | 80 – 120 MMAD |
| Projected ROI at entry | 16% |
| Actual ROI after shocks (downside) | -3% to +4% |
| Direct loss on -3% outcome | 2.4 – 3.6 MMAD |
| Capital tied up during 30–42 months | 80 – 120 MMAD |

**Opportunity cost**: Capital locked in an underperforming project for 30 months foregoes a Pursue-rated project at 15–22% ROI.

| Metric | Conservative | Moderate | Optimistic |
|--------|-------------|----------|------------|
| Capital locked in bad project (MMAD) | 80 | 100 | 120 |
| Direct loss (negative ROI, MMAD) | 2.4 | 3.0 | 3.6 |
| Foregone ROI on redeployed capital (MMAD) | 8.0 (10% × 1 yr) | 15.0 (15% × 1 yr) | 24.0 (20% × 1 yr) |
| **Total cost of one bad decision (MMAD)** | **10.4** | **18.0** | **27.6** |

**At 1.5 MMAD to build and 0.4 MMAD/year to run, avoiding a single bad project covers the entire 3-year cost of ownership.**

### 7.4 Expected Bad Projects Prevented Per Year

| Assumption | Conservative | Moderate | Optimistic |
|-----------|-------------|----------|------------|
| New projects evaluated per year | 30 | 40 | 50 |
| Projects approved (current process) | 12 | 16 | 20 |
| Projects that underperform by >10 pp | 3 (25%) | 4 (25%) | 6 (30%) |
| AI flags as Reject/Adjust | 3 | 4 | 5 |
| Committee follows AI recommendation | 2 | 3 | 4 |
| **Bad projects prevented per year** | **2** | **3** | **4** |

These estimates are conservative — Addoha's screening volume may be higher, and AI adoption will increase committee confidence over time.

### 7.5 Annual Value-Add

| Scenario | Projects prevented | Avg. cost avoided | Annual value |
|----------|-------------------|------------------|-------------|
| Conservative | 2 | 10 MMAD | **20 MMAD** |
| Moderate | 3 | 12 MMAD | **36 MMAD** |
| Optimistic | 4 | 15 MMAD | **60 MMAD** |

### 7.6 ROI on AI Investment (3 Years)

| | Conservative | Moderate | Optimistic |
|---|---|---|---|
| 3-year value-add (MMAD) | 60 | 108 | 180 |
| 3-year TCO (MMAD) | 2.7 | 2.7 | 2.7 |
| **Net benefit (MMAD)** | **57.3** | **105.3** | **177.3** |
| **ROI on AI investment** | **2,122%** | **3,900%** | **6,567%** |
| **Payback period** | ~5 months | ~3 months | ~2 months |

### 7.7 Impact on Group Net Margin

Using FY 2024 as the baseline (revenue: 2,594.7 MMAD, net income: 274.2 MMAD, margin: 10.6%):

| | Conservative | Moderate | Optimistic |
|---|---|---|---|
| Baseline net income (MMAD) | 274.2 | 274.2 | 274.2 |
| AI value-add — annual (MMAD) | 20 | 36 | 60 |
| AI operating cost (MMAD) | (0.4) | (0.4) | (0.4) |
| **Adjusted net income (MMAD)** | **293.8** | **309.8** | **333.8** |
| **Baseline net margin** | 10.6% | 10.6% | 10.6% |
| **AI margin uplift (pp)** | +0.77 pp | +1.39 pp | +2.31 pp |
| **New net margin** | 11.3% | 12.0% | 12.9% |

---

## 8. 3-Year Financial Projections (2026–2028)

### 8.1 Base Case

Projections assume ~10% organic revenue growth consistent with Addoha's delivery pipeline and Moroccan housing demand dynamics. FY 2024 IFRS figures are the anchor.

| Metric | FY 2024 (Actual) | 2026 (Now) | 2027 | 2028 |
|--------|-----------------|-----------|------|------|
| **AI Phase** | — | Model delivered | Pilot all 8 regions | Full integration |
| **AI Coverage** | — | Validation begins | 100% of new projects | Autonomous |
| | | | | |
| **Revenue (MMAD)** | 2,594.7 | ~2,850 | ~3,135 | ~3,450 |
| **Capex estimate (MMAD)** | ~60 | ~65 | ~70 | ~80 |
| **WIP Portfolio (MMAD)** | 15,576 | ~15,800 | ~16,200 | ~16,600 |
| | | | | |
| **Baseline Net Margin** | 10.6% | 10.6% | 10.6% | 10.6% |
| **AI Margin Uplift** | — | 0 pp (validation) | +0.7 pp | +1.2 pp |
| **Expected Net Margin** | 10.6% | 10.6% | 11.3% | 11.8% |
| | | | | |
| **Baseline Net Income (MMAD)** | 274.2 | ~302 | ~332 | ~366 |
| **AI-Adjusted Net Income (MMAD)** | 274.2 | ~302 | ~354 | ~407 |
| **Incremental Income from AI (MMAD)** | — | 0 | +22 | +41 |
| | | | | |
| **AI Cost (MMAD)** | — | 1.9 (dev+ops) | 0.4 | 0.4 |
| **Net AI Contribution (MMAD)** | — | (1.9) | +21.6 | +40.6 |
| **Cumulative AI Net Value (MMAD)** | — | (1.9) | +19.7 | +60.3 |
| | | | | |
| **Net Debt (MMAD)** | 4,100 | ~3,900 | ~3,600 | ~3,300 |
| **Gearing (est.)** | 40.2% | ~38% | ~35% | ~32% |

### 8.2 Key Assumptions

| Assumption | Value | Basis |
|-----------|-------|-------|
| Revenue growth (organic) | ~10%/year | FY2023–2024 trend of +21.6%; normalising to sustainable rate |
| Baseline net margin | 10.6% | FY 2024 IFRS (Group Share) |
| Baseline net income | 274.2 MMAD | FY 2024 IFRS (Group Share) |
| AI margin uplift (2027) | +0.7 pp | ~3 bad projects avoided × 8 MMAD avg. net impact |
| AI margin uplift (2028) | +1.2 pp | Full pipeline coverage + redeployment gains |
| Committee compliance | 70% | Conservative — not all Reject flags will be followed |
| Debt repayment | ~200 MMAD/yr | Consistent with 2022–2024 trend (4,600 → 4,100) |

### 8.3 Waterfall: Margin Improvement Sources

The +1.2 pp margin improvement by 2028 breaks down as:

| Source | Contribution | Mechanism |
|--------|-------------|-----------|
| **Avoided direct losses** | +0.5 pp | Projects flagged Reject avoided, preventing negative ROI outcomes |
| **Capital redeployment** | +0.45 pp | Freed capital redirected to Pursue-rated projects with 15–25% ROI |
| **Screening efficiency** | +0.15 pp | Initial AI screen takes <2 seconds vs. 2–4 weeks human process; more projects evaluated per analyst |
| **DSO improvement** | +0.1 pp | AI selects projects in higher-demand areas with faster absorption, improving receivables collection |
| **Total** | **+1.2 pp** | |

---

## 9. Sensitivity Analysis on AI Investment

### 9.1 Break-Even Analysis

| AI annual operating cost | 400,000 MAD |
|--------------------------|------------|
| Average net impact of one bad project avoided (conservative) | 10,000,000 MAD |
| **Break-even: projects avoided per year** | **0.04** |

The AI breaks even by preventing **one bad project every 25 years** in the most conservative possible estimate. The economics are heavily asymmetric in favour of deployment.

### 9.2 Parameter Sensitivity

| Parameter | Base | −50% | +50% | Sensitivity |
|-----------|------|------|------|-------------|
| Bad projects avoided/yr | 3 | 1.5 | 4.5 | **High** |
| Avg. net impact per project (MMAD) | 12 | 6 | 18 | **High** |
| AI operating cost (MMAD/yr) | 0.4 | 0.2 | 0.6 | Negligible |
| Committee compliance rate | 70% | 35% | 100% | Moderate |
| Revenue growth assumption | 10% | 5% | 15% | Low (AI value independent) |

The AI's value is dominated by project quality, not by revenue growth assumptions. Even in a low-growth environment, the margin protection value holds.

### 9.3 Scenario Matrix: 3-Year Net Value (MMAD)

| | Avg impact = 6 MMAD | Avg impact = 10 MMAD | Avg impact = 15 MMAD |
|---|---|---|---|
| **1 project/yr** | 15.3 | 27.3 | 42.3 |
| **2 projects/yr** | 33.3 | 57.3 | 87.3 |
| **3 projects/yr** | 51.3 | 87.3 | 132.3 |
| **4 projects/yr** | 69.3 | 117.3 | 177.3 |

All 12 scenarios deliver positive net value. The worst case (1 project/yr × 6 MMAD impact) still returns **567%** on the 2.7 MMAD investment.

---

## 10. Risk Assessment

### 10.1 Technical Risks

| Risk | Probability | Impact | Mitigation |
|------|------------|--------|------------|
| **Model drift** | Medium | Medium | Quarterly retraining; monitor prediction distribution vs. actuals |
| **Data quality** | Medium | Low | Pydantic validation with strict ranges; form defaults from regional averages |
| **Synthetic data bias** | Medium | Medium | All distributions anchored to BKAM, HCP, FNBTP; validate against historical outcomes |
| **Over-reliance** | Low | High | AI positioned as decision-support; SHAP explanations require interpretation; committee retains authority |

### 10.2 Business Risks

| Risk | Probability | Impact | Mitigation |
|------|------------|--------|------------|
| **Low adoption** | Medium | High | Pilot in Casablanca/Rabat first; demonstrate value with tracked accuracy |
| **False Pursue** | Low | Medium | Confidence score flags uncertainty; SHAP shows borderline factors |
| **False Reject** | Low | Low | Opportunity cost < loss from false Pursue; committee can override with justification |
| **Regulatory change** | Medium | Medium | Social housing parameters configurable in `config.py`; retraining takes <1 hour |
| **Margin compression** | Low | Medium | If market-wide margins compress, AI value increases (more critical to avoid bad projects) |

### 10.3 Risk-Adjusted Value

Applying a 25% discount for all risks combined:

| | Conservative | Moderate | Optimistic |
|---|---|---|---|
| Gross 3-year value (MMAD) | 60 | 108 | 180 |
| Risk discount 25% | (15) | (27) | (45) |
| TCO | (2.7) | (2.7) | (2.7) |
| **Risk-adjusted net value (MMAD)** | **42.3** | **78.3** | **132.3** |
| **Risk-adjusted ROI** | **1,567%** | **2,900%** | **4,900%** |

---

## 11. Recommendations

### 11.1 Immediate (Q2–Q3 2026)

1. **Deploy to Casablanca and Rabat committees** as a parallel evaluation pilot — run AI alongside the existing process for 10 projects without letting the AI influence decisions
2. **Establish a prediction tracking log**: record AI recommendation, confidence, and SHAP top factors for each evaluated project. This creates the validation dataset for real-world accuracy measurement
3. **Brief investment committee** on SHAP interpretation — a Reject recommendation with a SHAP chart showing "low demand score drives -8 pp ROI reduction" is more persuasive than a black-box score

### 11.2 Short-Term (Q4 2026)

4. **Extend to all 8 regional committees** based on pilot feedback
5. **Integrate batch analysis** into the quarterly pipeline review — upload the full project shortlist as a CSV and review the distribution of recommendations before individual deep-dives
6. **Establish a formal override log**: every committee decision that contradicts the AI recommendation should be documented — this creates accountability and training data

### 11.3 Medium-Term (2027)

7. **Retrain on real outcomes**: as 2024–2025 approved projects approach completion, feed actual ROI, risk, and TTP data back into the training set alongside synthetic data
8. **Mandate sensitivity sweep for large projects**: require a land price / selling price / rate sweep for any project with total investment >100 MMAD
9. **Connect to ERP**: link the prediction endpoint to Addoha's project management system for automated pre-scoring of new land acquisitions

### 11.4 Long-Term (2028)

10. **Autonomous pre-screening**: every new land file is automatically scored before reaching a human reviewer — committee time focused on Adjust cases only
11. **Portfolio-level optimisation**: extend the model to recommend capital allocation across the full portfolio (regional mix, type mix) given a total capex budget
12. **Real-time data feeds**: connect to BKAM price indices and Bank Al-Maghrib rate announcements for continuous parameter updates

### 11.5 What Not to Do

- **Do not use the AI as the sole decision-maker.** Site-specific knowledge, political context, and relationship intelligence remain essential.
- **Do not judge the AI on individual predictions.** Evaluate on portfolio-level outcomes over 12+ months.
- **Do not delay deployment waiting for perfect data.** The synthetic data is carefully calibrated; real-world retraining will improve accuracy progressively.
- **Do not ignore the DSO problem.** The AI can help select higher-demand sites but cannot fix collection processes. The 220-day DSO requires parallel operational attention.

---

## 12. Appendices

### Appendix A: Addoha Group — Full KPI Table (FY 2022–2024, IFRS)

| KPI | FY 2022 | FY 2023 | FY 2024 |
|-----|---------|---------|---------|
| Revenue (MMAD) | 1,377.8 | 2,134.1 | 2,594.7 |
| Revenue Growth | — | +54.9% | +21.6% |
| Gross Margin | 27.6% | 23.2% | 25.4% |
| EBITDA (MMAD) | 177.9 | 199.1 | 551.1 |
| EBITDA Margin | 12.9% | 9.3% | 21.2% |
| EBIT Recurring (MMAD) | 126.7 | 143.8 | 493.1 |
| EBIT Growth | — | +13.5% | +242.9% |
| Net Income Group (MMAD) | 37.5 | 174.7 | 274.2 |
| Net Margin (Group) | 2.7% | 8.2% | 10.6% |
| Net Income Growth | — | +365.9% | +57.0% |
| ROE | 0.4% | 1.8% | 2.7% |
| ROA | 0.1% | 0.9% | 1.4% |
| ROCE | 0.9% | 1.0% | 3.6% |
| Total Assets (MMAD) | 20,583.0 | 20,587.5 | 20,988.1 |
| WIP & Inventories (MMAD) | 14,337.3 | 14,997.0 | 15,576.2 |
| Total Equity (MMAD) | 9,643.4 | 9,905.7 | 10,201.9 |
| Net Debt (MMAD) | 4,600 | 4,300 | 4,100 |
| Gearing (Net Debt/Equity) | 47.7% | 43.4% | 40.2% |
| Net Debt / EBITDA | 25.9x | 21.6x | 7.4x |
| Interest Coverage | 0.5x | 0.5x | 1.9x |
| Current Ratio | 2.9x | 2.9x | 2.7x |
| DSO (days) | 579 | 249 | 220 |
| Capex estimate (MMAD) | ~50 | ~55 | ~60 |

### Appendix B: Regional Market Data Sources

| Source | Data Used | Last Updated |
|--------|-----------|-------------|
| Bank Al-Maghrib (bkam.ma) | Key rate (2.75%), commercial loan rates (4.5–10%) | Q1 2026 |
| HCP (hcp.ma) | Population, urbanisation rates, housing deficit | Census 2024 |
| BKAM/ANHRT (bkam.ma) | Real estate price indices by region | Q4 2025 |
| FNBTP (fnbtp.ma) | Construction cost benchmarks | 2025 |
| MHPV (mhpv.gov.ma) | Housing demand, Law 18-00 details | 2025 |
| Al Omrane (alomrane.gov.ma) | Subsidised land programme pricing | 2025 |
| Addoha IFRS Reports | Balance sheet, income statement, KPIs (2022–2024) | FY 2024 |

### Appendix C: Full Feature List (26 Features)

**Raw inputs (13):** land_price_per_m2, construction_cost_per_m2, expected_selling_price_per_m2, num_units, total_area_m2, demographic_score, infrastructure_score, market_demand_score, sales_velocity_score, financing_rate, project_duration_months, region_encoded, project_type_encoded.

**Engineered (13):** gross_margin_ratio, price_to_cost_ratio, land_to_construction_ratio, total_project_cost, financing_burden, total_investment, break_even_price, safety_margin, safety_margin_pct, projected_roi_pct, demand_infra_composite, cost_per_unit, avg_unit_size.

### Appendix D: Technology Stack

| Component | Technology | Version |
|-----------|-----------|---------|
| ML (regression) | XGBoost | 2.0+ |
| ML (classification) | LightGBM | 4.3+ |
| ML pipeline | scikit-learn | 1.4+ |
| Explainability | SHAP | 0.44+ |
| Data validation | Pydantic | 2.6+ |
| Web interface | Streamlit | 1.32+ |
| Charts | Plotly | 5.19+ |
| Language | Python | 3.9+ |

### Appendix E: Glossary

| Term | Definition |
|------|-----------|
| **MMAD** | Millions of Moroccan Dirhams |
| **BMAD** | Billions of Moroccan Dirhams |
| **WIP** | Work-in-Progress — real estate inventory under development |
| **ROI** | (Revenue − Total Investment) / Total Investment × 100 |
| **ROI Gap** | Predicted ROI − Projected ROI (pp) |
| **TTP** | Time to Profitability (months until break-even) |
| **SHAP** | SHapley Additive exPlanations |
| **pp** | Percentage points |
| **DSO** | Days Sales Outstanding = Trade Receivables / Revenue × 365 |
| **EBIT** | Earnings Before Interest and Tax |
| **EBITDA** | EBIT + Depreciation & Amortisation |
| **ROCE** | Return on Capital Employed = EBIT / (Total Assets − Current Liabilities) |
| **Gearing** | Net Debt / Equity |
| **Law 18-00** | Moroccan social housing legislation |
| **BKAM** | Bank Al-Maghrib (Morocco's central bank) |
| **HCP** | Haut-Commissariat au Plan |
| **FNBTP** | Fédération Nationale du Bâtiment et des Travaux Publics |

---

*This document is prepared for internal use by Addoha Group's investment committee and senior management. Financial projections are forward-looking estimates and subject to market conditions. The AI system is a decision-support tool and does not replace professional judgement or regulatory compliance processes.*
