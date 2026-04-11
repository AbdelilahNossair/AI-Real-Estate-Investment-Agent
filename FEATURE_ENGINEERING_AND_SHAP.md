# Feature Engineering & SHAP Interpretation
### Addoha AI Investment Agent — Technical Reference

---

## 1. Feature Engineering

The model never sees raw inputs directly. Every prediction starts with **13 raw inputs** that are expanded into **26 features** through engineering. This matters because the model learns from relationships that raw numbers alone cannot express.

### 1.1 Raw Inputs (13 features)

These are the values entered by the analyst:

| Feature | Unit | Description |
|---|---|---|
| `land_price_per_m2` | MAD/m² | Acquisition price of the plot |
| `construction_cost_per_m2` | MAD/m² | All-in build cost (materials + labour + overhead) |
| `expected_selling_price_per_m2` | MAD/m² | Target average selling price |
| `num_units` | count | Number of apartments/villas to be built and sold |
| `total_area_m2` | m² | Total gross floor area of the development |
| `demographic_score` | 1–10 | Population growth and urbanisation attractiveness |
| `infrastructure_score` | 1–10 | Road, utility, and amenity quality near the site |
| `market_demand_score` | 1–10 | Current buyer demand in the sub-market |
| `sales_velocity_score` | 1–10 | Historical speed at which units sell in the region |
| `financing_rate` | decimal | Annual bank loan interest rate (e.g. 0.065 = 6.5%) |
| `project_duration_months` | months | Planned construction + sales period |
| `region` | categorical | One of 8 Moroccan cities — encoded ordinally by market tier |
| `project_type` | categorical | `social` / `mid_range` / `premium` — encoded ordinally |

The region encoding is **ordinal by market tier** (Oujda=0 → Casablanca=7), not arbitrary. This tells the model that Casablanca and Rabat are structurally stronger markets than Meknes or Oujda.

---

### 1.2 Engineered Features (13 additional features)

Derived automatically by the `AddohaPreprocessor` before any model sees the data:

#### Financial Ratios

| Feature | Formula | Why it matters |
|---|---|---|
| `gross_margin_ratio` | `(selling − land − construction) / selling` | Captures the raw margin without scale effects. A project selling at 12,000 MAD/m² with 8,000 MAD/m² costs has 33% gross margin regardless of project size. |
| `price_to_cost_ratio` | `selling / (land + construction)` | How many times over the cost the selling price is. Below 1.15 = dangerously thin. Above 1.5 = healthy. |
| `land_to_construction_ratio` | `land / construction` | High ratios flag land-heavy projects where value is locked in the plot, not the build — common in premium urban sites. |
| `safety_margin` | `selling_price − break_even_price` (MAD/m²) | Absolute buffer before the project loses money per square metre. |
| `safety_margin_pct` | `safety_margin / break_even_price` | Same buffer as a percentage — comparable across projects of different scales. |

#### Project-Scale Financials

| Feature | Formula | Why it matters |
|---|---|---|
| `total_project_cost` | `(land + construction) × area` | Total land + build spend in MAD — tells the model the project's scale. |
| `financing_burden` | `total_cost × 0.70 × rate × (duration / 12)` | The actual cost of borrowing (70% of project is typically debt-financed). This grows linearly with both rate and duration. |
| `total_investment` | `total_cost + financing_burden` | The true capital committed including the cost of time. |
| `break_even_price` | `total_investment / area` | The minimum selling price per m² to recover all costs. |
| `projected_roi_pct` | `(revenue − total_inv) / total_inv × 100` | Accounting-based ROI estimate. The ML model predicts the **actual** ROI, and the gap between them is the model's key value-add signal. |

#### Market Quality

| Feature | Formula | Why it matters |
|---|---|---|
| `demand_infra_composite` | `0.40×demand + 0.30×infra + 0.20×demo + 0.10×velocity` | A single location quality score weighted by investment importance. Demand and infrastructure are weighted highest because they most directly drive absorption and risk. |
| `cost_per_unit` | `total_cost / num_units` | Per-unit economics — controls for projects with very different unit counts. |
| `avg_unit_size` | `total_area / num_units` | Average apartment size. Affects buyer segment, financing access, and absorption speed. |

---

### 1.3 Why engineer features at all?

A linear model might learn that `selling_price` and `construction_cost` are both important. But it struggles to learn that what really matters is their **ratio**. By pre-computing `price_to_cost_ratio`, we make that relationship explicit. The XGBoost model can then learn a simple threshold rule ("if ratio < 1.15 → high risk") rather than having to discover it from the interaction of two raw numbers.

The `financing_burden` is another example: `financing_rate = 0.07` and `duration = 48` individually say little. Their product, scaled by total cost, tells you exactly how much the loan is costing — that is what the model needs.

---

## 2. SHAP — What It Is and How to Read It

### 2.1 The core idea

Every ML model is a black box that takes 26 numbers in and produces a prediction out. SHAP (**SH**apley **A**dditive ex**P**lanations) opens that box for a **single specific prediction** and answers:

> *"How much did each of these 26 features push the predicted ROI up or down, compared to the average prediction?"*

The answer is a number in **percentage points** for each feature. If `safety_margin_pct` has a SHAP value of `+3.2`, it means this project's safety margin contributed **+3.2 percentage points** to the predicted ROI compared to what the model would predict for an average project.

### 2.2 The math in one sentence

SHAP values are derived from cooperative game theory. Each feature is treated as a "player". Its SHAP value is its **average marginal contribution** to the prediction across all possible orderings in which features could be added. This guarantees they sum to exactly the difference between the prediction and the baseline:

```
baseline_prediction + Σ(all SHAP values) = this_project's_prediction
```

For example, if the average predicted ROI across all projects is 17% and this project is predicted at 24%, the SHAP values across all 26 features must sum to exactly **+7pp**.

### 2.3 Reading the bar chart

The SHAP bar chart in the Predict page shows features sorted by **absolute impact** — the features that moved the prediction the most appear at the top, regardless of direction.

| Bar colour | Meaning |
|---|---|
| **Green** | This feature pushed the predicted ROI **up** (positive contribution) |
| **Red** | This feature pushed the predicted ROI **down** (negative contribution) |
| **Bar length** | How large the effect was in percentage points |

**Example interpretation:**

```
projected_roi_pct        +4.8pp  ← accounting formula already says this is good
safety_margin            +2.1pp  ← large price buffer above break-even
financing_rate           -3.2pp  ← high interest rate is dragging the prediction down
demand_infra_composite   +1.9pp  ← strong location
region_encoded           +1.4pp  ← Casablanca premium vs average region
```

Reading this: the model is predicting a higher-than-average ROI primarily because the accounting fundamentals are strong and the location is premium, but a high financing rate is the single biggest drag.

### 2.4 The five most important features in this model

Based on training data, these features consistently have the largest SHAP values:

1. **`projected_roi_pct`** — The accounting-based ROI estimate is the strongest single signal. The ML model adjusts it up or down based on everything else, but it starts there.

2. **`safety_margin` / `safety_margin_pct`** — How far above break-even the selling price sits. Projects with thin margins get penalised heavily because any cost overrun or absorption miss turns them negative.

3. **`price_to_cost_ratio`** — Directly encodes how much value the developer is extracting relative to what they spent. The model has learned a sharp threshold around 1.15–1.20x.

4. **`demand_infra_composite`** — The location quality score. Strong markets (Casa, Rabat) consistently receive positive SHAP contributions; secondary markets negative.

5. **`financing_rate`** — At 70% leverage, a 1pp change in rate ripples directly into `financing_burden` and ROI. The model amplifies this signal.

### 2.5 SHAP vs Feature Importance — what's the difference?

The dashboard shows both:

| | Global Feature Importance | SHAP Values |
|---|---|---|
| **Scope** | Entire training dataset | This one prediction |
| **Question answered** | Which features matter most *on average*? | Why did the model predict *this specific number*? |
| **Use case** | Understanding the model | Explaining a decision to a client or investment committee |
| **Direction** | No direction — just importance | Signed: positive means "pushed ROI up", negative means "pushed ROI down" |

Global importance tells you `safety_margin_pct` is one of the most important features overall. SHAP tells you that *for this particular project in Oujda with a 12% safety margin*, the safety margin pushed the prediction down by 1.4pp because 12% is below the model's learned threshold for this region.

### 2.6 Practical use in investment decisions

When presenting a recommendation to Addoha's investment committee:

- **"Pursue" + large positive SHAP on `projected_roi_pct` and `safety_margin`** → The fundamentals are genuinely strong. High conviction.
- **"Pursue" + large positive SHAP on `region_encoded` only** → The recommendation is driven mainly by location, not project economics. Worth scrutinising the margin structure.
- **"Reject" + large negative SHAP on `financing_rate`** → The project might be viable at a lower rate. Try re-running with secured financing at 6.5%.
- **"Reject" + large negative SHAP on `price_to_cost_ratio`** → The selling price is too close to cost. Either renegotiate land price or target a higher market segment.

SHAP turns the model from "trust me" into "here is exactly why" — which is the difference between a tool analysts use once and one they use every day.

---

## 3. Full Feature Reference (all 26)

| # | Feature | Raw / Engineered | Typical range |
|---|---|---|---|
| 1 | `land_price_per_m2` | Raw | 600–22,000 MAD/m² |
| 2 | `construction_cost_per_m2` | Raw | 2,500–9,000 MAD/m² |
| 3 | `expected_selling_price_per_m2` | Raw | 3,500–35,000 MAD/m² |
| 4 | `num_units` | Raw | 5–1,000 |
| 5 | `total_area_m2` | Raw | 500–150,000 m² |
| 6 | `demographic_score` | Raw | 1–10 |
| 7 | `infrastructure_score` | Raw | 1–10 |
| 8 | `market_demand_score` | Raw | 1–10 |
| 9 | `sales_velocity_score` | Raw | 1–10 |
| 10 | `financing_rate` | Raw | 3%–10% |
| 11 | `project_duration_months` | Raw | 12–84 months |
| 12 | `region_encoded` | Raw (encoded) | 0 (Oujda) → 7 (Casablanca) |
| 13 | `project_type_encoded` | Raw (encoded) | 0 (social) → 2 (premium) |
| 14 | `gross_margin_ratio` | Engineered | 0.0–0.70 |
| 15 | `price_to_cost_ratio` | Engineered | 0.8–4.0x |
| 16 | `land_to_construction_ratio` | Engineered | 0.1–5.0x |
| 17 | `total_project_cost` | Engineered | MAD |
| 18 | `financing_burden` | Engineered | MAD |
| 19 | `total_investment` | Engineered | MAD |
| 20 | `break_even_price` | Engineered | MAD/m² |
| 21 | `safety_margin` | Engineered | MAD/m² |
| 22 | `safety_margin_pct` | Engineered | -20% → +80% |
| 23 | `projected_roi_pct` | Engineered | -20% → +60% |
| 24 | `demand_infra_composite` | Engineered | 1–10 |
| 25 | `cost_per_unit` | Engineered | MAD |
| 26 | `avg_unit_size` | Engineered | m² per unit |

---

*Sources: Bank Al-Maghrib (financing rates), HCP 2024 census, BKAM/ANHRT price indices, FNBTP construction cost estimates, Law 18-00 social housing programme.*
