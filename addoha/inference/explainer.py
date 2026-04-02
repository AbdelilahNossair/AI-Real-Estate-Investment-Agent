"""
Explanation engine: combines SHAP-based and rule-based analysis.

Layer 1: SHAP — data-driven per-prediction feature attributions
Layer 2: Rules — domain-specific flags and actionable suggestions
"""
from addoha.config import REGIONS


def generate_explanation(
    features: dict,
    prediction: dict,
    region: str,
    project_type: str,
    shap_values: dict = None,
) -> dict:
    """
    Generate structured explanation for a prediction.

    Returns dict with: summary, roi_analysis, key_drivers, warnings,
                       suggestions, benchmark, shap_top_features
    """
    pred_roi   = prediction["predicted_roi_pct"]
    proj_roi   = prediction["projected_roi_pct"]
    roi_gap    = prediction["roi_gap"]
    risk       = prediction["risk_level"]
    ttp        = prediction["ttp_months"]
    rec        = prediction["recommendation"]
    conf       = prediction["confidence"]
    bench_roi  = REGIONS[region]["benchmark_roi"].get(project_type, 15)

    # ── Summary ──────────────────────────────────────────────────────────
    rec_phrases = {
        "Pursue": f"Strong opportunity. The model predicts {pred_roi:.1f}% ROI with {conf:.0%} confidence.",
        "Adjust": f"Potential exists but adjustments needed. Predicted ROI is {pred_roi:.1f}% — below optimal thresholds.",
        "Reject": f"Project does not meet viability criteria. Predicted ROI is {pred_roi:.1f}% with {risk} risk.",
    }
    summary = rec_phrases[rec]

    # ── ROI analysis (projected vs predicted) ────────────────────────────
    if abs(roi_gap) < 3:
        gap_assessment = (
            f"The ML model's prediction ({pred_roi:.1f}%) closely matches the accounting "
            f"projection ({proj_roi:.1f}%). Market conditions are likely stable for this project profile."
        )
    elif roi_gap < -3:
        gap_assessment = (
            f"The ML model predicts {abs(roi_gap):.1f}pp LOWER ROI than the accounting projection "
            f"({pred_roi:.1f}% vs {proj_roi:.1f}%). This suggests the model has learned that projects "
            f"with this profile (region, type, scores) historically underperform their projections — "
            f"likely due to market cycle risk, regulatory delays, or competitive pressure."
        )
    else:
        gap_assessment = (
            f"The ML model predicts {roi_gap:.1f}pp HIGHER ROI than the accounting projection "
            f"({pred_roi:.1f}% vs {proj_roi:.1f}%). This suggests favourable hidden factors: "
            f"projects in {region} with this profile tend to outperform expectations."
        )

    roi_analysis = {
        "predicted_roi":  pred_roi,
        "projected_roi":  proj_roi,
        "gap":            roi_gap,
        "assessment":     gap_assessment,
    }

    # ── Key drivers ──────────────────────────────────────────────────────
    key_drivers = []
    safety_pct  = features.get("safety_margin_pct", 0) * 100
    demand      = features.get("market_demand_score", 5)
    p2c         = features.get("price_to_cost_ratio", 1.0)
    fin_rate    = features.get("financing_rate", 0.065)
    composite   = features.get("demand_infra_composite", 5)

    for factor, val, thresholds in [
        ("Safety Margin", f"{safety_pct:.1f}%",
         [(20, "Strong", "positive"), (10, "Adequate", "neutral"), (0, "Thin — vulnerable to overruns", "negative")]),
        ("Market Demand", f"{demand:.1f}/10",
         [(7, "High", "positive"), (5, "Moderate", "neutral"), (0, "Weak", "negative")]),
        ("Price-to-Cost Ratio", f"{p2c:.2f}x",
         [(1.5, "Healthy margin", "positive"), (1.15, "Tight margin", "neutral"), (0, "Below break-even risk", "negative")]),
        ("Financing Rate", f"{fin_rate * 100:.1f}%",
         [(0, "High — increases cost of capital", "negative"), (0.065, "Favourable", "positive"), (0.080, "Standard", "neutral")]),
        ("Location Quality", f"{composite:.1f}/10",
         [(7, "Prime location", "positive"), (5.5, "Good location", "neutral"), (0, "Secondary location", "negative")]),
    ]:
        if factor == "Financing Rate":
            if fin_rate <= 0.065:
                key_drivers.append({"factor": factor, "value": val, "assessment": "Favourable", "impact": "positive"})
            elif fin_rate <= 0.08:
                key_drivers.append({"factor": factor, "value": val, "assessment": "Standard", "impact": "neutral"})
            else:
                key_drivers.append({"factor": factor, "value": val, "assessment": "High — increases cost of capital", "impact": "negative"})
        else:
            numeric_val = float(val.replace("%", "").replace("x", "").split("/")[0])
            for threshold, label, impact in thresholds:
                if numeric_val >= threshold:
                    key_drivers.append({"factor": factor, "value": val, "assessment": label, "impact": impact})
                    break

    # ── Warnings ─────────────────────────────────────────────────────────
    warnings = []
    if safety_pct < 10:
        warnings.append(
            f"Thin safety margin ({safety_pct:.1f}%) leaves minimal buffer for cost overruns."
        )
    if fin_rate > 0.08:
        warnings.append(
            f"High financing rate ({fin_rate * 100:.1f}%) significantly increases capital cost."
        )
    if ttp > 48:
        warnings.append(
            f"Long time to profitability ({ttp} months) increases market cycle exposure."
        )
    if risk == "High":
        warnings.append(
            "Risk assessment is HIGH. Multiple unfavourable factors present."
        )
    if demand < 5:
        warnings.append(
            f"Weak market demand ({demand:.1f}/10). Conduct detailed demand study before committing."
        )
    if roi_gap < -8:
        warnings.append(
            f"The ML model predicts {abs(roi_gap):.1f}pp lower ROI than the accounting formula suggests. "
            "This project profile has historically underperformed expectations."
        )
    if conf < 0.50:
        warnings.append(
            f"Low model confidence ({conf:.0%}). The project profile is unusual — "
            "consider additional due diligence."
        )

    # ── Suggestions ──────────────────────────────────────────────────────
    suggestions = []
    if rec in ("Adjust", "Reject"):
        land_price = features.get("land_price_per_m2", 0)
        area       = features.get("total_area_m2", 1)

        if land_price > 0:
            equity = (land_price + features.get("construction_cost_per_m2", 0)) * area * 0.30
            delta  = land_price * 0.10 * area
            roi_boost = (delta / max(total_inv, 1)) * 100 if (total_inv := features.get("total_investment", equity)) > 0 else 0
            suggestions.append(
                f"Negotiating a 10% land cost reduction could improve ROI by ~{roi_boost:.1f}pp."
            )
        if fin_rate > 0.07:
            suggestions.append(
                f"Securing financing at 6.5% (vs {fin_rate * 100:.1f}%) would reduce financing burden. "
                "Explore BAM-backed social housing loan programmes."
            )
        if p2c < 1.20:
            target = (features.get("land_price_per_m2", 0) + features.get("construction_cost_per_m2", 0)) * 1.35
            suggestions.append(
                f"Consider premium positioning to achieve ~{target:,.0f} MAD/m² selling price."
            )
        if demand < 6:
            suggestions.append("Defer project until market demand improves, or reduce project scale.")
        if project_type == "social":
            suggestions.append(
                "Ensure all government incentives are captured: TVA exemption (16.7% saving), "
                "Al Omrane subsidised land, IS tax reduction."
            )

    # ── SHAP top features ─────────────────────────────────────────────────
    shap_top = []
    if shap_values:
        for name, val in list(shap_values.items())[:8]:
            direction = "increases" if val > 0 else "decreases"
            shap_top.append({
                "feature": name.replace("_", " ").title(),
                "shap_value": val,
                "direction": direction,
                "impact": f"{direction} predicted ROI by {abs(val):.2f}pp",
            })

    # ── Benchmark ─────────────────────────────────────────────────────────
    bench_gap = pred_roi - bench_roi
    benchmark = {
        "region":        region,
        "project_type":  project_type,
        "benchmark_roi": bench_roi,
        "project_roi":   pred_roi,
        "gap":           round(bench_gap, 1),
        "assessment": (
            f"Predicted ROI of {pred_roi:.1f}% is "
            f"{'above' if bench_gap >= 0 else 'below'} the {region} "
            f"{project_type.replace('_', ' ')} benchmark of {bench_roi}% "
            f"by {abs(bench_gap):.1f}pp."
        ),
    }

    return {
        "summary":            summary,
        "roi_analysis":       roi_analysis,
        "key_drivers":        key_drivers,
        "warnings":           warnings,
        "suggestions":        suggestions,
        "benchmark":          benchmark,
        "shap_top_features":  shap_top,
    }
