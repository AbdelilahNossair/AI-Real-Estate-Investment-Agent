"""
Demo script: showcases predictions across 5 representative projects.
Run: python scripts/demo.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from addoha.inference.predictor import AddohaPredictor

MODELS_DIR = Path("models/saved")

# ── Five representative projects spanning all recommendation outcomes ──────
PROJECTS = [
    {
        "project_name":                   "Casablanca Palmier Premium Tower",
        "region":                         "Casablanca",
        "project_type":                   "premium",
        "land_price_per_m2":              7_000,     # prime but moderate land
        "construction_cost_per_m2":       8_500,
        "expected_selling_price_per_m2":  38_000,
        "num_units":                      50,
        "total_area_m2":                  8_500,
        "demographic_score":              8.5,
        "infrastructure_score":           9.0,
        "market_demand_score":            8.8,
        "sales_velocity_score":           8.2,
        "financing_rate":                 0.055,
        "project_duration_months":        36,
    },
    {
        "project_name":                   "Rabat Agdal Mid-Range Residences",
        "region":                         "Rabat",
        "project_type":                   "mid_range",
        "land_price_per_m2":              4_500,
        "construction_cost_per_m2":       5_000,
        "expected_selling_price_per_m2":  22_000,
        "num_units":                      100,
        "total_area_m2":                  11_000,
        "demographic_score":              7.5,
        "infrastructure_score":           7.8,
        "market_demand_score":            7.2,
        "sales_velocity_score":           6.8,
        "financing_rate":                 0.060,
        "project_duration_months":        30,
    },
    {
        "project_name":                   "Tangier Logistics Belt Mid-Range",
        "region":                         "Tangier",
        "project_type":                   "mid_range",
        "land_price_per_m2":              4_000,
        "construction_cost_per_m2":       4_500,
        "expected_selling_price_per_m2":  13_500,  # moderate margin → Adjust territory
        "num_units":                      90,
        "total_area_m2":                  10_800,
        "demographic_score":              7.2,
        "infrastructure_score":           6.5,
        "market_demand_score":            6.5,
        "sales_velocity_score":           6.2,
        "financing_rate":                 0.072,
        "project_duration_months":        30,
    },
    {
        "project_name":                   "Agadir Coastal Mid-Range — Marginal",
        "region":                         "Agadir",
        "project_type":                   "mid_range",
        "land_price_per_m2":              7_000,
        "construction_cost_per_m2":       5_500,
        "expected_selling_price_per_m2":  15_000,
        "num_units":                      100,
        "total_area_m2":                  12_000,
        "demographic_score":              5.5,
        "infrastructure_score":           6.0,
        "market_demand_score":            5.8,
        "sales_velocity_score":           5.5,
        "financing_rate":                 0.082,
        "project_duration_months":        36,
    },
    {
        "project_name":                   "Oujda Peripheral Housing — Distressed",
        "region":                         "Oujda",
        "project_type":                   "social",
        "land_price_per_m2":              800,
        "construction_cost_per_m2":       2_500,
        "expected_selling_price_per_m2":  2_900,     # very tight margin
        "num_units":                      300,
        "total_area_m2":                  21_000,
        "demographic_score":              3.5,
        "infrastructure_score":           4.0,
        "market_demand_score":            3.2,
        "sales_velocity_score":           3.0,
        "financing_rate":                 0.095,
        "project_duration_months":        24,
    },
]

REC_ICONS  = {"Pursue": "✅", "Adjust": "⚠️", "Reject": "❌"}
RISK_ICONS = {"Low": "🟢", "Medium": "🟡", "High": "🔴"}


def main():
    print("\n" + "=" * 65)
    print("  ADDOHA AI INVESTMENT AGENT — DEMO")
    print("=" * 65)

    if not (MODELS_DIR / "roi_model.joblib").exists():
        print("\n[ERROR] Models not found. Run the training pipeline first:")
        print("  bash scripts/run_pipeline.sh")
        return

    predictor = AddohaPredictor(models_dir=MODELS_DIR)

    for project in PROJECTS:
        print(f"\n{'─' * 65}")
        print(f"  Project: {project['project_name']}")
        print(f"  Region:  {project['region']} | Type: {project['project_type']}")
        print(f"{'─' * 65}")

        try:
            result = predictor.predict(project)
            rec_icon  = REC_ICONS[result.recommendation]
            risk_icon = RISK_ICONS[result.predicted_risk_level]

            print(f"  {rec_icon} Recommendation : {result.recommendation} ({result.confidence:.0%} confidence)")
            print(f"  📈 Predicted ROI  : {result.predicted_roi_pct:.1f}%")
            print(f"  📊 Projected ROI  : {result.projected_roi_pct:.1f}%  (accounting formula)")
            print(f"  📐 ROI Gap        : {result.roi_gap:+.1f}pp  (ML vs formula)")
            if result.benchmark_roi:
                print(f"  🏢 Benchmark ROI  : {result.benchmark_roi}%  (gap: {result.benchmark_gap:+.1f}pp)")
            print(f"  {risk_icon} Risk Level      : {result.predicted_risk_level}")
            print(f"  ⏱  Time to Profit : {result.predicted_ttp_months} months")
            print(f"  💰 Investment      : {result.total_investment_mad:,.0f} MAD")
            print(f"  💵 Revenue         : {result.estimated_revenue_mad:,.0f} MAD")
            print(f"  🛡  Safety Margin  : {result.safety_margin_pct:.1f}%")

            expl = result.explanation
            print(f"\n  Summary: {expl.get('summary', '')}")
            ra = expl.get("roi_analysis", {})
            if ra:
                print(f"  {ra.get('assessment', '')}")
            bench = expl.get("benchmark", {})
            if bench:
                print(f"  {bench.get('assessment', '')}")
            for w in expl.get("warnings", [])[:2]:
                print(f"  ⚠ {w}")
            for s in expl.get("suggestions", [])[:1]:
                print(f"  → {s}")

        except Exception as e:
            print(f"  [ERROR] {e}")

    print(f"\n{'=' * 65}\n")


if __name__ == "__main__":
    main()
