"""
Pydantic schemas for input validation and output contracts.
"""
from typing import Literal, Optional
from pydantic import BaseModel, Field, model_validator


RegionType = Literal[
    "Casablanca", "Rabat", "Marrakech", "Fes",
    "Agadir", "Tangier", "Meknes", "Oujda"
]
ProjectTypeEnum = Literal["social", "mid_range", "premium"]
RiskLevelEnum = Literal["Low", "Medium", "High"]
RecommendationEnum = Literal["Pursue", "Adjust", "Reject"]


class ProjectInput(BaseModel):
    project_name:                   str            = "Unnamed Project"
    region:                         RegionType
    project_type:                   ProjectTypeEnum
    land_price_per_m2:              float = Field(..., ge=0,     le=50_000,  description="Land acquisition price (MAD/m²). 0 for subsidised social housing.")
    construction_cost_per_m2:       float = Field(..., ge=1500,  le=15_000,  description="All-in construction cost (MAD/m²)")
    expected_selling_price_per_m2:  float = Field(..., ge=1500,  le=80_000,  description="Expected average selling price (MAD/m²)")
    num_units:                      int   = Field(..., ge=5,     le=1000,    description="Number of units to build and sell")
    total_area_m2:                  float = Field(..., ge=500,               description="Total gross floor area (m²)")
    demographic_score:              float = Field(..., ge=1.0,   le=10.0,    description="Population growth / urbanisation attractiveness (1–10)")
    infrastructure_score:           float = Field(..., ge=1.0,   le=10.0,    description="Road, utility, and amenity quality (1–10)")
    market_demand_score:            float = Field(..., ge=1.0,   le=10.0,    description="Current buyer demand in the area (1–10)")
    sales_velocity_score:           float = Field(..., ge=1.0,   le=10.0,    description="Historical sales speed in the region (1–10)")
    financing_rate:                 float = Field(..., ge=0.03,  le=0.15,    description="Annual bank loan interest rate (e.g. 0.065 = 6.5%)")
    project_duration_months:        int   = Field(..., ge=12,    le=84,      description="Estimated construction duration (months)")

    @model_validator(mode="after")
    def selling_price_must_be_viable(self):
        total_unit_cost = (self.land_price_per_m2 + self.construction_cost_per_m2)
        if total_unit_cost > 0 and self.expected_selling_price_per_m2 < total_unit_cost * 0.70:
            raise ValueError(
                f"Selling price ({self.expected_selling_price_per_m2:.0f} MAD/m²) is below "
                f"70% of total unit cost ({total_unit_cost * 0.70:.0f} MAD/m²)."
            )
        return self


class PredictionOutput(BaseModel):
    project_name:           str
    # ML model predictions (the primary outputs)
    predicted_roi_pct:      float
    predicted_risk_level:   RiskLevelEnum
    predicted_ttp_months:   int
    recommendation:         RecommendationEnum
    confidence:             float           # recommendation probability
    # Projected (accounting) calculation
    projected_roi_pct:      float
    roi_gap:                float           # predicted - projected (model value-add)
    # Explanation
    explanation:            dict
    shap_values:            Optional[dict] = None
    shap_error:             Optional[str]  = None
    feature_importances:    dict
    # Financial summary
    total_investment_mad:   float
    estimated_revenue_mad:  float
    break_even_price_per_m2: float
    safety_margin_pct:      float
    # Benchmark
    benchmark_roi:          Optional[float] = None
    benchmark_gap:          Optional[float] = None
