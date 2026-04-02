"""
Stochastic lifecycle simulator for Moroccan real estate projects.

Architecture:
  1. Sample OBSERVABLE features from real regional distributions
  2. Compute PROJECTED financials (what a naïve investor would expect)
  3. Simulate HIDDEN shocks (market cycle, delays, overruns, competition)
  4. Compute ACTUAL outcomes post-simulation
  5. Targets = actual outcomes → model learns to predict uncertain reality

The model sees features from step 1 but must predict outcomes from step 4.
Hidden variables create genuine uncertainty (expected R² ~ 0.65–0.85).
"""
import numpy as np
import pandas as pd
from pathlib import Path

from addoha.config import (
    REGIONS, PROJECT_TYPES, REGION_ORDER, REGIONS_BY_TIER,
    EQUITY_RATIO, LOAN_RATIO,
    SOCIAL_HOUSING,
    MARKET_CYCLES, CYCLE_PROBABILITIES, SIMULATION_PARAMS,
    VELOCITY_ABSORPTION_ANCHORS,
)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _velocity_to_absorption(velocity: float) -> float:
    """Piecewise linear interpolation: velocity score → base absorption rate."""
    anchors = sorted(VELOCITY_ABSORPTION_ANCHORS.items())
    vs  = [a[0] for a in anchors]
    as_ = [a[1] for a in anchors]
    return float(np.interp(velocity, vs, as_))


class SyntheticDataGenerator:
    """
    Full lifecycle simulator producing training data where targets
    reflect stochastic reality, not deterministic formulas.
    """

    def generate(self, n_samples: int = 8000, seed: int = 42) -> pd.DataFrame:
        """
        Generate n_samples simulated real estate projects.

        Returns DataFrame with:
          - Observable features (13 columns)
          - Projected financials (computed from observables)
          - Actual outcomes from stochastic simulation (targets)
        """
        rng = np.random.RandomState(seed)
        region_names = list(REGIONS.keys())
        type_names   = list(PROJECT_TYPES.keys())
        type_weights = [PROJECT_TYPES[t]["sampling_weight"] for t in type_names]

        samples = []
        for _ in range(n_samples):
            region       = rng.choice(region_names)
            project_type = rng.choice(type_names, p=type_weights)

            # Step 1: Sample observable features
            features = self._sample_features(region, project_type, rng)

            # Step 2: Compute projected financials (what the investor expects)
            features = self._compute_projected(features)

            # Step 3+4: Simulate hidden shocks → compute actual outcomes
            features = self._simulate_lifecycle(features, rng)

            samples.append(features)

        df = pd.DataFrame(samples)
        self._assign_risk_and_recommendation(df)
        self._print_stats(df)
        return df

    # ──────────────────────────────────────────────────────────────────────
    # Step 1: Sample observable features from real distributions
    # ──────────────────────────────────────────────────────────────────────

    def _sample_features(
        self, region: str, project_type: str, rng: np.random.RandomState
    ) -> dict:
        rc = REGIONS[region]
        tc = PROJECT_TYPES[project_type]

        # Sizing
        unit_size   = rng.uniform(*tc["unit_size_range"])
        num_units   = int(rng.randint(*tc["unit_count_range"]))
        floor_area  = unit_size * num_units * rng.uniform(1.05, 1.18)

        # Construction cost (anchored to FNBTP data, modulated by type)
        c_low, c_high = rc["construction_range"]
        cml, cmh      = tc["construction_multiplier"]
        construction_cost = rng.uniform(c_low, c_high) * rng.uniform(cml, cmh)

        # Land price
        if project_type == "social" and SOCIAL_HOUSING["land_subsidy"]:
            # Government-subsidised land (Al Omrane programme)
            land_low, land_high = SOCIAL_HOUSING["land_price_range"]
            land_price = rng.uniform(land_low, land_high)
            # TVA exemption reduces effective construction cost
            construction_cost *= (1 - SOCIAL_HOUSING["tva_saving_pct"])
        else:
            land_low, land_high = rc["land_price_range"]
            land_price = rng.uniform(land_low, land_high)

        # Selling price (from regional market data)
        sell_low, sell_high = rc["selling_price_range"]
        selling_price = rng.uniform(sell_low, sell_high)

        # Social housing cap enforcement
        if project_type == "social":
            max_sell_m2 = SOCIAL_HOUSING["selling_cap_per_unit"] / unit_size
            selling_price = min(selling_price, max_sell_m2)
            # Floor: must have some margin above cost (subsidies make this viable)
            selling_price = max(selling_price, (land_price + construction_cost) * rng.uniform(1.08, 1.20))

        # Non-social: selling price must have meaningful developer margin
        if project_type != "social":
            margin_mult = rng.uniform(1.35, 1.80) if project_type == "premium" else rng.uniform(1.30, 1.60)
            min_sell = (land_price + construction_cost) * margin_mult
            selling_price = max(selling_price, min_sell)

        # Market scores (from HCP/BKAM distributions)
        def score(mean, std):
            return float(np.clip(rng.normal(mean, std), 1.0, 10.0))

        demand_score   = score(rc["demand_score_mean"],   rc["demand_score_std"])
        infra_score    = score(rc["infra_score_mean"],    rc["infra_score_std"])
        demo_score     = score(rc["demo_score_mean"],     rc["demo_score_std"])
        velocity_score = score(rc["sales_velocity_mean"], rc["sales_velocity_std"])

        financing_rate  = rng.uniform(*rc["financing_rate_range"])
        duration_months = int(rng.randint(*tc["duration_range"]))

        return {
            "region":                         region,
            "project_type":                   project_type,
            "market_tier":                    rc["market_tier"],
            "land_price_per_m2":              round(land_price, 2),
            "construction_cost_per_m2":       round(construction_cost, 2),
            "expected_selling_price_per_m2":  round(selling_price, 2),
            "num_units":                      num_units,
            "total_area_m2":                  round(floor_area, 2),
            "demographic_score":              round(demo_score, 2),
            "infrastructure_score":           round(infra_score, 2),
            "market_demand_score":            round(demand_score, 2),
            "sales_velocity_score":           round(velocity_score, 2),
            "financing_rate":                 round(financing_rate, 4),
            "project_duration_months":        duration_months,
        }

    # ──────────────────────────────────────────────────────────────────────
    # Step 2: Projected financials (deterministic, no hidden info)
    # ──────────────────────────────────────────────────────────────────────

    def _compute_projected(self, f: dict) -> dict:
        """What the investor would estimate before breaking ground."""
        land  = f["land_price_per_m2"]
        const = f["construction_cost_per_m2"]
        sell  = f["expected_selling_price_per_m2"]
        area  = f["total_area_m2"]
        rate  = f["financing_rate"]
        dur   = f["project_duration_months"]
        vel   = f["sales_velocity_score"]

        total_cost     = (land + const) * area
        financing_cost = total_cost * LOAN_RATIO * rate * (dur / 12)
        total_inv      = total_cost + financing_cost
        absorption     = _velocity_to_absorption(vel)
        revenue        = sell * area * absorption

        f["projected_total_cost"]     = round(total_cost, 0)
        f["projected_financing_cost"] = round(financing_cost, 0)
        f["projected_total_inv"]      = round(total_inv, 0)
        f["projected_revenue"]        = round(revenue, 0)
        f["projected_roi_pct"]        = round(
            (revenue - total_inv) / max(total_inv, 1) * 100, 2
        )
        return f

    # ──────────────────────────────────────────────────────────────────────
    # Step 3+4: Stochastic lifecycle simulation
    # ──────────────────────────────────────────────────────────────────────

    def _simulate_lifecycle(self, f: dict, rng: np.random.RandomState) -> dict:
        """
        Simulate hidden variables that affect actual project outcomes.
        These are NOT available as model features — they represent
        the genuine uncertainty the model must learn to approximate.
        """
        tier = f["market_tier"]
        ptype = f["project_type"]
        sp = SIMULATION_PARAMS

        # ── 1) Market cycle (hidden) ──────────────────────────────
        cycle_probs = CYCLE_PROBABILITIES[tier]
        cycle_name  = rng.choice(["boom", "stable", "downturn"], p=cycle_probs)
        cycle       = MARKET_CYCLES[cycle_name]

        sell_mult     = rng.uniform(*cycle["selling_price_mult"])
        absorb_mult   = rng.uniform(*cycle["absorption_mult"])
        cost_pressure = rng.uniform(*cycle["cost_pressure_mult"])

        # ── 2) Construction cost overrun (hidden) ─────────────────
        sigma = sp["cost_overrun_sigma"][ptype]
        if f["infrastructure_score"] < 5:
            sigma += sp["cost_overrun_infra_penalty"]
        cost_overrun = float(np.exp(rng.normal(0, sigma)))   # lognormal

        # ── 3) Regulatory delay (hidden) ──────────────────────────
        delay_params = sp["delay_by_tier"][tier]
        delay_factor = max(0.9, rng.normal(delay_params["mean"], delay_params["std"]))

        # ── 4) Competition (hidden) ───────────────────────────────
        comp_range = sp["competition_by_tier"][tier]
        competition = rng.uniform(*comp_range)

        # ── 5) Buyer sentiment (hidden) ───────────────────────────
        sentiment = rng.uniform(*sp["buyer_sentiment_range"])

        # ── 6) Interest rate drift (hidden) ───────────────────────
        rate_drift = rng.normal(0, sp["rate_drift_std"])

        # ── Compute actual outcomes ───────────────────────────────
        actual_const_cost = f["construction_cost_per_m2"] * cost_overrun * cost_pressure
        actual_duration   = max(12, int(f["project_duration_months"] * delay_factor))
        actual_sell_price = f["expected_selling_price_per_m2"] * sell_mult
        actual_rate       = max(0.03, f["financing_rate"] + rate_drift)

        # Social housing cap still applies to actual price
        if ptype == "social":
            unit_size = f["total_area_m2"] / max(f["num_units"], 1) / 1.12
            max_sell  = SOCIAL_HOUSING["selling_cap_per_unit"] / max(unit_size, 50)
            actual_sell_price = min(actual_sell_price, max_sell)

        # Actual absorption = base × market_cycle × competition × sentiment
        base_absorption    = _velocity_to_absorption(f["sales_velocity_score"])
        actual_absorption  = np.clip(
            base_absorption * absorb_mult * competition * sentiment,
            0.15, 0.98
        )

        # Actual financials
        actual_total_cost     = (f["land_price_per_m2"] + actual_const_cost) * f["total_area_m2"]
        actual_financing_cost = (actual_total_cost * LOAN_RATIO
                                 * actual_rate * (actual_duration / 12))
        actual_total_inv      = actual_total_cost + actual_financing_cost

        # Social housing IS tax reduction boosts net profit
        is_bonus = 0.0
        if ptype == "social":
            is_bonus = actual_total_inv * SOCIAL_HOUSING["is_tax_reduction"] * 0.10

        actual_revenue = actual_sell_price * f["total_area_m2"] * actual_absorption + is_bonus
        actual_roi     = (actual_revenue - actual_total_inv) / max(actual_total_inv, 1) * 100

        # Actual TTP: construction + selling phase
        demand_factor = f["market_demand_score"] / 10.0
        monthly_sell  = max(0.5, f["num_units"] * actual_absorption * demand_factor / 8)
        sell_phase    = f["num_units"] / monthly_sell
        actual_ttp    = int(np.clip(actual_duration * 0.70 + sell_phase, 12, 84))

        # Store actual outcomes (these become targets)
        f["actual_roi_pct"]        = round(float(actual_roi), 2)
        f["actual_ttp_months"]     = actual_ttp
        f["actual_total_inv"]      = round(float(actual_total_inv), 0)
        f["actual_revenue"]        = round(float(actual_revenue), 0)
        f["actual_sell_price_m2"]  = round(float(actual_sell_price), 2)
        f["actual_absorption"]     = round(float(actual_absorption), 3)

        # Hidden variables (saved for analysis, NOT used as features)
        f["_hidden_cycle"]         = cycle_name
        f["_hidden_cost_overrun"]  = round(float(cost_overrun * cost_pressure), 3)
        f["_hidden_delay_factor"]  = round(float(delay_factor), 3)
        f["_hidden_competition"]   = round(float(competition), 3)
        f["_hidden_sentiment"]     = round(float(sentiment), 3)
        f["_hidden_rate_drift"]    = round(float(rate_drift), 4)

        return f

    # ──────────────────────────────────────────────────────────────────────
    # Assign risk and recommendation based on actual outcomes
    # ──────────────────────────────────────────────────────────────────────

    def _assign_risk_and_recommendation(self, df: pd.DataFrame) -> None:
        """
        Risk and recommendation are derived from ACTUAL outcomes.
        The model learns to predict these from observable features.
        """
        # ── Risk level: based on actual ROI and multiple factors ──
        risk_scores = pd.Series(0.0, index=df.index)

        # ROI component (higher ROI = lower risk)
        risk_scores += (1 - df["actual_roi_pct"].clip(-50, 60).add(50).div(110)) * 0.30

        # Demand component
        risk_scores += (1 - df["market_demand_score"] / 10) * 0.20

        # Financing rate component
        risk_scores += df["financing_rate"].sub(0.04).div(0.06).clip(0, 1) * 0.15

        # Velocity component
        risk_scores += (1 - df["sales_velocity_score"] / 10) * 0.15

        # Safety margin component
        cost_m2 = df["land_price_per_m2"] + df["construction_cost_per_m2"]
        margin_ratio = df["expected_selling_price_per_m2"] / cost_m2.clip(lower=1)
        risk_scores += (1.5 - margin_ratio).clip(lower=0).div(1.5) * 0.10

        # Duration component
        risk_scores += df["project_duration_months"].div(60).clip(0, 1) * 0.10

        df["risk_level"] = pd.cut(
            risk_scores,
            bins=[-1, 0.33, 0.58, 2.0],
            labels=["Low", "Medium", "High"],
        )

        # ── Recommendation: based on actual outcomes ──────────────
        conditions = [
            (df["actual_roi_pct"] >= 18) & (df["risk_level"].isin(["Low"])) & (df["actual_ttp_months"] <= 48),
            (df["actual_roi_pct"] >= 12) & (df["risk_level"].isin(["Low", "Medium"])) & (df["actual_ttp_months"] <= 54),
            (df["actual_roi_pct"] >= 0) & (df["risk_level"].isin(["Low", "Medium"])) & (df["actual_ttp_months"] <= 60),
            (df["actual_roi_pct"] >= -5) & (df["risk_level"].isin(["Low"])) & (df["actual_ttp_months"] <= 54),
        ]
        choices = ["Pursue", "Pursue", "Adjust", "Adjust"]
        df["recommendation"] = np.select(conditions, choices, default="Reject")

    # ──────────────────────────────────────────────────────────────────────

    def _print_stats(self, df: pd.DataFrame) -> None:
        print("\n[Lifecycle Simulator] Generation complete.")
        print(f"  Samples: {len(df)}")
        print(f"  Actual ROI:  mean={df['actual_roi_pct'].mean():.1f}%, "
              f"std={df['actual_roi_pct'].std():.1f}%, "
              f"range=[{df['actual_roi_pct'].min():.1f}%, {df['actual_roi_pct'].max():.1f}%]")
        print(f"  Projected ROI gap: mean={( df['actual_roi_pct'] - df['projected_roi_pct'] ).mean():.1f}%")
        for col in ["recommendation", "risk_level"]:
            counts = df[col].value_counts()
            pcts   = df[col].value_counts(normalize=True)
            print(f"  {col}:")
            for label in counts.index:
                print(f"    {label}: {counts[label]} ({pcts[label]:.1%})")
        print(f"  Hidden cycle distribution: {df['_hidden_cycle'].value_counts().to_dict()}")


if __name__ == "__main__":
    gen = SyntheticDataGenerator()
    df  = gen.generate(n_samples=8000, seed=42)
    out = Path(__file__).parent.parent.parent / "data" / "raw" / "training.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"\nSaved {len(df)} samples to {out}")
