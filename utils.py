"""
AgriSmart – AI Powered Crop Profit Planner
==========================================
utils.py

Crop pricing, yield estimation, and profit calculation utilities.
Yield model is calibrated to match the feature space used during training:
  N, P, K, temperature, humidity, ph, rainfall
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
# ──────────────────────────────────────────────
# Market Prices  (INR per ton, simulated)
# ──────────────────────────────────────────────
CROP_PRICES: dict[str, float] = {
    "rice":        22_000,
    "maize":       18_000,
    "chickpea":    50_000,
    "kidneybeans": 45_000,
    "pigeonpeas":  40_000,
    "mothbeans":   38_000,
    "mungbean":    42_000,
    "blackgram":   41_000,
    "lentil":      43_000,
    "pomegranate": 60_000,
    "banana":      25_000,
    "mango":       35_000,
    "grapes":      50_000,
    "watermelon":  20_000,
    "muskmelon":   22_000,
    "apple":       55_000,
    "orange":      30_000,
    "papaya":      28_000,
    "coconut":     26_000,
    "cotton":      60_000,
    "jute":        24_000,
    "coffee":      80_000,
}

# ──────────────────────────────────────────────
# Per-crop cultivation costs  (INR per hectare)
# Reflects real differences in input intensity
# ──────────────────────────────────────────────
CULTIVATION_COSTS: dict[str, float] = {
    "rice":        18_000,
    "maize":       12_000,
    "chickpea":    14_000,
    "kidneybeans": 14_000,
    "pigeonpeas":  13_000,
    "mothbeans":   11_000,
    "mungbean":    12_000,
    "blackgram":   12_000,
    "lentil":      13_000,
    "pomegranate": 35_000,
    "banana":      30_000,
    "mango":       25_000,
    "grapes":      40_000,
    "watermelon":  20_000,
    "muskmelon":   18_000,
    "apple":       45_000,
    "orange":      28_000,
    "papaya":      22_000,
    "coconut":     20_000,
    "cotton":      22_000,
    "jute":        14_000,
    "coffee":      50_000,
}
DEFAULT_COST: float = 15_000  # fallback for unknown crops


# ──────────────────────────────────────────────
# Yield coefficients
# Derived from the same feature set the model
# was trained on so estimates stay consistent.
# ──────────────────────────────────────────────
# yield (tons/ha) ≈ base
#   + w_N   * N
#   + w_P   * P
#   + w_K   * K
#   + w_tmp * temperature
#   + w_hum * humidity
#   + w_ph  * ph_score      (bell-curve around optimal pH 6.5)
#   + w_rn  * rainfall

YIELD_COEFFICIENTS = {
    "w_N":   0.010,   # nitrogen (kg/ha)
    "w_P":   0.006,   # phosphorus
    "w_K":   0.005,   # potassium
    "w_tmp": 0.080,   # temperature (°C)
    "w_hum": 0.020,   # humidity (%)
    "w_ph":  0.300,   # pH score  (see ph_score below)
    "w_rn":  0.004,   # rainfall (mm)
    "base":  0.500,   # intercept (tons/ha)
}

# Crop-specific yield multipliers (relative productivity index)
YIELD_MULTIPLIER: dict[str, float] = {
    "rice":        1.20,
    "maize":       1.15,
    "chickpea":    0.90,
    "kidneybeans": 0.85,
    "pigeonpeas":  0.88,
    "mothbeans":   0.80,
    "mungbean":    0.85,
    "blackgram":   0.82,
    "lentil":      0.88,
    "pomegranate": 1.10,
    "banana":      1.50,
    "mango":       1.05,
    "grapes":      1.20,
    "watermelon":  1.40,
    "muskmelon":   1.30,
    "apple":       1.00,
    "orange":      1.05,
    "papaya":      1.35,
    "coconut":     0.95,
    "cotton":      0.90,
    "jute":        1.10,
    "coffee":      0.70,
}
DEFAULT_MULTIPLIER: float = 1.0


# ──────────────────────────────────────────────
# Result container
# ──────────────────────────────────────────────
@dataclass
class ProfitEstimate:
    crop:            str
    yield_tons_ha:   float
    price_per_ton:   float
    gross_revenue:   float
    cultivation_cost: float
    net_profit:      float
    roi_percent:     float

    def __str__(self) -> str:
        sign = "+" if self.net_profit >= 0 else ""
        return (
            f"Crop            : {self.crop.title()}\n"
            f"Estimated Yield : {self.yield_tons_ha:.2f} tons/ha\n"
            f"Market Price    : ₹{self.price_per_ton:,.0f}/ton\n"
            f"Gross Revenue   : ₹{self.gross_revenue:,.0f}\n"
            f"Cultivation Cost: ₹{self.cultivation_cost:,.0f}\n"
            f"Net Profit      : {sign}₹{self.net_profit:,.0f}\n"
            f"ROI             : {self.roi_percent:.1f}%"
        )


# ──────────────────────────────────────────────
# Core functions
# ──────────────────────────────────────────────
def ph_score(ph: float) -> float:
    """
    Convert soil pH to a 0-1 score using a Gaussian bell-curve
    centred on the agronomically optimal pH of 6.5 (σ = 1.2).
    """
    return float(np.exp(-0.5 * ((ph - 6.5) / 1.2) ** 2))


def estimate_yield(
    crop: str,
    N: float,
    P: float,
    K: float,
    temperature: float,
    humidity: float,
    ph: float,
    rainfall: float,
) -> float:
    """
    Estimate crop yield (tons/hectare) using all seven training features.

    Parameters mirror the model's input columns exactly:
        N, P, K, temperature, humidity, ph, rainfall
    """
    c = YIELD_COEFFICIENTS
    base_yield = (
        c["base"]
        + c["w_N"]   * N
        + c["w_P"]   * P
        + c["w_K"]   * K
        + c["w_tmp"] * temperature
        + c["w_hum"] * humidity
        + c["w_ph"]  * ph_score(ph)
        + c["w_rn"]  * rainfall
    )
    multiplier = YIELD_MULTIPLIER.get(crop.lower(), DEFAULT_MULTIPLIER)
    return max(0.0, round(base_yield * multiplier, 3))


def calculate_profit(
    crop: str,
    N: float,
    P: float,
    K: float,
    temperature: float,
    humidity: float,
    ph: float,
    rainfall: float,
    area_ha: float = 1.0,
) -> ProfitEstimate:
    """
    Calculate profit for a given crop and soil/climate inputs.

    Parameters
    ----------
    crop        : Predicted or selected crop name
    N, P, K     : Soil macro-nutrients (kg/ha)
    temperature : Mean temperature (°C)
    humidity    : Relative humidity (%)
    ph          : Soil pH
    rainfall    : Annual rainfall (mm)
    area_ha     : Farm area in hectares (default 1 ha)

    Returns
    -------
    ProfitEstimate dataclass with full breakdown
    """
    crop = crop.lower().strip()

    yield_per_ha  = estimate_yield(crop, N, P, K, temperature, humidity, ph, rainfall)
    total_yield   = yield_per_ha * area_ha

    price         = CROP_PRICES.get(crop, 20_000)
    cost_per_ha   = CULTIVATION_COSTS.get(crop, DEFAULT_COST)
    total_cost    = cost_per_ha * area_ha
    gross_revenue = total_yield * price
    net_profit    = gross_revenue - total_cost
    roi           = (net_profit / total_cost * 100) if total_cost > 0 else 0.0

    return ProfitEstimate(
        crop=crop,
        yield_tons_ha=yield_per_ha,
        price_per_ton=price,
        gross_revenue=round(gross_revenue, 2),
        cultivation_cost=round(total_cost, 2),
        net_profit=round(net_profit, 2),
        roi_percent=round(roi, 2),
    )


def compare_crops(
    candidates: list[str],
    N: float,
    P: float,
    K: float,
    temperature: float,
    humidity: float,
    ph: float,
    rainfall: float,
    area_ha: float = 1.0,
) -> list[ProfitEstimate]:
    """
    Rank a list of candidate crops by net profit for the given conditions.
    Useful when the model returns top-k predictions.
    """
    estimates = [
        calculate_profit(crop, N, P, K, temperature, humidity, ph, rainfall, area_ha)
        for crop in candidates
    ]
    return sorted(estimates, key=lambda e: e.net_profit, reverse=True)


# ──────────────────────────────────────────────
# Quick smoke-test
# ──────────────────────────────────────────────
if __name__ == "__main__":
    import numpy as np  # needed for ph_score

    sample = dict(N=90, P=42, K=43, temperature=20.8,
                  humidity=82.0, ph=6.5, rainfall=202.9)

    result = calculate_profit(crop="rice", area_ha=2.0, **sample)
    print(result)
    print()

    top = compare_crops(
        candidates=["rice", "maize", "coffee", "cotton", "banana"],
        area_ha=2.0, **sample
    )
    print("─── Crop Ranking by Net Profit ───")
    for rank, est in enumerate(top, 1):
        print(f"{rank}. {est.crop.title():15s}  ₹{est.net_profit:>10,.0f}  ROI {est.roi_percent:.1f}%")