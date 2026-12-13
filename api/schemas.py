"""Request and response schemas for the BER API (PROJECT_BRIEF.md T5.1).

Field names are plain English; `T0_FIELDS` and `T1_FIELDS` map them to dataset columns.
Static bounds here catch nonsense early; the model bundle then checks categories and the
training ranges, so the model is never asked to extrapolate.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Text = Annotated[str, Field(min_length=1, max_length=64)]

T0_FIELDS = {
    "county": "countyname",
    "dwelling_type": "dwellingtypedescr",
    "year_built": "year_of_construction",
    "rating_type": "typeofrating",
    "floor_area_m2": "groundfloorarea(sq_m)",
    "storeys": "nostoreys",
}
T1_FIELDS = {
    **T0_FIELDS,
    "main_space_heating_fuel": "mainspaceheatingfuel",
    "main_water_heating_fuel": "mainwaterheatingfuel",
    "chimneys": "noofchimneys",
    "open_flues": "noofopenflues",
    "ventilation": "ventilationmethod",
    "structure_type": "structuretype",
    "underfloor_heating": "undergroundheating",
    "solar_hot_water": "solarhotwaterheating",
    "pv_panels": "firstsolarpvnopanels",
    "pv_battery": "issolarpvbatterypresent",
}
FIELDS = {"T0": T0_FIELDS, "T1": T1_FIELDS}


def _yes_no(v: bool) -> str:
    return "YES" if v else "NO"


class HomeT0(BaseModel):
    """Public facts, as on a property listing ("tell us 5 things about your home")."""

    model_config = ConfigDict(extra="forbid")

    tier: Literal["T0"] = "T0"
    county: Text = Field(description="County or Dublin postal district, e.g. 'Co. Cork'")
    dwelling_type: Text = Field(description="e.g. 'Semi-detached house'")
    year_built: int = Field(ge=1700, le=2100)
    floor_area_m2: float = Field(gt=0, le=2000)
    storeys: int = Field(ge=0, le=20)
    rating_type: Literal["Existing", "Final"] = Field(
        "Existing", description="'Final' for a new build, otherwise 'Existing'"
    )

    def to_columns(self) -> dict[str, Any]:
        return {col: getattr(self, name) for name, col in T0_FIELDS.items()}


class HomeT1(HomeT0):
    """Public facts plus what a homeowner knows."""

    tier: Literal["T1"] = "T1"  # type: ignore[assignment]
    main_space_heating_fuel: Text
    main_water_heating_fuel: Text
    chimneys: int = Field(ge=0, le=30)
    open_flues: int = Field(ge=0, le=30)
    ventilation: Text = Field(description="e.g. 'Natural vent.'")
    structure_type: Text = Field("Please select", description="'Please select' = don't know")
    underfloor_heating: bool
    solar_hot_water: bool
    pv_panels: int = Field(0, ge=0, le=1000, description="number of solar PV panels; 0 = none")
    pv_battery: bool = False

    def to_columns(self) -> dict[str, Any]:
        out = super().to_columns()
        out.update(
            {
                "mainspaceheatingfuel": self.main_space_heating_fuel,
                "mainwaterheatingfuel": self.main_water_heating_fuel,
                "noofchimneys": float(self.chimneys),
                "noofopenflues": float(self.open_flues),
                "ventilationmethod": self.ventilation,
                "structuretype": self.structure_type,
                "undergroundheating": _yes_no(self.underfloor_heating),
                "solarhotwaterheating": _yes_no(self.solar_hot_water),
                # The register leaves the panel count empty when there are none.
                "firstsolarpvnopanels": float(self.pv_panels) if self.pv_panels else None,
                "issolarpvbatterypresent": int(self.pv_battery),
            }
        )
        return out


PredictRequest = Annotated[HomeT0 | HomeT1, Field(discriminator="tier")]


class IntervalOut(BaseModel):
    level: float
    low: float
    high: float


class ModelOut(BaseModel):
    tier: str
    test_mae: float = Field(description="mean absolute error on 2025-26 test certificates")
    recent_mae: float | None = Field(
        description="mean absolute error of the served estimate on the latest new-scale month"
    )
    recent_coverage_90: float | None = Field(
        description="share of that month's ratings inside the 90% range"
    )
    recent_month: str | None
    coverage_90_for_dwelling_type: float | None = Field(
        description="the same share for this dwelling type, where at least 200 were rated"
    )
    train_through: str
    calibration_window: dict[str, Any]
    git_sha: str
    data_hash: str


class PredictResponse(BaseModel):
    tier: Literal["T0", "T1"]
    rating_kwh_m2_yr: float
    units: Literal["kWh/m2/yr"] = "kWh/m2/yr"
    band: str = Field(description="most likely band on the new A0-G scale")
    band_of_estimate: str = Field(description="band of the point estimate")
    band_probabilities: dict[str, float]
    intervals: list[IntervalOut]
    a0_checked: bool = Field(description="whether fuels were known, so A0 could be assessed")
    notes: list[str]
    model: ModelOut


class Health(BaseModel):
    status: Literal["ok"]
    tiers: list[str]
    versions: dict[str, str]


class UpgradeOut(BaseModel):
    scenario: str
    label: str
    homes: int = Field(description="eligible 2025-26 certificates of this type and era")
    median_change: float = Field(description="kWh/m2/yr; negative is better")
    p10_change: float = Field(description="10th percentile across homes, not one home's range")
    p90_change: float
    share_reaching_b2: float = Field(description="share of homes at or below 125 kWh/m2/yr after")
    thin_support: bool = Field(description="few training homes were in the upgraded state")


class WhatIfResponse(BaseModel):
    disclaimer: str
    basis: str
    type_group: str
    era: str
    upgrades: list[UpgradeOut]
