"""API contract (PROJECT_BRIEF.md T5.1): /health, /options, /predict and the UI page."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from api.main import create_app

T0_BODY: dict[str, Any] = {
    "tier": "T0",
    "county": "Co. Cork",
    "dwelling_type": "Semi-detached house",
    "year_built": 1975,
    "floor_area_m2": 110,
    "storeys": 2,
}
T1_BODY: dict[str, Any] = {
    **T0_BODY,
    "tier": "T1",
    "main_space_heating_fuel": "Electricity",
    "main_water_heating_fuel": "Electricity",
    "chimneys": 0,
    "open_flues": 0,
    "ventilation": "Natural vent.",
    "underfloor_heating": False,
    "solar_hot_water": False,
}


@pytest.fixture(scope="module")
def client(bundle_dir: Path) -> Iterator[TestClient]:
    with TestClient(create_app(model_dir=bundle_dir)) as c:
        yield c


def test_health(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["tiers"] == ["T0", "T1"]


def test_predict_t0(client: TestClient) -> None:
    r = client.post("/predict", json=T0_BODY)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["tier"] == "T0"
    assert body["units"] == "kWh/m2/yr"
    assert body["band"] in body["band_probabilities"]
    assert list(body["band_probabilities"]) == ["A0", "A", "B", "C", "D", "E", "F", "G"]
    assert [i["level"] for i in body["intervals"]] == [0.8, 0.9]
    assert body["a0_checked"] is False
    assert body["model"]["test_mae"] == 50.0
    assert body["model"]["recent_mae"] == 40.0
    assert body["model"]["recent_month"] == "2026-09"
    assert any("A0" in n for n in body["notes"])


def test_predict_t1(client: TestClient) -> None:
    r = client.post("/predict", json=T1_BODY)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["tier"] == "T1"
    assert body["a0_checked"] is True


def test_t1_defaults_for_optional_fields(client: TestClient) -> None:
    r = client.post("/predict", json={**T1_BODY, "pv_panels": 0, "pv_battery": False})
    same = client.post("/predict", json=T1_BODY)
    assert r.json()["rating_kwh_m2_yr"] == same.json()["rating_kwh_m2_yr"]


def test_coverage_warning_for_weak_dwelling_type(client: TestClient) -> None:
    r = client.post("/predict", json={**T0_BODY, "dwelling_type": "Top-floor apartment"})
    body = r.json()
    assert body["model"]["coverage_90_for_dwelling_type"] == pytest.approx(0.86)
    assert any("86%" in n for n in body["notes"])


@pytest.mark.parametrize(
    ("change", "field"),
    [
        ({"county": "Atlantis"}, "county"),
        ({"floor_area_m2": -5}, "floor_area_m2"),
        ({"floor_area_m2": 4000}, "floor_area_m2"),
        ({"year_built": 1066}, "year_built"),
        ({"storeys": "two"}, "storeys"),
        ({"tier": "T2"}, "tier"),
        ({"surprise": 1}, "surprise"),
        ({"county": "x" * 500}, "county"),
    ],
)
def test_bad_input_is_422(client: TestClient, change: dict[str, Any], field: str) -> None:
    r = client.post("/predict", json={**T0_BODY, **change})
    assert r.status_code == 422
    assert field in r.text


def test_missing_field_is_422(client: TestClient) -> None:
    body = dict(T0_BODY)
    del body["county"]
    assert client.post("/predict", json=body).status_code == 422


def test_t1_needs_fuels(client: TestClient) -> None:
    body = dict(T1_BODY)
    del body["main_space_heating_fuel"]
    assert client.post("/predict", json=body).status_code == 422


def test_options(client: TestClient) -> None:
    r = client.get("/options")
    assert r.status_code == 200
    body = r.json()
    assert "Co. Cork" in body["T0"]["county"]
    assert "Electricity" in body["T1"]["main_space_heating_fuel"]
    assert body["T0"]["ranges"]["floor_area_m2"][0] < 110


def test_ui_page_is_served(client: TestClient) -> None:
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert "Tell us 5 things" in r.text


def test_security_headers(client: TestClient) -> None:
    r = client.get("/")
    assert r.headers["x-content-type-options"] == "nosniff"
    assert "default-src 'self'" in r.headers["content-security-policy"]


def test_nan_is_rejected(client: TestClient) -> None:
    raw = '{"tier":"T0","county":"Co. Cork","dwelling_type":"Semi-detached house",'
    raw += '"year_built":1975,"floor_area_m2":NaN,"storeys":2}'
    r = client.post("/predict", content=raw, headers={"Content-Type": "application/json"})
    assert r.status_code == 422


def test_oversized_body_is_413(client: TestClient) -> None:
    r = client.post("/predict", json={**T0_BODY, "padding": "x" * 20_000})
    assert r.status_code == 413


def test_whatif_returns_upgrades_for_the_home(client: TestClient) -> None:
    r = client.get("/whatif", params={"dwelling_type": "End of terrace house", "year_built": 1980})
    assert r.status_code == 200
    body = r.json()
    assert "not causal" in body["disclaimer"]
    assert body["type_group"] == "Semi-d / end terrace"
    assert body["era"] == "1971-1990"
    got = {u["scenario"]: u for u in body["upgrades"]}
    assert got["wall"]["label"] == "Wall insulation"
    assert got["wall"]["median_change"] == -40.0
    assert got["heat_pump"]["thin_support"] is True


def test_whatif_with_no_matching_cells_is_empty(client: TestClient) -> None:
    r = client.get("/whatif", params={"dwelling_type": "Detached house", "year_built": 1850})
    assert r.status_code == 200
    assert r.json()["upgrades"] == []


@pytest.mark.parametrize(
    "params",
    [
        {"dwelling_type": "Castle", "year_built": 1980},
        {"dwelling_type": "Detached house", "year_built": 1200},
        {"dwelling_type": "Detached house"},
    ],
)
def test_whatif_bad_input_is_422(client: TestClient, params: dict[str, Any]) -> None:
    assert client.get("/whatif", params=params).status_code == 422


def test_whatif_absent_table_is_404(tmp_path: Path) -> None:
    from serving_fixtures import write_bundle

    d = write_bundle(tmp_path / "m", whatif=False)
    with TestClient(create_app(model_dir=d)) as c:
        assert c.get("/health").status_code == 200
        r = c.get("/whatif", params={"dwelling_type": "Detached house", "year_built": 1980})
        assert r.status_code == 404
