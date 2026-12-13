"""BER prediction API (PROJECT_BRIEF.md T5.1).

Run: uv run uvicorn api.main:app --port 8000   (models from $BER_MODEL_DIR or ./models)
"""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from api.schemas import (
    FIELDS,
    Health,
    IntervalOut,
    ModelOut,
    PredictRequest,
    PredictResponse,
    UpgradeOut,
    WhatIfResponse,
)
from ber.serving import InputError, ModelBundle
from ber.whatif import TYPE_GROUPS, era_of, lookup

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = ROOT / "models"
UI_DIR = ROOT / "app"
MAX_BODY_BYTES = 16_384  # a home is a few hundred bytes of JSON
WEAK_COVERAGE = 0.88  # below this, the response warns that intervals are too narrow
CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
    "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
)


def _notes(tier: str, fossil_free: bool | None, cov_type: float | None, dtype: str) -> list[str]:
    notes = [
        "This is a statistical estimate from similar homes in the SEAI register, "
        "not a BER certificate. Only a registered BER assessor can issue a BER.",
    ]
    if tier == "T0":
        notes.append(
            "A0 also needs no fossil fuel burned on site. Tell us your heating fuels "
            "(homeowner details) so A0 can be checked; until then A0 is counted as A."
        )
    elif fossil_free is False:
        notes.append("A0 is ruled out because a main heating fuel is a fossil fuel.")
    if cov_type is not None and cov_type < WEAK_COVERAGE:
        notes.append(
            f"For {dtype.lower()}s, past 90% ranges held only {cov_type:.0%} of the time, "
            "so treat the range as too narrow."
        )
    return notes


def create_app(model_dir: Path | None = None) -> FastAPI:
    directory = model_dir or Path(os.environ.get("BER_MODEL_DIR", str(DEFAULT_MODEL_DIR)))

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.bundle = ModelBundle.load(directory)  # fail fast if models are missing
        table = directory / "whatif.json"  # optional: the API works without it
        app.state.whatif = json.loads(table.read_text(encoding="utf-8")) if table.exists() else None
        yield

    app = FastAPI(
        title="BER estimate API",
        version="0.1.0",
        description="Estimate an Irish home's BER on the new A0-G scale, with honest ranges.",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def security_headers(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        declared = request.headers.get("content-length")
        if declared is not None and (not declared.isdigit() or int(declared) > MAX_BODY_BYTES):
            response: Response = JSONResponse({"detail": "request body too large"}, 413)
        else:
            response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Frame-Options"] = "DENY"
        if not request.url.path.startswith(("/docs", "/redoc")):  # Swagger loads from a CDN
            response.headers["Content-Security-Policy"] = CSP
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        # Leave out the offending input: it may not be JSON-safe (NaN) and need not be echoed.
        errors = [
            {"loc": list(e.get("loc", ())), "msg": e.get("msg", ""), "type": e.get("type", "")}
            for e in exc.errors()
        ]
        return JSONResponse({"detail": errors}, status_code=422)

    def bundle(request: Request) -> ModelBundle:
        b: ModelBundle = request.app.state.bundle
        return b

    @app.get("/health", response_model=Health)
    def health(request: Request) -> Health:
        b = bundle(request)
        return Health(
            status="ok",
            tiers=list(b.tiers),
            versions={t: b.info(t).git_sha for t in b.tiers},
        )

    @app.get("/options")
    def options(request: Request) -> dict[str, Any]:
        """Allowed values and ranges per tier, in API field names (feeds the UI)."""
        b = bundle(request)
        out: dict[str, Any] = {}
        for tier in b.tiers:
            o = b.options(tier)
            names = {col: name for name, col in FIELDS[tier].items()}
            tier_out: dict[str, Any] = {names[c]: v for c, v in o.categories.items() if c in names}
            tier_out["ranges"] = {
                names[c]: list(v) for c, v in o.numeric_ranges.items() if c in names
            }
            out[tier] = tier_out
        return out

    @app.post("/predict", response_model=PredictResponse)
    def predict(home: PredictRequest, request: Request) -> PredictResponse:
        b = bundle(request)
        try:
            p = b.predict(home.tier, home.to_columns())
        except InputError as e:
            # Report the API field name, not the dataset column.
            msg = str(e)
            for name, col in FIELDS[home.tier].items():
                msg = msg.replace(col, name)
            raise HTTPException(status_code=422, detail=msg) from e
        info = b.info(home.tier, home.dwelling_type)
        return PredictResponse(
            tier=home.tier,
            rating_kwh_m2_yr=round(p.rating, 1),
            band=p.band,
            band_of_estimate=p.band_of_estimate,
            band_probabilities={k: round(v, 4) for k, v in p.band_probabilities.items()},
            intervals=[
                IntervalOut(level=i.level, low=round(i.low, 1), high=round(i.high, 1))
                for i in p.intervals
            ],
            a0_checked=p.fossil_free is not None,
            notes=_notes(home.tier, p.fossil_free, info.coverage_90_for_type, home.dwelling_type),
            model=ModelOut(
                tier=info.tier,
                test_mae=round(info.test_mae, 1),
                recent_mae=None if info.recent_mae is None else round(info.recent_mae, 1),
                recent_coverage_90=info.recent_coverage_90,
                recent_month=info.recent_month,
                coverage_90_for_dwelling_type=info.coverage_90_for_type,
                train_through=info.train_through,
                calibration_window=info.calibration_window,
                git_sha=info.git_sha,
                data_hash=info.data_hash,
            ),
        )

    @app.get("/whatif", response_model=WhatIfResponse)
    def whatif(
        request: Request,
        dwelling_type: str = Query(max_length=64),
        year_built: int = Query(ge=1700, le=2100),
    ) -> WhatIfResponse:
        """Typical model-estimated change from common upgrades for homes of this type and
        era (Phase 4, D-023, D-024). Associational, not causal."""
        table: dict[str, Any] | None = request.app.state.whatif
        if table is None:
            raise HTTPException(status_code=404, detail="what-if table not available")
        if dwelling_type not in TYPE_GROUPS:
            raise HTTPException(
                status_code=422, detail=f"dwelling_type: {dwelling_type!r} is not known"
            )
        labels: dict[str, str] = table["scenarios"]
        cells = lookup(table, dwelling_type, year_built)
        return WhatIfResponse(
            disclaimer=table["disclaimer"],
            basis=table["basis"],
            type_group=TYPE_GROUPS[dwelling_type],
            era=era_of(year_built),
            upgrades=[
                UpgradeOut(
                    scenario=c["scenario"],
                    label=labels.get(c["scenario"], c["scenario"]),
                    homes=c["n"],
                    median_change=c["median_change"],
                    p10_change=c["p10_change"],
                    p90_change=c["p90_change"],
                    share_reaching_b2=c["share_reaching_b2"],
                    thin_support=c["thin_support"],
                )
                for c in cells
            ],
        )

    app.mount("/", StaticFiles(directory=UI_DIR, html=True), name="ui")
    return app


app = create_app()
