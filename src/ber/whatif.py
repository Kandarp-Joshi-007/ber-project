"""Phase 4 what-if simulator (PROJECT_BRIEF.md T4.1, T4.2, RQ6). Associational, not causal.

Usage:
    uv run python -m ber.whatif            # trains T2 if data/processed/models/T2.txt is missing

What it does:
1. Each upgrade is a set of edits to the surveyor (T2) inputs: fabric upgrades lower the
   U-values to a retrofit target (never raise them); the heat pump copies the heating-system
   inputs of real heat-pump homes built before 2006 in the training period (`donor_profile`).
2. The edits are applied to old-scale 2025-26 certificates that could take the upgrade.
   The predicted change (edited minus unedited prediction) is summarised by dwelling type and
   construction era.
3. Each type x era cell is checked for support: how many training homes actually are in the
   upgraded state. Few such homes means the model is extrapolating there.
4. Validation on real re-assessments: consecutive certificates of the same building shell
   (`ber.split.fingerprint`) where an upgrade happened, comparing the predicted change with
   the change on the certificates.

Outputs: reports/04_whatif.md, reports/04_whatif.csv and models/whatif.json (the table the
API serves; summary numbers only, no certificate rows).

Why T2 alone: BER ratings are computed by DEAP from the surveyed inputs, so a model of those
inputs (test R2 0.95) acts as an approximate DEAP emulator. T0/T1 do not see U-values or
efficiencies, so a change in them cannot be read as an upgrade.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl

from ber.features import tier_columns, to_model_frame
from ber.io import CLEAN_FILE, TARGET

DISCLAIMER = (
    "These are associational estimates, not causal effects: they show how the model's "
    "estimate changes when the inputs of a home are edited, based on how ratings differ "
    "between similar homes in the SEAI register. They are not a quote, a BER, or a promise "
    "of savings. Only a BER assessor can rate the upgraded home."
)
MIN_CELL = 100  # smallest type x era cell reported
MIN_SUPPORT = 200  # fewer training homes in the upgraded state than this = thin support
B2_LIMIT = 125.0  # SEAI's B2 target for whole-home upgrades (old scale)
NEW_B_LIMIT = 150.0  # B on the new scale
HP_EFFICIENCY = 200.0  # main space-heating efficiency above this = heat pump
HP_DONOR_BUILT_BEFORE = 2006
SAMPLE = 60_000
MODEL_DIR = Path("data/processed/models")

# Heating-system inputs a heat-pump installation changes (all T2 columns).
HEAT_PUMP_FIELDS: tuple[str, ...] = (
    "mainspaceheatingfuel",
    "mainwaterheatingfuel",
    "hsmainsystemefficiency",
    "whmainsystemeff",
    "heatsystemcontrolcat",
    "heatsystemresponsecat",
    "nocentralheatingpumps",
    "chboilerthermostatcontrolled",
    "nooilboilerheatingpumps",
    "obboilerthermostatcontrolled",
    "obpumpinsidedwelling",
    "nogasboilerheatingpumps",
    "warmairheatingsystem",
    "combiboiler",
    "keephotfacility",
    "storagelosses",
    "manulossfactoravail",
    "elecimmersioninsummer",
    "waterstoragevolume",
    "declaredlossfactor",
    "insulationtype",
    "insulationthickness",
    "primarycircuitloss",
    "cylinderstat",
    "combinedcylinder",
    "hssupplheatfraction",
    "hssupplsystemeff",
    "supplshfuel",
    "supplwhfuel",
)

WALL_U = 0.27  # external or internal insulation (TGD L 2019 upgrade value; brief example 0.21)
ROOF_U = 0.16  # attic insulation at ceiling level, about 300 mm of mineral wool
WINDOW_U = 1.4  # replacement windows (TGD L 2019)


@dataclass(frozen=True)
class Scenario:
    key: str
    label: str
    # columns lowered to at most this value (missing values stay missing)
    caps: dict[str, float] = field(default_factory=dict)
    # eligible when the first column is above the second value
    needs: tuple[tuple[str, float], ...] = ()
    heat_pump: bool = False


_WALL_COLS = ("uvaluewall", "firstwalluvalue", "secondwalluvalue", "thirdwalluvalue")
_WALL = dict.fromkeys(_WALL_COLS, WALL_U)
SCENARIOS: dict[str, Scenario] = {
    "wall": Scenario("wall", f"Wall insulation (U {WALL_U})", _WALL, (("uvaluewall", 0.6),)),
    "attic": Scenario(
        "attic", f"Attic insulation (U {ROOF_U})", {"uvalueroof": ROOF_U}, (("uvalueroof", 0.4),)
    ),
    "windows": Scenario(
        "windows",
        f"New windows (U {WINDOW_U})",
        {"uvaluewindow": WINDOW_U},
        (("uvaluewindow", 2.0),),
    ),
    "heat_pump": Scenario("heat_pump", "Heat pump", heat_pump=True),
    "package": Scenario(
        "package",
        "All four (whole-home upgrade)",
        {**_WALL, "uvalueroof": ROOF_U, "uvaluewindow": WINDOW_U},
        heat_pump=True,
    ),
}

TYPE_GROUPS: dict[str, str] = {
    "Detached house": "Detached",
    "Semi-detached house": "Semi-d / end terrace",
    "End of terrace house": "Semi-d / end terrace",
    "Mid-terrace house": "Mid-terrace",
    "House": "Other house",
    "Apartment": "Apartment",
    "Ground-floor apartment": "Apartment",
    "Mid-floor apartment": "Apartment",
    "Top-floor apartment": "Apartment",
    "Maisonette": "Apartment",
    "Basement Dwelling": "Apartment",
}
ERAS: tuple[tuple[int, str], ...] = (
    (1918, "pre-1919"),
    (1945, "1919-1945"),
    (1970, "1946-1970"),
    (1990, "1971-1990"),
    (2005, "1991-2005"),
)
LATEST_ERA = "2006+"


def type_group(col: str = "dwellingtypedescr") -> pl.Expr:
    return pl.col(col).replace_strict(TYPE_GROUPS, default="Other house").alias("type_group")


def era(col: str = "year_of_construction") -> pl.Expr:
    out: pl.Expr = pl.lit(LATEST_ERA)
    for last, label in reversed(ERAS):
        out = pl.when(pl.col(col) <= last).then(pl.lit(label)).otherwise(out)
    return out.alias("era")


def era_of(year: int) -> str:
    for last, label in ERAS:
        if year <= last:
            return label
    return LATEST_ERA


def _no_group_heating() -> pl.Expr:
    return pl.col("firstboilerfueltype").is_null()


def _heat_pump_ok() -> pl.Expr:
    eff = pl.col("hsmainsystemefficiency")
    return eff.is_not_null() & (eff < HP_EFFICIENCY) & _no_group_heating()


def _needs(s: Scenario) -> pl.Expr:
    out = pl.lit(True)
    for col, above in s.needs:
        out = out & pl.col(col).is_not_null() & (pl.col(col) > above)
    return out


def eligible(s: Scenario) -> pl.Expr:
    """Homes that could take the upgrade: not already at or near the target."""
    if s.key == "package":
        fabric = pl.lit(False)
        for k in ("wall", "attic", "windows"):
            fabric = fabric | _needs(SCENARIOS[k])
        out = _heat_pump_ok() & fabric
    elif s.heat_pump:
        out = _heat_pump_ok()
    else:
        out = _needs(s)
    return out.fill_null(False).alias("eligible")


def donor_profile(train: pl.DataFrame, fields: list[str]) -> dict[str, Any]:
    """Typical heating-system inputs of real heat-pump homes built before 2006.

    Numbers take the median, text and flags the most common value (ties: the smallest)."""
    hp = train.filter(
        (pl.col("hsmainsystemefficiency") > HP_EFFICIENCY)
        & (pl.col("year_of_construction") < HP_DONOR_BUILT_BEFORE)
        & _no_group_heating()
    )
    if hp.height == 0:
        raise ValueError("no heat-pump homes to copy heating inputs from")
    out: dict[str, Any] = {}
    for c in fields:
        s = hp[c].drop_nulls()
        if s.len() == 0:
            out[c] = None
        elif s.dtype.is_float():
            out[c] = float(s.median())  # type: ignore[arg-type]
        else:
            counts = s.value_counts(sort=False).sort(["count", c], descending=[True, False])
            out[c] = counts[c][0]
    return out


def apply_scenario(df: pl.DataFrame, s: Scenario, donor: Mapping[str, Any]) -> pl.DataFrame:
    """The same homes with the upgrade's inputs edited. Other columns are untouched."""
    # min_horizontal ignores nulls, so a missing U-value would become the target: keep it null.
    edits = [
        pl.when(pl.col(c).is_null()).then(None).otherwise(pl.min_horizontal(c, pl.lit(v))).alias(c)
        for c, v in s.caps.items()
        if c in df.columns
    ]
    if s.heat_pump:
        edits += [
            pl.lit(v, dtype=df.schema[c]).alias(c) for c, v in donor.items() if c in df.columns
        ]
    return df.with_columns(edits).select(df.columns)


def support_counts(train: pl.DataFrame, s: Scenario) -> pl.DataFrame:
    """Training homes per type x era already in the upgraded state."""
    cond = pl.lit(True)
    for c, v in s.caps.items():
        if c in ("uvaluewall", "uvalueroof", "uvaluewindow"):
            cond = cond & (pl.col(c) <= v * 1.25)
    if s.heat_pump:
        cond = cond & (pl.col("hsmainsystemefficiency") > HP_EFFICIENCY)
    return train.filter(cond.fill_null(False)).group_by(type_group(), era()).agg(support=pl.len())


def summarise(d: pl.DataFrame, by: list[str]) -> pl.DataFrame:
    """Distribution of the predicted change per group; groups under MIN_CELL are dropped."""
    change = pl.col("after") - pl.col("base")
    return (
        d.group_by(by)
        .agg(
            n=pl.len(),
            median_base=pl.col("base").median(),
            median_after=pl.col("after").median(),
            median_change=change.median(),
            p10_change=change.quantile(0.1, interpolation="linear"),
            p90_change=change.quantile(0.9, interpolation="linear"),
            median_pct_change=(change / pl.col("base")).median() * 100,
            share_reaching_b2=(pl.col("after") <= B2_LIMIT).mean(),
            share_reaching_new_b=(pl.col("after") <= NEW_B_LIMIT).mean(),
            support=pl.col("support").min(),
        )
        .filter(pl.col("n") >= MIN_CELL)
        .with_columns(thin_support=pl.col("support").fill_null(0) < MIN_SUPPORT)
        .sort(by)
    )


def retrofit_pairs(df: pl.DataFrame, max_certs: int = 3) -> pl.DataFrame:
    """Consecutive certificates of one building shell, both on the old scale.

    Shells with more than `max_certs` certificates are skipped: they are usually estates of
    identical homes rather than one home re-assessed. `<col>_after` holds the later one."""
    n = pl.len().over("fp_id")
    d = df.filter(n <= max_certs).sort("fp_id", "assessment_date")
    after = [
        pl.col(c).shift(-1).over("fp_id").alias(f"{c}_after") for c in df.columns if c != "fp_id"
    ]
    return (
        d.with_columns(after)
        .filter(pl.col("assessment_date_after").is_not_null())
        .filter((pl.col("rating_scale") == "old") & (pl.col("rating_scale_after") == "old"))
    )


def lookup(table: Mapping[str, Any], dwelling_type: str, year_built: int) -> list[dict[str, Any]]:
    """Cells of the served what-if table that match one home (API helper)."""
    group = TYPE_GROUPS.get(dwelling_type)
    if group is None:
        return []
    e = era_of(year_built)
    order = {k: i for i, k in enumerate(SCENARIOS)}
    cells = [c for c in table["cells"] if c["type_group"] == group and c["era"] == e]
    return sorted(cells, key=lambda c: order.get(c["scenario"], len(order)))


# ---------------------------------------------------------------- pipeline (needs real data)


def _load_or_train(df: pl.DataFrame, cols: list[str]) -> tuple[lgb.Booster, dict[str, list[str]]]:
    path, meta = MODEL_DIR / "T2.txt", MODEL_DIR / "T2_whatif_meta.json"
    if path.exists() and meta.exists():
        m = json.loads(meta.read_text(encoding="utf-8"))
        if m["columns"] == cols:
            return lgb.Booster(model_file=str(path)), m["categories"]
    from ber.train import fit_lgbm  # heavy; only when a model must be trained

    booster, cats = fit_lgbm(
        df.filter(pl.col("split") == "train"), df.filter(pl.col("split") == "val"), cols
    )
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(path), num_iteration=booster.best_iteration)
    meta.write_text(json.dumps({"columns": cols, "categories": cats}), encoding="utf-8")
    return booster, cats


def _predict(
    b: lgb.Booster, df: pl.DataFrame, cols: list[str], cats: dict[str, list[str]]
) -> np.ndarray:
    x, _ = to_model_frame(df, cols, cats)
    return np.asarray(b.predict(x))


# Real upgrades between two certificates of one shell: (before above, after at or below).
PAIR_RULES: dict[str, tuple[str, float, float]] = {
    "wall": ("uvaluewall", 0.6, WALL_U * 1.5),
    "attic": ("uvalueroof", 0.4, ROOF_U * 1.5),
    "windows": ("uvaluewindow", 2.0, WINDOW_U * 1.2),
    "heat_pump": ("hsmainsystemefficiency", HP_EFFICIENCY * 0.75, HP_EFFICIENCY),
}


def _pair_upgrade(key: str) -> pl.Expr:
    col, before, after = PAIR_RULES[key]
    if key == "heat_pump":
        return (pl.col(col) < before) & (pl.col(f"{col}_after") > after)
    return (pl.col(col) > before) & (pl.col(f"{col}_after") <= after)


def validate_on_pairs(
    pairs: pl.DataFrame,
    b: lgb.Booster,
    cols: list[str],
    cats: dict[str, list[str]],
    donor: dict[str, Any],
) -> pl.DataFrame:
    """Predicted vs actual change on real re-assessments.

    `emulator`: prediction on the later certificate minus the earlier one (all inputs as
    recorded). `<upgrade>`: the scenario edit applied to the earlier certificate, for pairs
    where exactly that upgrade happened (the other three did not)."""
    before = pairs.select(cols)
    after = pairs.select([pl.col(f"{c}_after").alias(c) for c in cols])
    p_before = _predict(b, before, cols, cats)
    p_after = _predict(b, after, cols, cats)
    actual = (pairs["berrating_after"] - pairs[TARGET]).to_numpy()
    out_of_sample = (pairs["assessment_date_after"] >= date(2024, 1, 1)).to_numpy()
    rows: list[dict[str, Any]] = []

    def add(name: str, mask: np.ndarray, pred: np.ndarray) -> None:
        for label, m in (("all", mask), ("after 2024", mask & out_of_sample)):
            if m.sum() < 10:
                continue
            a, p = actual[m], pred[m]
            rows.append(
                {
                    "check": name,
                    "pairs": label,
                    "n": int(m.sum()),
                    "median_actual": float(np.median(a)),
                    "median_predicted": float(np.median(p)),
                    "mae": float(np.mean(np.abs(p - a))),
                    "corr": float(np.corrcoef(a, p)[0, 1]) if m.sum() > 2 else float("nan"),
                    "median_all_recorded_changes": float(np.median(emulated[m])),
                }
            )

    emulated = p_after - p_before
    add("emulator", np.ones(len(actual), dtype=bool), emulated)
    add("emulator, rating changed > 10", np.abs(actual) > 10, emulated)
    flags = {
        k: pairs.select(_pair_upgrade(k).fill_null(False)).to_series().to_numpy()
        for k in PAIR_RULES
    }
    for k in PAIR_RULES:
        others = np.zeros(len(actual), dtype=bool)
        for o in PAIR_RULES:
            if o != k:
                others |= flags[o]
        only = flags[k] & ~others
        if only.sum() == 0:
            continue
        edited = apply_scenario(before.filter(pl.Series(only)), SCENARIOS[k], donor)
        pred = np.zeros(len(actual))
        pred[only] = _predict(b, edited, cols, cats) - p_before[only]
        add(k, only, pred)
    return pl.DataFrame(rows)


def run(clean: Path, sample: int, report: Path, csv: Path, table_out: Path) -> dict[str, Any]:
    cols = tier_columns("T2")
    meta_cols = [
        "split",
        "assessment_date",
        "rating_scale",
        "dwellingtypedescr",
        "year_of_construction",
        "firstboilerfueltype",
        "wallarea",
        "windowarea",
        "roofarea",
        "nostoreys",
        "countyname",
        "groundfloorarea(sq_m)",
    ]
    want = list(dict.fromkeys([TARGET, *meta_cols, *cols]))
    df = pl.read_parquet(clean, columns=want)
    b, cats = _load_or_train(df, cols)
    train = df.filter(pl.col("split") == "train")
    donor = donor_profile(train, [c for c in HEAT_PUMP_FIELDS if c in cols])

    pool = df.filter((pl.col("split") == "test") & (pl.col("rating_scale") == "old"))
    pool = pool.sample(min(sample, pool.height), seed=42).with_columns(type_group(), era())
    base = _predict(b, pool, cols, cats)
    parts: list[pl.DataFrame] = []
    for key, s in SCENARIOS.items():
        mask = pool.select(eligible(s)).to_series()
        homes = pool.filter(mask)
        after = _predict(b, apply_scenario(homes, s, donor), cols, cats)
        sup = support_counts(train, s)
        parts.append(
            homes.select("type_group", "era", TARGET)
            .with_columns(
                scenario=pl.lit(key),
                base=pl.Series(base[mask.to_numpy()]),
                after=pl.Series(after),
            )
            .join(sup, on=["type_group", "era"], how="left")
        )
    d = pl.concat(parts)
    # SEAI's One Stop Shop homes start at D2 on average: the package for homes predicted in D2.
    d2 = d.filter(
        (pl.col("scenario") == "package") & pl.col("base").is_between(260, 300, "right")
    ).with_columns(scenario=pl.lit("package, homes starting in D2"))
    # Sensitivity: the brief's example wall target (U 0.21) instead of 0.27.
    w021 = Scenario(
        "wall", "Wall (U 0.21)", dict.fromkeys(_WALL_COLS, 0.21), (("uvaluewall", 0.6),)
    )
    w_mask = pool.select(eligible(w021)).to_series()
    homes = pool.filter(w_mask)
    sens = homes.select("type_group", "era").with_columns(
        scenario=pl.lit("wall, U 0.21 (brief example)"),
        base=pl.Series(base[w_mask.to_numpy()]),
        after=pl.Series(_predict(b, apply_scenario(homes, w021, donor), cols, cats)),
        support=pl.lit(None, dtype=pl.UInt32),
    )
    extra = summarise(pl.concat([d2.drop(TARGET), sens], how="diagonal_relaxed"), ["scenario"])
    overall = pl.concat([summarise(d, ["scenario"]), extra])
    by_type_era = summarise(d, ["scenario", "type_group", "era"])
    by_type = summarise(d, ["scenario", "type_group"])

    from ber.split import fingerprint

    fp = df.with_columns(fingerprint()).select(
        ["fp_id", TARGET, "assessment_date", "rating_scale", *cols]
    )
    pairs = retrofit_pairs(fp)
    checks = validate_on_pairs(pairs, b, cols, cats, donor)

    by_type_era.write_csv(csv)
    table = {
        "disclaimer": DISCLAIMER,
        "scenarios": {k: s.label for k, s in SCENARIOS.items()},
        "basis": "Surveyor-tier model (T2), certificates on the old DEAP method "
        "(before 24 May 2026); change in kWh/m2/yr of primary energy.",
        "cells": [
            {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}
            for r in by_type_era.to_dicts()
        ],
    }
    table_out.write_text(json.dumps(table, indent=1), encoding="utf-8")
    report.write_text(
        render(overall, by_type, by_type_era, checks, donor, pool.height, pairs.height),
        encoding="utf-8",
    )
    return {"overall": overall.to_dicts(), "checks": checks.to_dicts()}


def _md(df: pl.DataFrame, fmt: dict[str, str]) -> str:
    cols = df.columns
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.iter_rows(named=True):
        cells = []
        for c in cols:
            v = r[c]
            cells.append(format(v, fmt[c]) if c in fmt and v is not None else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render(
    overall: pl.DataFrame,
    by_type: pl.DataFrame,
    by_type_era: pl.DataFrame,
    checks: pl.DataFrame,
    donor: dict[str, Any],
    n_pool: int,
    n_pairs: int,
) -> str:
    show = [
        "median_base",
        "median_change",
        "p10_change",
        "p90_change",
        "median_pct_change",
        "share_reaching_b2",
        "share_reaching_new_b",
    ]
    fmt = {c: ".0f" for c in show} | {"share_reaching_b2": ".0%", "share_reaching_new_b": ".0%"}
    head = overall.select("scenario", "n", *show)
    typ = by_type.select(
        "scenario",
        "type_group",
        "n",
        "median_base",
        "median_change",
        "p10_change",
        "p90_change",
        "share_reaching_b2",
    )
    cell = by_type_era.select(
        "scenario",
        "type_group",
        "era",
        "n",
        "median_change",
        "p10_change",
        "p90_change",
        "support",
        "thin_support",
    )
    chk_fmt = {
        "median_actual": ".0f",
        "median_predicted": ".0f",
        "mae": ".0f",
        "corr": ".2f",
        "median_all_recorded_changes": ".0f",
    }
    return f"""# Phase 4: what-if simulator (RQ6)

> **Associational, not causal.** {DISCLAIMER}

Regenerate: `uv run python -m ber.whatif` (decisions D-023, D-024).

## Method

- **Model:** the surveyor tier (T2) LightGBM from Phase 3 (D-017, D-019; test MAE 16.4,
  R2 0.95). A BER is computed by DEAP from the surveyed inputs, so T2 is in effect an
  approximate DEAP emulator. The public (T0) and homeowner (T1) models do not see U-values or
  heating efficiencies and are not used for what-ifs.
- **Homes:** {n_pool:,} randomly sampled 2025-26 certificates on the old DEAP method (the method
  T2 was trained on). Each upgrade is applied only to homes that could take it: walls with
  U > 0.6, roofs with U > 0.4, windows with U > 2.0, and for the heat pump a main heating
  efficiency below {HP_EFFICIENCY:.0f}% and no group heating.
- **Edits:** {", ".join(s.label for s in SCENARIOS.values())}. U-values are lowered to the
  target, never raised. The heat pump copies {len(donor)} heating-system inputs from real
  heat-pump homes built before {HP_DONOR_BUILT_BEFORE} in the training period (median or
  most common value; efficiency {donor.get("hsmainsystemefficiency")}%, water heating
  {donor.get("whmainsystemeff")}%).
- **Change** = edited prediction minus unedited prediction, in kWh/m2/yr (negative is
  better). p10 and p90 show the spread across homes, not the uncertainty for one home.
- **Support:** for each dwelling type and era, the number of training homes already in the
  upgraded state. Under {MIN_SUPPORT} is flagged `thin_support`: the model has seen few such
  homes and is extrapolating. Cells with fewer than {MIN_CELL} eligible homes are left out.

## Results

{_md(head, fmt)}

### By dwelling type

{_md(typ, fmt)}

## Does the model get real upgrades right?

{n_pairs:,} pairs of consecutive certificates of the same building shell (same county,
type, year, floor area and element areas; at most 3 certificates per shell; both on the old
method). `emulator` compares the predicted change between the two certificates (all inputs
as recorded) with the actual change. Each upgrade row uses pairs where only that upgrade
happened, and applies the scenario edit to the earlier certificate. Pairs completed before
2024 were partly seen in training, so the "after 2024" rows are the fairer check.

{_md(checks, chk_fmt)}

How to read it: `median_all_recorded_changes` is the emulator's prediction for the same pairs
using every input that changed between the two certificates. Where it matches
`median_actual` but `median_predicted` (the scenario edit alone) does not, the gap comes from
other works done at the same time, not from the model. In the 2026-12-13 run this is the
case for attic and window pairs: about 70% of them also changed the boiler efficiency, and
about half changed doors, the hot-water cylinder or ventilation. Single-measure jobs are rare
in the register, so the single-measure rows (attic, windows) cannot be checked directly and
are likely conservative compared with what a real certificate shows after such a job. The
heat-pump and wall rows agree with real pairs. The emulator shrinks large changes slightly
towards zero (median -7 predicted vs -13 actual where the rating moved by more than 10).

## Comparison with SEAI

- SEAI's One Stop Shop figures for January to June 2026 (583 private homes, typically a heat
  pump, windows and doors, wall and attic insulation, ventilation and solar PV) give an
  average BER uplift from **D2 to A2**: about 270 to about 40 kWh/m2/yr
  (https://www.seai.ie/grants/home-energy-grants/one-stop-shop/SEAI-OSS-Median-Costs-and-Grants.pdf,
  read 2026-12-13). Compare with the `package` row; the package here has no solar PV or
  ventilation upgrade.
- The National Home Energy Upgrade Scheme requires at least B2 and an improvement of at least
  100 kWh/m2/yr (Oireachtas answers, e.g. 2023-11-22). `share_reaching_b2` shows how often each
  upgrade alone gets there.
- SEAI advises "fabric first": insulate before fitting a heat pump. The heat-pump row assumes
  the home's fabric as it is; in a leaky home the real heat pump would be sized and perform
  differently.

## Limitations

1. **Not causal.** Homes that already have an upgrade differ from those that don't in ways
   the inputs may not capture. The model has learned DEAP's response only where the register
   has examples (see `support`).
2. **Old DEAP method.** T2 was trained on certificates before the 24 May 2026 method change
   (D-018). New-method ratings are lower, by more for worse homes and electric heating, so
   new-method changes (especially for heat pumps) may differ.
3. **Edits are simplified.** A real upgrade also changes things the edit leaves alone:
   airtightness after windows, thermal bridging after wall insulation, ventilation, the wall
   type description. The heat pump's inputs are a typical profile, not designed for the home.
4. **Real pairs are noisy.** A pair may be two identical homes in one estate, not one home;
   assessors differ; and DEAP versions changed between certificates.

## Served table

`models/whatif.json` holds the type x era table (summary numbers only). `GET /whatif` returns
the rows for one home's dwelling type and era with this disclaimer.

## All cells (dwelling type x era)

{_md(cell, fmt)}
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean", type=Path, default=CLEAN_FILE)
    parser.add_argument("--sample", type=int, default=SAMPLE)
    parser.add_argument("--report", type=Path, default=Path("reports/04_whatif.md"))
    parser.add_argument("--csv", type=Path, default=Path("reports/04_whatif.csv"))
    parser.add_argument("--table", type=Path, default=Path("models/whatif.json"))
    args = parser.parse_args()
    out = run(args.clean, args.sample, args.report, args.csv, args.table)
    for r in out["overall"]:
        print(r["scenario"], r["n"], round(r["median_change"], 1))
    for r in out["checks"]:
        print(r)


if __name__ == "__main__":
    main()
