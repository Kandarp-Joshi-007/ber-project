"""Phase 2 analysis: thresholds from labels, A0 check and re-rating (T2.1 to T2.3)."""

from __future__ import annotations

from datetime import date

import polars as pl

from ber.rerate import a0_confusion, add_bands, boundary_table, label_agreement, rerate_summary


def _df() -> pl.DataFrame:
    rows = [
        # energyrating, berrating, scale, main fuel, county, type, fp
        ("A0", 30.0, "new", "Electricity", "Co. Cork", "Final", 1),
        ("A", 35.0, "new", "Mains Gas", "Co. Cork", "Final", 2),
        ("A", 70.0, "new", "Mains Gas", "Co. Cork", "Existing", 3),
        ("B", 76.0, "new", "Mains Gas", "Co. Cork", "Existing", 4),
        ("B", 150.0, "new", "Mains Gas", "Co. Cork", "Existing", 5),
        ("C", 151.0, "new", "Mains Gas", "Dublin 8", "Existing", 6),
        ("B3", 140.0, "old", "Heating Oil", "Dublin 8", "Existing", 7),
        ("C1", 160.0, "old", "Heating Oil", "Dublin 8", "Existing", 7),
        ("G", 600.0, "unknown", "Heating Oil", "Dublin 8", "Existing", 8),
    ]
    return pl.DataFrame(
        rows,
        schema=[
            "energyrating",
            "berrating",
            "rating_scale",
            "mainspaceheatingfuel",
            "countyname",
            "typeofrating",
            "fp_id",
        ],
        orient="row",
    ).with_columns(
        mainwaterheatingfuel=pl.col("mainspaceheatingfuel"),
        hssupplheatfraction=pl.lit(0.0),
        supplshfuel=pl.lit(1.0),
        issystemapplicable=pl.lit(None, pl.Float64),
        overrideisfossilfuelusedonsite=pl.lit(None, pl.Float64),
        assessment_date=pl.Series(
            [date(2026, 6, 1)] * 6 + [date(2015, 1, 1), date(2020, 1, 1), date(2015, 1, 1)]
        ),
    )


def test_add_bands_adds_old_new_and_fossil_free() -> None:
    out = add_bands(_df())
    assert out["new_band"].to_list()[:6] == ["A0", "A", "A", "B", "B", "C"]
    assert out["old_band"][6] == "B3"


def test_boundary_table_reads_edges_from_labels() -> None:
    t = boundary_table(add_bands(_df())).filter(pl.col("boundary") == "B/C")
    r = t.row(0, named=True)
    assert r["lower_label_max"] == 150.0 and r["upper_label_min"] == 151.0
    assert r["published"] == 150 and r["misfits"] == 0


def test_label_agreement_is_perfect_on_consistent_rows() -> None:
    agr = label_agreement(add_bands(_df()))
    assert agr.filter(pl.col("scale") == "new")["agree_pct"][0] == 100.0


def test_a0_confusion_counts() -> None:
    c = a0_confusion(add_bands(_df()))
    assert c == {"tp": 1, "fp": 0, "fn": 0, "tn": 1}


def test_rerate_summary_counts_just_below_b() -> None:
    s = rerate_summary(add_bands(_df()))
    assert s["n_certificates"] == 9
    assert s["band_c"] == 2  # 151 and 160
    assert s["b2_to_b_gap"] == 2  # 140 and 150: missed B2, meet B
    assert s["n_latest_per_home"] == 8  # fp 7 appears twice


def test_render_and_county_table() -> None:
    from ber.rerate import county_table, render

    df = add_bands(_df())
    assert county_table(df).height == 2
    text = render(df)
    for heading in ("T2.1", "T2.2", "T2.3", "By county"):
        assert heading in text


def test_main_writes_report(tmp_path: object, monkeypatch: object) -> None:
    import sys
    from pathlib import Path

    from ber import rerate

    tmp = Path(str(tmp_path))
    src = tmp / "clean.parquet"
    _df().write_parquet(src)
    out = tmp / "02.md"
    monkeypatch.setattr(sys, "argv", ["rerate", f"--clean={src}", f"--out={out}"])  # type: ignore[attr-defined]
    rerate.main()
    assert "Phase 2" in out.read_text()
