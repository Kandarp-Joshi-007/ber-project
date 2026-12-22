"use strict";
// Fills the form from /options, posts to /predict, renders the answer. No dependencies.
(function () {
  const form = document.getElementById("home");
  const more = document.getElementById("more");
  const err = document.getElementById("error");
  const out = document.getElementById("result");
  let options = null;

  // Friendlier labels for a few raw register values; anything else shows as-is.
  const LABELS = {
    "Natural vent.": "Natural (no fans)",
    "Whole house extract vent.": "Whole-house extract fans",
    "Bal.whole mech.vent heat recvr": "Heat-recovery ventilation (MVHR)",
    "Please select": "Don't know",
  };
  const DEFAULTS = {
    county: "Co. Dublin", dwelling_type: "Semi-detached house",
    main_space_heating_fuel: "Mains Gas", main_water_heating_fuel: "Mains Gas",
    ventilation: "Natural vent.", structure_type: "Please select",
  };

  function fill(name, values) {
    const sel = form.elements[name];
    if (!sel || !values) return;
    sel.replaceChildren(...values.map((v) => {
      const o = document.createElement("option");
      o.value = v; o.textContent = LABELS[v] || v;
      return o;
    }));
    if (values.includes(DEFAULTS[name])) sel.value = DEFAULTS[name];
  }

  function showError(msg) { err.textContent = msg; err.hidden = false; }

  async function load() {
    const r = await fetch("options");
    if (!r.ok) throw new Error("Could not load the form options.");
    options = await r.json();
    ["county", "dwelling_type"].forEach((n) => fill(n, options.T0[n]));
    if (options.T1) {
      ["main_space_heating_fuel", "main_water_heating_fuel", "ventilation", "structure_type"]
        .forEach((n) => fill(n, options.T1[n]));
    } else {
      more.hidden = true;
    }
  }

  function num(name) { return Number(form.elements[name].value); }
  function checked(name) { return form.elements[name].checked; }

  function body() {
    const b = {
      tier: "T0",
      county: form.elements.county.value,
      dwelling_type: form.elements.dwelling_type.value,
      year_built: num("year_built"),
      floor_area_m2: num("floor_area_m2"),
      storeys: num("storeys"),
      rating_type: checked("new_build") ? "Final" : "Existing",
    };
    if (more.open && options && options.T1) {
      Object.assign(b, {
        tier: "T1",
        main_space_heating_fuel: form.elements.main_space_heating_fuel.value,
        main_water_heating_fuel: form.elements.main_water_heating_fuel.value,
        chimneys: num("chimneys"),
        open_flues: num("open_flues"),
        ventilation: form.elements.ventilation.value,
        structure_type: form.elements.structure_type.value,
        pv_panels: num("pv_panels"),
        underfloor_heating: checked("underfloor_heating"),
        solar_hot_water: checked("solar_hot_water"),
        pv_battery: checked("pv_battery"),
      });
    }
    return b;
  }

  function detail(d) {
    if (typeof d === "string") return d;
    if (Array.isArray(d)) return d.map((e) => `${(e.loc || []).slice(-1)[0]}: ${e.msg}`).join("; ");
    return "Something went wrong.";
  }

  function render(p) {
    document.getElementById("band").textContent = p.band;
    document.getElementById("rating").textContent = Math.round(p.rating_kwh_m2_yr);
    const i90 = p.intervals.find((i) => i.level === 0.9);
    document.getElementById("range").textContent = i90
      ? `90% range: ${Math.round(i90.low)} to ${Math.round(i90.high)} kWh/m²/yr. Most likely band ${p.band}; the estimate itself falls in ${p.band_of_estimate}.`
      : "";
    const probs = document.getElementById("probs");
    probs.replaceChildren(...Object.entries(p.band_probabilities).map(([band, v]) => {
      const li = document.createElement("li");
      if (band === p.band) li.className = "top";
      const pct = Math.round(v * 100);
      li.title = `${band}: ${(v * 100).toFixed(1)}%`;
      const name = document.createElement("span"); name.textContent = band;
      const track = document.createElement("span"); track.className = "track";
      const fill = document.createElement("span"); fill.className = "fill";
      fill.style.width = `${Math.max(v * 100, 0)}%`;
      fill.style.display = "block";
      track.append(fill);
      const val = document.createElement("span"); val.className = "pct";
      val.textContent = v > 0 && pct === 0 ? "<1%" : `${pct}%`;
      li.append(name, track, val);
      return li;
    }));
    document.getElementById("notes").replaceChildren(...p.notes.map((n) => {
      const li = document.createElement("li"); li.textContent = n; return li;
    }));
    const m = p.model;
    const who = m.tier === "T0" ? "public facts" : "public facts + homeowner details";
    let text = `Model: ${who} (${m.tier}).`;
    if (m.recent_mae !== null) {
      text += ` On new-scale certificates from ${m.recent_month}, estimates were off by ` +
        `${Math.round(m.recent_mae)} kWh/m²/yr on average and 90% ranges held ` +
        `${Math.round(m.recent_coverage_90 * 100)}% of the time.`;
    }
    text += ` Ranges calibrated on certificates from ${m.calibration_window.first_month.slice(0, 7)} ` +
      `to ${m.calibration_window.last_month.slice(0, 7)}.`;
    document.getElementById("model").textContent = text;
    out.hidden = false;
  }

  // Typical model-estimated change from upgrades for homes of this type and era (GET /whatif).
  const wi = document.getElementById("whatif");
  async function whatif(b) {
    wi.hidden = true;
    const q = new URLSearchParams({ dwelling_type: b.dwelling_type, year_built: String(b.year_built) });
    const r = await fetch(`whatif?${q}`);
    if (!r.ok) return; // optional feature: no table, no section
    const w = await r.json();
    if (!w.upgrades.length) return;
    document.getElementById("whatif-intro").textContent =
      `For ${w.type_group.toLowerCase()} homes built ${w.era}, the surveyor-level model ` +
      "estimates these changes when an upgrade is applied to certificates of similar homes. " +
      "Negative means a better (lower) rating.";
    const fmt = (v) => `${v > 0 ? "+" : ""}${Math.round(v)}`;
    document.getElementById("whatif-rows").replaceChildren(...w.upgrades.map((u) => {
      const tr = document.createElement("tr");
      const cells = [
        u.label + (u.thin_support ? " (few similar homes: rough)" : ""),
        fmt(u.median_change),
        `${fmt(u.p10_change)} to ${fmt(u.p90_change)}`,
        `${Math.round(u.share_reaching_b2 * 100)}%`,
      ];
      tr.append(...cells.map((t) => { const td = document.createElement("td"); td.textContent = t; return td; }));
      if (u.thin_support) tr.className = "thin";
      return tr;
    }));
    document.getElementById("whatif-disclaimer").textContent = `${w.disclaimer} ${w.basis}`;
    wi.hidden = false;
  }

  form.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    err.hidden = true;
    try {
      const r = await fetch("predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body()),
      });
      const data = await r.json();
      if (!r.ok) { out.hidden = true; showError(detail(data.detail)); return; }
      render(data);
      whatif(body()).catch(() => { wi.hidden = true; });
    } catch (e) {
      showError("The estimate service is not reachable.");
    }
  });

  load().catch((e) => showError(e.message));
})();
