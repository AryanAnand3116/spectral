"use strict";

const MZ_MIN = 2000, BIN = 3;
const MODEL_NAMES = { lr: "Logistic regression", lgbm: "LightGBM", cnn: "1D CNN" };
const CALL_WORD = { S: "Susceptible", R: "Resistant", wait: "Wait for AST" };
const CALL_LETTER = { S: "S", R: "R", wait: "?" };
const SVGNS = "http://www.w3.org/2000/svg";

const $ = (s, r = document) => r.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (v, d = 1) => (v == null || Number.isNaN(v) ? "n/a" : `${(100 * v).toFixed(d)}%`);
const num = (v, d = 2) => (v == null || Number.isNaN(v) ? "n/a" : v.toFixed(d));
const fmtMz = (v) => Math.round(v).toLocaleString("en-US");
const speciesHtml = (s) => `<em class="sp">${esc(s)}</em>`;
const taskHtml = (t) => { const [sp, abx] = t.split(":"); return `${speciesHtml(sp)} and ${esc(abx)}`; };

async function getJSON(url, opts) {
  const res = await fetch(url, opts);
  const data = await res.json().catch(() => ({ error: `Server returned ${res.status}.` }));
  if (!res.ok || data.error) throw new Error(data.error || `Server returned ${res.status}.`);
  return data;
}
function svg(tag, attrs = {}, parent) {
  const n = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (parent) parent.appendChild(n);
  return n;
}
function niceStep(span, target = 8) {
  const raw = span / target, mag = 10 ** Math.floor(Math.log10(raw));
  return [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw);
}

/* ---------------- View switching ---------------- */
document.querySelectorAll(".view-tab").forEach((b) =>
  b.addEventListener("click", () => {
    document.querySelectorAll(".view-tab").forEach((t) => t.removeAttribute("aria-current"));
    b.setAttribute("aria-current", "page");
    document.querySelectorAll(".view").forEach((v) => (v.hidden = v.id !== `view-${b.dataset.view}`));
    if (b.dataset.view === "validation" && !V.runs) initValidation();
  })
);

/* =================================================================
   Isolates view
   ================================================================= */
const S = { isolates: [], filter: "", current: null, abx: null, zoom: null };

async function initIsolates() {
  try {
    const d = await getJSON("/api/isolates");
    S.isolates = d.isolates;
    S.targets = { vme: d.vme_target, me: d.me_target };
    $("#worklist-meta").textContent = `${d.isolates.length} held-out isolates from ${d.site}`;
    const counts = {};
    d.isolates.forEach((i) => (counts[i.species] = (counts[i.species] || 0) + 1));
    $("#species-filter").innerHTML = `<option value="">All species</option>` +
      Object.entries(counts).sort((a, b) => b[1] - a[1])
        .map(([s, n]) => `<option value="${esc(s)}">${esc(s)} (${n})</option>`).join("");
    renderWorklist();
  } catch (e) {
    $("#case").innerHTML = `<p class="error">Could not load the worklist: ${esc(e.message)} Start the server with <code>python scripts/serve.py</code>.</p>`;
  }
}

function renderWorklist() {
  const items = S.isolates.filter((i) => !S.filter || i.species === S.filter);
  $("#worklist").innerHTML = items.map((i) =>
    `<li><button role="option" data-i="${i.index}" aria-selected="${S.current?.index === i.index}">
       <span>${speciesHtml(i.species)}</span><span class="code">${esc(i.code.slice(0, 8))} (${esc(i.year)})</span>
     </button></li>`).join("");
}
$("#species-filter").addEventListener("change", (e) => { S.filter = e.target.value; renderWorklist(); });
$("#worklist").addEventListener("click", (e) => {
  const b = e.target.closest("button[data-i]");
  if (b) openIsolate(+b.dataset.i);
});
$("#worklist").addEventListener("keydown", (e) => {
  if (!["ArrowDown", "ArrowUp"].includes(e.key)) return;
  const btns = [...document.querySelectorAll("#worklist button")];
  const k = btns.indexOf(document.activeElement);
  const next = btns[k + (e.key === "ArrowDown" ? 1 : -1)];
  if (next) { e.preventDefault(); next.focus(); next.click(); }
});

async function openIsolate(i) {
  S.current = { index: i };
  renderWorklist();
  $("#case").innerHTML = `<p class="quiet">Loading isolate…</p>`;
  try {
    const d = await getJSON(`/api/isolate/${i}`);
    S.current = { index: i, data: d };
    S.abx = d.calls[0]?.antibiotic ?? null;
    S.zoom = null;
    renderCase();
  } catch (e) {
    $("#case").innerHTML = `<p class="error">Could not load this isolate: ${esc(e.message)}</p>`;
  }
}

/* Upload */
const dz = $("#dropzone");
["dragenter", "dragover"].forEach((t) => dz.addEventListener(t, (e) => { e.preventDefault(); dz.classList.add("over"); }));
["dragleave", "drop"].forEach((t) => dz.addEventListener(t, () => dz.classList.remove("over")));
dz.addEventListener("drop", (e) => { e.preventDefault(); if (e.dataTransfer.files[0]) upload(e.dataTransfer.files[0]); });
$("#file-input").addEventListener("change", (e) => { if (e.target.files[0]) upload(e.target.files[0]); e.target.value = ""; });

async function upload(file) {
  S.current = { index: null };
  renderWorklist();
  $("#case").innerHTML = `<p class="quiet">Reading ${esc(file.name)}…</p>`;
  try {
    const d = await getJSON("/api/predict", { method: "POST", body: await file.text() });
    d.code = file.name;
    S.current = { index: null, data: d };
    S.abx = d.calls[0]?.antibiotic ?? null;
    S.zoom = null;
    renderCase();
  } catch (e) {
    $("#case").innerHTML = `<p class="error">${esc(file.name)} could not be read. ${esc(e.message)}</p>`;
  }
}

function renderCase() {
  const d = S.current.data;
  const top = d.species_guess[0];
  const uploaded = d.lab_species == null;
  const matchLine = uploaded
    ? `Species inferred from the spectrum: ${speciesHtml(top.species)} (${pct(top.p, 0)}). Check it against your identification before reading the calls.`
    : (top.species === d.lab_species
        ? `Spectrum classifier agrees with the lab identification (${pct(top.p, 0)}).`
        : `Spectrum classifier suggests ${speciesHtml(top.species)} (${pct(top.p, 0)}); calls below use the lab identification.`);

  const called = d.calls.filter((c) => c.call !== "wait");
  const tested = called.filter((c) => c.lab);
  const agree = tested.filter((c) => c.lab === c.call).length;
  const n = (k) => d.calls.filter((c) => c.call === k).length;

  $("#case").innerHTML = `
    <div class="case-head"><h1>${esc(d.species)}</h1><span class="quiet">${esc(d.code)}${d.input_kind ? `, ${esc(d.input_kind)}` : ""}</span></div>
    <p class="case-sub">${matchLine}</p>
    <figure class="spectrum" id="spectrum"></figure>
    <div class="summary">
      <h2>Predicted antibiogram</h2>
      <p class="quiet">${n("S")} susceptible, ${n("R")} resistant, ${n("wait")} waiting for AST${
        tested.length ? `. Agrees with lab AST on ${agree} of ${tested.length} calls made` : ""}.</p>
    </div>
    ${d.calls.length ? `<div class="table-wrap"><table class="antibiogram">
      <thead><tr><th>Antibiotic</th><th>Call</th><th>Probability resistant</th><th>Lab AST</th></tr></thead>
      <tbody>${d.calls.map(rowHtml).join("")}</tbody></table></div>`
      : `<p class="error">No resistance models exist for this species yet; there were too few labelled isolates to train them.</p>`}
    <p class="quiet footnote">Each call uses thresholds chosen on validation data to keep very major errors (resistant called S) at or below ${pct(S.targets?.vme ?? 0.015)} and major errors at or below ${pct(S.targets?.me ?? 0.03)}. Between the thresholds the model does not call and the isolate waits for conventional AST. With the small DRIAMS-B validation sets these limits are estimates, not guarantees.</p>`;

  $(".antibiogram")?.addEventListener("click", (e) => {
    const tr = e.target.closest("tr[data-abx]");
    if (tr) { S.abx = tr.dataset.abx; syncRows(); drawSpectrum(); }
  });
  $(".antibiogram")?.addEventListener("keydown", (e) => {
    const tr = e.target.closest("tr[data-abx]");
    if (tr && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); tr.click(); }
  });
  drawSpectrum();
}

function rowHtml(c) {
  const differs = c.lab && c.call !== "wait" && c.lab !== c.call;
  return `<tr data-abx="${esc(c.antibiotic)}" tabindex="0" aria-selected="${c.antibiotic === S.abx}">
    <td>${esc(c.antibiotic)}</td>
    <td><span class="call ${c.call}"><b aria-hidden="true">${CALL_LETTER[c.call]}</b>${CALL_WORD[c.call]}</span></td>
    <td><div class="prob">${probBar(c)}<span>${num(c.p_R)}</span></div></td>
    <td>${c.lab ? `<span class="lab ${c.lab}">${c.lab}</span>${differs ? `<span class="differs">differs</span>` : ""}`
                : `<span class="lab none">${S.current.data.lab_species ? "not tested" : "n/a"}</span>`}</td>
  </tr>`;
}
function syncRows() {
  document.querySelectorAll(".antibiogram tr[data-abx]").forEach((r) => r.setAttribute("aria-selected", r.dataset.abx === S.abx));
}

function probBar(c) {
  const x = (v) => (v * 100).toFixed(2);
  return `<svg viewBox="0 0 100 18" preserveAspectRatio="none" role="img" aria-label="Probability ${num(c.p_R)}; call S below ${num(c.t_S)}, R from ${num(c.t_R)}">
    <rect x="0" y="5" width="${x(c.t_S)}" height="8" fill="var(--s-tint)"/>
    <rect x="${x(c.t_S)}" y="5" width="${x(c.t_R - c.t_S)}" height="8" fill="var(--wait-tint)"/>
    <rect x="${x(c.t_R)}" y="5" width="${x(1 - c.t_R)}" height="8" fill="var(--r-tint)"/>
    <rect x="${Math.min(98.8, Math.max(0, c.p_R * 100 - 0.6)).toFixed(2)}" y="1" width="1.2" height="16" fill="var(--ink)"/>
  </svg>`;
}

function drawSpectrum() {
  const d = S.current.data, fig = $("#spectrum");
  if (!fig) return;
  const call = d.calls.find((c) => c.antibiotic === S.abx);
  const W = 1000, H = 300, m = { l: 16, r: 16, t: 38, b: 34 };
  const [lo, hi] = S.zoom ?? [MZ_MIN, MZ_MIN + BIN * d.spectrum.length];
  const i0 = Math.max(0, Math.floor((lo - MZ_MIN) / BIN)), i1 = Math.min(d.spectrum.length, Math.ceil((hi - MZ_MIN) / BIN));
  const vals = d.spectrum.slice(i0, i1);
  const ymax = Math.max(...vals, 1e-12);
  const X = (mz) => m.l + ((mz - lo) / (hi - lo)) * (W - m.l - m.r);
  const Y = (v) => H - m.b - (v / ymax) * (H - m.t - m.b);

  fig.innerHTML = "";
  const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img",
    "aria-label": `Mass spectrum from ${fmtMz(lo)} to ${fmtMz(hi)} Da${call ? `, with the peaks that drove the ${call.antibiotic} call marked` : ""}` }, fig);

  // axis
  const ax = svg("g", { class: "axis" }, s);
  svg("line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b }, ax);
  const step = niceStep(hi - lo);
  for (let t = Math.ceil(lo / step) * step; t <= hi; t += step) {
    svg("line", { x1: X(t), x2: X(t), y1: H - m.b, y2: H - m.b + 5 }, ax);
    svg("text", { x: X(t), y: H - m.b + 20, "text-anchor": "middle" }, ax).textContent = fmtMz(t);
  }
  svg("text", { x: W - m.r, y: H - 2, "text-anchor": "end" }, ax).textContent = "m/z (Da)";

  // evidence under the trace
  const ev = (call?.evidence ?? []).filter((e) => e.mz >= lo && e.mz <= hi);
  const wmax = Math.max(...ev.map((e) => e.weight), 1e-9);
  const labelled = new Set([...ev.filter((e) => e.toward === "R").slice(0, 3), ...ev.filter((e) => e.toward === "S").slice(0, 3)]);
  const evG = svg("g", {}, s);
  const usedX = [];  // skip labels that would collide with one already drawn
  [...ev].sort((a, b) => b.weight - a.weight).forEach((e) => {
    if (!labelled.has(e)) return;
    if (usedX.some((u) => Math.abs(u - X(e.mz)) < 48)) labelled.delete(e); else usedX.push(X(e.mz));
  });
  ev.forEach((e) => {
    const col = e.toward === "R" ? "var(--r)" : "var(--s)", x = X(e.mz), r = 3 + 5 * (e.weight / wmax);
    svg("line", { x1: x, x2: x, y1: m.t - 4, y2: H - m.b, stroke: col, "stroke-width": 1, "stroke-dasharray": "2 3", opacity: 0.7 }, evG);
    svg("path", { d: `M${x - r} ${m.t - 4 - r * 1.6} L${x + r} ${m.t - 4 - r * 1.6} L${x} ${m.t - 4} Z`, fill: col }, evG);
    if (labelled.has(e)) {
      const t = svg("text", { x: x + r + 3, y: m.t - 10, "font-size": 12, fill: col, "font-family": "var(--f)" }, evG);
      t.textContent = fmtMz(e.mz);
    }
  });

  // trace
  let p = "";
  vals.forEach((v, k) => { const mz = MZ_MIN + BIN * (i0 + k) + BIN / 2; p += `${k ? "L" : "M"}${X(mz).toFixed(1)} ${Y(v).toFixed(1)}`; });
  svg("path", { d: p, fill: "none", stroke: "var(--trace)", "stroke-width": 1.2, "stroke-linejoin": "round" }, s);

  // brush zoom
  const brush = svg("rect", { y: m.t, height: H - m.t - m.b, fill: "var(--trace)", opacity: 0.12, width: 0 }, s);
  const toMz = (ev) => { const b = s.getBoundingClientRect(); const px = ((ev.clientX - b.left) / b.width) * W;
    return lo + ((px - m.l) / (W - m.l - m.r)) * (hi - lo); };
  let start = null;
  s.addEventListener("pointerdown", (e) => { start = toMz(e); s.setPointerCapture(e.pointerId); });
  s.addEventListener("pointermove", (e) => { if (start == null) return; const a = X(Math.min(start, toMz(e))), b = X(Math.max(start, toMz(e)));
    brush.setAttribute("x", a); brush.setAttribute("width", b - a); });
  s.addEventListener("pointerup", (e) => {
    if (start == null) return;
    const a = Math.max(MZ_MIN, Math.min(start, toMz(e))), b = Math.min(MZ_MIN + BIN * d.spectrum.length, Math.max(start, toMz(e)));
    start = null;
    if (b - a > 30) { S.zoom = [a, b]; drawSpectrum(); } else brush.setAttribute("width", 0);
  });
  s.addEventListener("dblclick", () => { S.zoom = null; drawSpectrum(); });

  const cap = document.createElement("figcaption");
  cap.innerHTML = call
    ? `<span>Peaks that most influenced the <strong>${esc(call.antibiotic)}</strong> call:</span>
       <span class="key"><i style="background:var(--r)"></i>pushes towards resistant</span>
       <span class="key"><i style="background:var(--s)"></i>pushes towards susceptible</span>
       <span>Drag across the trace to zoom${S.zoom ? `; <button class="button ghost" id="unzoom">Show full range</button>` : ", double-click to reset"}.</span>`
    : `<span>Drag across the trace to zoom.</span>`;
  fig.appendChild(cap);
  $("#unzoom")?.addEventListener("click", () => { S.zoom = null; drawSpectrum(); });
}

/* =================================================================
   Validation view
   ================================================================= */
const V = { runs: null, run: null, task: null, evalSet: null, seed: null, model: null, t: null };

async function initValidation() {
  try {
    V.runs = (await getJSON("/api/runs")).runs;
  } catch (e) {
    $("#validation").innerHTML = `<p class="error">Could not list runs: ${esc(e.message)}</p>`; return;
  }
  if (!V.runs.length) {
    $("#validation").innerHTML = `<div class="empty"><h1>No experiment runs yet</h1><p>Run <code>python scripts/run_baselines.py</code>; its results folder will appear here.</p></div>`;
    return;
  }
  V.runs.sort((a, b) => a.synthetic - b.synthetic);
  $("#run-select").innerHTML = V.runs.map((r) =>
    `<option value="${esc(r.id)}">${esc(r.site)}, ${esc(r.split)} split${r.synthetic ? " (synthetic data)" : ""}${r.external.length ? `, tested on ${esc(r.external.join(", "))}` : ""}</option>`).join("");
  $("#run-select").addEventListener("change", (e) => loadRun(e.target.value));
  loadRun(V.runs[0].id);
}

async function loadRun(id) {
  $("#validation").innerHTML = `<p class="quiet">Loading run…</p>`;
  try {
    V.run = await getJSON(`/api/run/${encodeURIComponent(id)}`);
  } catch (e) {
    $("#validation").innerHTML = `<p class="error">This run could not be loaded: ${esc(e.message)}</p>`;
    return;
  }
  const meta = V.runs.find((r) => r.id === id);
  $("#run-note").innerHTML = meta.synthetic
    ? "This run used synthetic data. Its numbers only show that the pipeline works."
    : `Folder: results/${esc(id)}`;
  const uniq = (k) => [...new Set(V.run.metrics.map((r) => r[k]))];
  fill("#task-select", uniq("task"), (t) => t.replace(":", " / "));
  fill("#eval-select", uniq("eval_set"));
  fill("#seed-select", uniq("seed"), (s) => `Seed ${s}`);
  V.task = uniq("task")[0]; V.evalSet = uniq("eval_set")[0]; V.seed = uniq("seed")[0];
  V.model = null; V.t = null;
  renderValidation();
}
function fill(sel, vals, label = (v) => v) {
  $(sel).innerHTML = vals.map((v) => `<option value="${esc(v)}">${esc(label(v))}</option>`).join("");
}
$("#task-select").addEventListener("change", (e) => { V.task = e.target.value; V.model = null; V.t = null; renderValidation(); });
$("#eval-select").addEventListener("change", (e) => { V.evalSet = e.target.value; V.t = null; renderValidation(); });
$("#seed-select").addEventListener("change", (e) => { V.seed = +e.target.value; V.t = null; renderValidation(); });

function metricRows() {
  return V.run.metrics.filter((r) => r.task === V.task && r.eval_set === V.evalSet);
}
function preds(model, seed = V.seed) {
  return V.run.predictions.find((g) => g.task === V.task && g.eval_set === V.evalSet && g.model === model && g.seed === seed);
}
const mean = (a) => { const v = a.filter((x) => x != null && !Number.isNaN(x)); return v.length ? v.reduce((s, x) => s + x, 0) / v.length : null; };

function renderValidation() {
  const rows = metricRows();
  const models = [...new Set(rows.map((r) => r.model))];
  const agg = models.map((m) => {
    const rs = rows.filter((r) => r.model === m);
    const o = { model: m };
    ["AUROC", "AUPRC", "ECE", "coverage", "VME", "ME"].forEach((k) => (o[k] = mean(rs.map((r) => r[k]))));
    return o;
  });
  if (!V.model) V.model = [...agg].sort((a, b) => (b.AUROC ?? 0) - (a.AUROC ?? 0))[0].model;
  const row = rows.find((r) => r.model === V.model && r.seed === V.seed);
  if (!V.t) V.t = [row.t_S, row.t_R];
  const vt = V.run.config.vme_target ?? 0.015, mt = V.run.config.me_target ?? 0.03;
  const nSeeds = new Set(rows.map((r) => r.seed)).size;

  $("#validation").innerHTML = `
    <div class="case-head"><h1 style="font-style:normal">${taskHtml(V.task)}</h1></div>
    <p class="case-sub">${esc(V.evalSet)}: ${row.n} isolates, ${pct(row.prevalence_R, 0)} resistant. ${
      row.val_n_R != null ? `Thresholds were fitted on ${row.val_n_R} resistant validation isolates.` : ""}</p>

    <section class="explorer">
      <div class="summary"><h2>Where to stop calling</h2>
        <p class="quiet">${esc(MODEL_NAMES[V.model] || V.model)}, seed ${V.seed}. Drag the two thresholds to see the trade-off on this test set.</p></div>
      <div id="strip"></div>
      <div class="readout" id="readout"></div>
      <button class="button ghost" id="reset-t">Reset to validation thresholds (${num(row.t_S)} and ${num(row.t_R)})</button>
    </section>

    <h2 class="section-gap">Models on this test set</h2>
    <p class="quiet" style="margin:0.25rem 0 0.75rem">Mean over ${nSeeds} seed${nSeeds > 1 ? "s" : ""}. VME, ME and coverage use each model's own validation thresholds. Select a row to explore it above.</p>
    <div class="table-wrap"><table class="models">
      <thead><tr><th>Model</th><th>AUROC</th><th>AUPRC</th><th>Calibration error</th><th>Coverage</th><th>VME</th><th>ME</th></tr></thead>
      <tbody>${agg.map((a) => `<tr data-model="${a.model}" tabindex="0" aria-selected="${a.model === V.model}">
        <td>${esc(MODEL_NAMES[a.model] || a.model)}</td><td>${num(a.AUROC)}</td><td>${num(a.AUPRC)}</td><td>${num(a.ECE, 3)}</td>
        <td>${pct(a.coverage, 0)}</td>
        <td style="color:${a.VME > vt ? "var(--r)" : "var(--s)"}">${pct(a.VME)}</td>
        <td style="color:${a.ME > mt ? "var(--r)" : "var(--s)"}">${pct(a.ME)}</td></tr>`).join("")}</tbody>
    </table></div>

    <div class="smalls">
      <figure><figcaption>ROC curve, seed ${V.seed}</figcaption><div id="roc"></div></figure>
      <figure><figcaption>Calibration, ${esc(MODEL_NAMES[V.model] || V.model)}</figcaption><div id="rel"></div>
        <p class="quiet">Points on the diagonal mean a predicted 30% resistant really is resistant 30% of the time.</p></figure>
    </div>`;

  $(".models").addEventListener("click", (e) => {
    const tr = e.target.closest("tr[data-model]");
    if (tr) { V.model = tr.dataset.model; V.t = null; renderValidation(); }
  });
  $(".models").addEventListener("keydown", (e) => {
    const tr = e.target.closest("tr[data-model]");
    if (tr && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); tr.click(); }
  });
  $("#reset-t").addEventListener("click", () => { V.t = [row.t_S, row.t_R]; drawStrip(); });
  drawStrip(); drawRoc(models); drawReliability();
}

function drawStrip() {
  const g = preds(V.model);
  const W = 1000, H = 250, m = { l: 190, r: 20, t: 46, b: 36 };
  const X = (p) => m.l + p * (W - m.l - m.r);
  const P = (px) => Math.min(1, Math.max(0, (px - m.l) / (W - m.l - m.r)));
  const lanes = { 1: 90, 0: 170 };
  const [tS, tR] = V.t;
  const host = $("#strip"); host.innerHTML = "";
  const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "group", "aria-label": "Test isolates by predicted probability of resistance, with call thresholds" }, host);

  svg("rect", { x: X(0), y: m.t, width: X(tS) - X(0), height: H - m.t - m.b, fill: "var(--s-tint)" }, s);
  svg("rect", { x: X(tS), y: m.t, width: X(tR) - X(tS), height: H - m.t - m.b, fill: "var(--wait-tint)" }, s);
  svg("rect", { x: X(tR), y: m.t, width: X(1) - X(tR), height: H - m.t - m.b, fill: "var(--r-tint)" }, s);
  const zone = (x, txt, col) => { const t = svg("text", { x, y: m.t + 16, "text-anchor": "middle", "font-size": 13, fill: col, "font-weight": 700 }, s); t.textContent = txt; };
  if (X(tS) - X(0) > 70) zone((X(0) + X(tS)) / 2, "Call S", "var(--s)");
  if (X(tR) - X(tS) > 90) zone((X(tS) + X(tR)) / 2, "Wait for AST", "var(--wait)");
  if (X(1) - X(tR) > 70) zone((X(tR) + X(1)) / 2, "Call R", "var(--r)");

  const ax = svg("g", { class: "axis" }, s);
  svg("line", { x1: X(0), x2: X(1), y1: H - m.b, y2: H - m.b }, ax);
  for (let v = 0; v <= 1.0001; v += 0.1) {
    svg("line", { x1: X(v), x2: X(v), y1: H - m.b, y2: H - m.b + 5 }, ax);
    svg("text", { x: X(v), y: H - m.b + 20, "text-anchor": "middle" }, ax).textContent = v.toFixed(1);
  }
  [["Resistant by lab", 1], ["Susceptible by lab", 0]].forEach(([t, k]) => {
    const n = g.y.filter((y) => y === k).length;
    const el = svg("text", { x: m.l - 14, y: lanes[k] + 4, "text-anchor": "end", "font-size": 14, fill: "var(--ink)" }, s);
    el.textContent = `${t} (${n})`;
  });

  const dots = svg("g", {}, s);
  g.p.forEach((p, i) => {
    const y = g.y[i], jit = (((i * 2654435761) >>> 0) % 1000) / 1000 - 0.5;
    const call = p < tS ? 0 : p >= tR ? 1 : -1;
    const wrong = call !== -1 && call !== y;
    svg("circle", { cx: X(p), cy: lanes[y] + jit * 44, r: wrong ? 5.5 : 4,
      fill: wrong ? (y === 1 ? "var(--r)" : "var(--s)") : call === -1 ? "var(--paper)" : (y === 1 ? "var(--r)" : "var(--s)"),
      stroke: wrong ? "var(--ink)" : (y === 1 ? "var(--r)" : "var(--s)"), "stroke-width": wrong ? 2 : 1.2,
      opacity: call === -1 ? 0.8 : 0.9 }, dots);
  });

  [["S", 0], ["R", 1]].forEach(([name, k]) => {
    const v = V.t[k];
    const h = svg("g", { class: "handle", tabindex: 0, role: "slider", "aria-valuemin": 0, "aria-valuemax": 1, "aria-valuenow": v.toFixed(2),
      "aria-label": name === "S" ? "Call susceptible below" : "Call resistant from" }, s);
    svg("line", { x1: X(v), x2: X(v), y1: m.t - 18, y2: H - m.b, stroke: "var(--ink)", "stroke-width": 2 }, h);
    svg("rect", { x: X(v) - 26, y: m.t - 40, width: 52, height: 24, rx: 3, fill: "var(--ink)", stroke: "none" }, h);
    const t = svg("text", { x: X(v), y: m.t - 23, "text-anchor": "middle", "font-size": 13, fill: "var(--paper)", "font-weight": 700 }, h);
    t.textContent = v.toFixed(2);
    const set = (nv) => {
      nv = Math.round(Math.min(1, Math.max(0, nv)) * 1000) / 1000;
      if (k === 0) V.t = [Math.min(nv, V.t[1]), V.t[1]]; else V.t = [V.t[0], Math.max(nv, V.t[0])];
      drawStrip(); document.querySelector(`.handle[aria-label="${h.getAttribute("aria-label")}"]`)?.focus();
    };
    h.addEventListener("keydown", (e) => {
      const d = e.shiftKey ? 0.05 : 0.01;
      if (e.key === "ArrowLeft" || e.key === "ArrowDown") { e.preventDefault(); set(v - d); }
      if (e.key === "ArrowRight" || e.key === "ArrowUp") { e.preventDefault(); set(v + d); }
    });
    h.addEventListener("pointerdown", (e) => {
      // listen on window: drawStrip() replaces this element on every move
      e.preventDefault();
      const move = (ev) => {
        const b = $("#strip svg").getBoundingClientRect();
        const nv = P(((ev.clientX - b.left) / b.width) * W);
        if (k === 0) V.t = [Math.min(nv, V.t[1]), V.t[1]]; else V.t = [V.t[0], Math.max(nv, V.t[0])];
        drawStrip();
      };
      window.addEventListener("pointermove", move);
      window.addEventListener("pointerup", () => window.removeEventListener("pointermove", move), { once: true });
    });
  });

  // readout
  const nR = g.y.filter((y) => y === 1).length || 1, nS = g.y.filter((y) => y === 0).length || 1;
  let vme = 0, me = 0, cov = 0;
  g.p.forEach((p, i) => { const c = p < tS ? 0 : p >= tR ? 1 : -1; if (c !== -1) cov++;
    if (g.y[i] === 1 && c === 0) vme++; if (g.y[i] === 0 && c === 1) me++; });
  const vt = V.run.config.vme_target ?? 0.015, mt = V.run.config.me_target ?? 0.03;
  $("#readout").innerHTML = `
    <div><span class="v">${pct(cov / g.p.length, 0)}</span>isolates get a call (${cov} of ${g.p.length})</div>
    <div class="${vme / nR <= vt ? "pass" : "fail"}"><span class="v">${pct(vme / nR)}</span>very major errors: ${vme} resistant called S (target ${pct(vt)})</div>
    <div class="${me / nS <= mt ? "pass" : "fail"}"><span class="v">${pct(me / nS)}</span>major errors: ${me} susceptible called R (target ${pct(mt)})</div>
    <div><span class="v">${g.p.length - cov}</span>wait for conventional AST</div>`;
}

function rocPoints(y, p) {
  const idx = p.map((_, i) => i).sort((a, b) => p[b] - p[a]);
  const P = y.filter((v) => v === 1).length, N = y.length - P, pts = [[0, 0]];
  let tp = 0, fp = 0;
  idx.forEach((i, k) => { y[i] ? tp++ : fp++; if (k === idx.length - 1 || p[idx[k + 1]] !== p[i]) pts.push([fp / N, tp / P]); });
  return pts;
}
function frame(host, W, H, m, xl, yl) {
  const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" }, host);
  const X = (v) => m.l + v * (W - m.l - m.r), Y = (v) => H - m.b - v * (H - m.t - m.b);
  const ax = svg("g", { class: "axis" }, s);
  svg("rect", { x: X(0), y: Y(1), width: X(1) - X(0), height: Y(0) - Y(1), fill: "none", stroke: "var(--rule)" }, ax);
  [0, 0.5, 1].forEach((v) => {
    svg("text", { x: X(v), y: H - m.b + 16, "text-anchor": "middle" }, ax).textContent = v;
    svg("text", { x: m.l - 6, y: Y(v) + 4, "text-anchor": "end" }, ax).textContent = v;
  });
  svg("text", { x: (X(0) + X(1)) / 2, y: H - 4, "text-anchor": "middle" }, ax).textContent = xl;
  const t = svg("text", { x: 12, y: (Y(0) + Y(1)) / 2, "text-anchor": "middle", transform: `rotate(-90 12 ${(Y(0) + Y(1)) / 2})` }, ax); t.textContent = yl;
  svg("line", { x1: X(0), y1: Y(0), x2: X(1), y2: Y(1), stroke: "var(--rule)", "stroke-dasharray": "4 4" }, s);
  return { s, X, Y };
}
function drawRoc(models) {
  const host = $("#roc");
  const { s, X, Y } = frame(host, 360, 300, { l: 42, r: 10, t: 10, b: 46 }, "False positive rate", "True positive rate");
  s.setAttribute("aria-label", "ROC curves for each model");
  const order = models.filter((m) => m !== V.model).concat(V.model);
  order.forEach((m) => {
    const g = preds(m); if (!g) return;
    const d = rocPoints(g.y, g.p).map(([x, y], i) => `${i ? "L" : "M"}${X(x).toFixed(1)} ${Y(y).toFixed(1)}`).join("");
    svg("path", { d, fill: "none", stroke: m === V.model ? "var(--trace)" : "var(--rule)", "stroke-width": m === V.model ? 2.5 : 1.5 }, s);
  });
  const legend = document.createElement("p");
  legend.className = "quiet";
  legend.innerHTML = `Blue: ${esc(MODEL_NAMES[V.model] || V.model)}. Grey: ${order.slice(0, -1).map((m) => esc(MODEL_NAMES[m] || m)).join(" and ") || "none"}.`;
  host.appendChild(legend);
}
function drawReliability() {
  const g = preds(V.model), host = $("#rel");
  const { s, X, Y } = frame(host, 360, 300, { l: 42, r: 10, t: 10, b: 46 }, "Predicted probability resistant", "Observed fraction resistant");
  s.setAttribute("aria-label", "Reliability diagram");
  const bins = Array.from({ length: 10 }, () => ({ p: 0, y: 0, n: 0 }));
  g.p.forEach((p, i) => { const b = bins[Math.min(9, Math.floor(p * 10))]; b.p += p; b.y += g.y[i]; b.n++; });
  const pts = bins.filter((b) => b.n).map((b) => [b.p / b.n, b.y / b.n, b.n]);
  svg("path", { d: pts.map(([x, y], i) => `${i ? "L" : "M"}${X(x)} ${Y(y)}`).join(""), fill: "none", stroke: "var(--trace)", "stroke-width": 2 }, s);
  const nmax = Math.max(...pts.map((p) => p[2]));
  pts.forEach(([x, y, n]) => svg("circle", { cx: X(x), cy: Y(y), r: 3 + 5 * Math.sqrt(n / nmax), fill: "var(--trace)" }, s));
}

initIsolates();
