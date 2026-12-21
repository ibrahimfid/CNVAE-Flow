"use strict";

const COLS = [
  { key: "label", label: "Modèle", type: "text" },
  { key: "split", label: "Split", type: "text", tip: "split" },
  { key: "seed", label: "Graine", type: "num", digits: 0, tip: "seed", plain: true },
  { key: "epoch", label: "Époque", type: "num", digits: 0, tip: "epoch", plain: true },
  { key: "samples", label: "K", type: "num", digits: 0, tip: "samples", plain: true },
  { key: "rule", label: "Règle", type: "text", tip: "rule" },
  ...METRICS.map((m) => ({ ...m, label: m.short || m.label, type: "num" })),
];

const state = Object.assign({ split: "test", seed: "", family: "", space: "", k: "", rule: "", q: "", sort: "", dir: "" }, readState());

function options(select, values, all = "toutes") {
  select.replaceChildren(el("option", { value: "", text: all }), ...values.map((v) => el("option", { value: v, text: v })));
}

function filtered() {
  const q = state.q.trim().toLowerCase();
  let rows = D.models.filter((r) =>
    (state.split === "all" || r.split === state.split) &&
    (!state.seed || String(r.seed) === state.seed) &&
    (!state.family || r.family === state.family) &&
    (!state.space || r.space === state.space) &&
    (!state.k || String(r.samples) === state.k) &&
    (!state.rule || (state.rule === "aucune" ? r.rule == null : r.rule === state.rule)) &&
    (!q || [r.label, r.space, r.condition, r.family, r.note].join(" ").toLowerCase().includes(q)));
  if (state.sort) {
    const k = state.sort, s = state.dir === "asc" ? 1 : -1;
    rows = [...rows].sort((a, b) => {
      if (a[k] == null) return b[k] == null ? 0 : 1;
      if (b[k] == null) return -1;
      return typeof a[k] === "string" ? s * a[k].localeCompare(b[k], "fr") : s * (a[k] - b[k]);
    });
  }
  return rows;
}

function cell(r, c) {
  const v = r[c.key];
  if (c.key === "label") {
    return el("td", { class: "model" }, r.label,
      el("span", { class: "sub" }, modelSub(r) + " · ", term(r.machine, "machine")),
      r.note ? el("span", { class: "sub", text: "Note : " + r.note }) : null);
  }
  if (c.key === "split") return el("td", { class: "split-tag", text: SPLIT_NAME[r.split] });
  if (c.type === "text") return el("td", { text: v ?? "–", class: v == null ? "na" : null });
  if (v == null) return el("td", { class: "num na", text: "–" });
  let text = c.plain ? String(v) : fmtMetric(c, v);
  const td = el("td", { class: "num" });
  if (r.json_only.includes(c.key)) {
    td.append(el("span", { class: "jo", tabindex: "0", "data-tip": `Valeur lue dans ${r.source}, absente de results.md.`, text }));
  } else td.append(text);
  if (c.key === "ms" && r.ms_enc != null) td.append(el("span", { class: "sub", text: fmt(r.ms_enc, 0) + " avec enc." }));
  return td;
}

function render() {
  for (const b of $$("#split button")) b.setAttribute("aria-pressed", String(b.dataset.v === state.split));
  for (const k of ["seed", "family", "space", "k", "rule", "q"]) $("#" + k).value = state[k];
  const rows = filtered();
  const cols = COLS.filter((c) => c.key !== "split" || state.split === "all");
  const thead = $("#results thead");
  thead.replaceChildren(el("tr", {}, cols.map((c) => {
    const sorted = state.sort === c.key;
    const th = el("th", { class: c.type === "num" ? "num" : null, scope: "col",
      "aria-sort": sorted ? (state.dir === "asc" ? "ascending" : "descending") : "none" });
    const b = el("button", { class: "sort", type: "button", onclick: () => {
      if (state.sort !== c.key) Object.assign(state, { sort: c.key, dir: c.type === "num" && c.better !== "low" ? "desc" : "asc" });
      else if (state.dir === (c.type === "num" && c.better !== "low" ? "desc" : "asc")) state.dir = state.dir === "asc" ? "desc" : "asc";
      else Object.assign(state, { sort: "", dir: "" });
      update();
    } });
    if (c.tip) b.append(term(c.label, c.tip));
    else b.append(c.label);
    if (c.cls) th.prepend(el("span", { class: "swatch", style: `background:${CLASSES.find((k) => k.key === c.cls).color}`, "aria-hidden": "true" }));
    th.append(b);
    return th;
  })));
  $("#results tbody").replaceChildren(...rows.map((r) =>
    el("tr", { class: r === REF[r.split] ? "ref" : null }, cols.map((c) => cell(r, c)))));
  $("#status").textContent = `${rows.length} lignes affichées sur ${D.models.length}.`;
}

function update() {
  writeState(state);
  render();
}

function init() {
  options($("#seed"), [...new Set(D.models.map((r) => r.seed).filter((s) => s != null))].sort((a, b) => b - a).map(String));
  options($("#family"), [...new Set(D.models.map((r) => r.family))]);
  options($("#space"), [...new Set(D.models.map((r) => r.space))], "tous");
  options($("#k"), [...new Set(D.models.map((r) => r.samples).filter((k) => k != null))].sort((a, b) => a - b).map(String), "tous");
  options($("#rule"), [...RULES, "aucune"]);
  for (const b of $$("#split button")) b.addEventListener("click", () => { state.split = b.dataset.v; update(); });
  for (const k of ["seed", "family", "space", "k", "rule"]) $("#" + k).addEventListener("change", (e) => { state[k] = e.target.value; update(); });
  $("#q").addEventListener("input", (e) => { state.q = e.target.value; update(); });
  $("#link").addEventListener("click", copyLink);
  $("#csv").addEventListener("click", () => {
    const keys = ["label", "family", "space", "condition", "split", "seed", "machine", "epoch", "samples", "rule",
      ...METRICS.map((m) => m.key), "ms_enc", "note", "source"];
    downloadCSV(`resultats_${state.split}.csv`, keys, filtered().map((r) => keys.map((k) => r[k])));
  });
  $("#defs").append(
    el("dt", { text: "Dice" }), el("dd", { text: TIPS.dice() }),
    el("dt", { text: "AV" }), el("dd", { text: TIPS.av() }),
    el("dt", { text: "Invalides" }), el("dd", { text: TIPS.invalid() }),
    el("dt", { text: "Post-traitement" }), el("dd", { text: TIPS.post() + " " + TIPS.dice_post() }),
    el("dt", { text: "ms / batch" }), el("dd", { text: TIPS.ms() }),
    el("dt", { text: "K" }), el("dd", { text: TIPS.samples() }),
    el("dt", { text: "Règle" }), el("dd", { text: TIPS.rule() + " « aucune » : modèle déterministe ou reconstruction." }),
    el("dt", { text: "Sans échantillon valide" }), el("dd", { text: TIPS.no_valid() }),
    el("dt", { text: "Époque" }), el("dd", { text: TIPS.epoch() }),
  );
  render();
}
init();
