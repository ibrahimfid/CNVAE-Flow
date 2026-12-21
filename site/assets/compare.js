"use strict";

const DEFAULTS = {
  test: ["test-sd-flow-8", "test-latent-cnvae", "test-noise0.3-flow-8"],
  val: ["val-sd-finetune-flow", "val-sd-finetune-cnvae", "val-noise0.3-flow"],
};
const WHO = ["A", "B", "C"];
const st = Object.assign({ split: "test", axis: "full", m: "", rule: "", k: "" }, readState());
let picked = st.m ? st.m.split(",") : DEFAULTS[st.split];

function rowsOf(split) { return D.models.filter((r) => r.split === split); }
function shown(r) {
  return (!st.k || String(r.samples) === st.k) &&
    (!st.rule || (st.rule === "aucune" ? r.rule == null : r.rule === st.rule));
}

function fillSelect(sel, k) {
  const rows = rowsOf(st.split).filter((r) => shown(r) || r.id === picked[k]);
  const groups = [...new Set(rows.map((r) => r.family))];
  sel.replaceChildren(
    ...(k === 2 ? [el("option", { value: "", text: "aucun" })] : []),
    ...groups.map((g) => el("optgroup", { label: g }, rows.filter((r) => r.family === g).map((r) =>
      el("option", { value: r.id, text: `${r.label}${r.seed != null && !r.label.includes("graine") ? ", graine " + r.seed : ""}, époque ${r.epoch ?? "–"}` })))));
  sel.value = picked[k] || "";
}

function niceCeil(x) {
  if (x <= 0) return 1;
  const p = 10 ** Math.floor(Math.log10(x));
  return [1, 2, 2.5, 5, 10].map((s) => s * p).find((s) => s >= x);
}
function deltaDigits(m, a, b) {
  return m.digits === 0 && Number.isInteger(a) && Number.isInteger(b) ? 0 : m.key === "ms" ? 1 : m.digits;
}

function scaleFor(m, values) {
  const v = values.filter((x) => x != null);
  if (!v.length) return null;
  if (m.log) {
    const lo = 10 ** Math.floor(Math.log10(Math.min(...v))), hi = 10 ** Math.ceil(Math.log10(Math.max(...v)));
    return { lo, hi, pos: (x) => (Math.log10(x) - Math.log10(lo)) / (Math.log10(hi) - Math.log10(lo)), log: true };
  }
  if (m.scale && st.axis === "full") return { lo: 0, hi: 100, pos: (x) => x / 100 };
  let lo = 0, hi = niceCeil(Math.max(...v));
  if (m.scale) {
    lo = Math.max(0, Math.floor(Math.min(...v) - 1));
    hi = Math.min(100, Math.ceil(Math.max(...v) + 0.5));
    if (hi <= lo) hi = lo + 1;
  }
  return { lo, hi, pos: (x) => (x - lo) / (hi - lo), tight: m.scale && lo > 0 };
}

function panel(m, models, ref) {
  const values = [ref, ...models].map((r) => r[m.key]);
  const sc = scaleFor(m, values);
  if (!sc) return null;
  const h3 = el("h3", {}, m.cls ? el("span", { class: "swatch", style: `background:${CLASSES.find((c) => c.key === m.cls).color}`, "aria-hidden": "true" }) : null,
    term(m.label, m.tip));
  const bars = el("div", { class: "bars" });
  const pct = (x) => (100 * Math.max(0, Math.min(1, sc.pos(x)))).toFixed(2) + "%";
  [ref, ...models].forEach((r, i) => {
    const v = r[m.key], isRef = i === 0;
    const who = isRef ? "Réf." : WHO[i - 1];
    const track = el("div", { class: "track", role: "img",
      "aria-label": `${who} : ${v == null ? "non disponible" : fmtMetric(m, v)}` });
    if (v != null) track.append(el("div", { class: "fill", style: `width:${pct(v)}` }));
    if (!isRef && ref[m.key] != null) track.append(el("div", { class: "refline", style: `left:${pct(ref[m.key])}` }));
    const d = !isRef && v != null && ref[m.key] != null ? v - ref[m.key] : null;
    bars.append(el("div", { class: isRef ? "row row-ref" : "row" },
      el("span", { class: "who", text: who }), track,
      el("span", { class: "val" + (v == null ? " na" : ""), text: v == null ? "–" : fmtMetric(m, v) }),
      el("span", { class: "delta", text: isRef ? "" : d == null ? "–" : fmtSigned(d, deltaDigits(m, v, ref[m.key])) })));
  });
  const lab = (x) => (sc.log ? fmt(x, 0) : fmt(x, Number.isInteger(x) ? 0 : 1));
  const axis = el("div", { class: "bars axis", "aria-hidden": "true" }, el("span"),
    el("span", { class: "ends" }, el("span", { text: lab(sc.lo) + (sc.tight ? " (axe tronqué)" : "") }),
      el("span", { text: lab(sc.hi) + (sc.log ? " (log.)" : "") })));
  return el("section", { class: "panel" }, h3, bars, axis);
}

function deltas(models, ref) {
  const pairs = [];
  models.forEach((_, i) => pairs.push([i, -1]));
  for (let i = 1; i < models.length; i++) for (let j = 0; j < i; j++) pairs.push([i, j]);
  const name = (k) => (k < 0 ? "Réf." : WHO[k]);
  const head = ["Métrique", "Réf.", ...models.map((_, i) => WHO[i]), ...pairs.map(([i, j]) => `${name(i)} − ${name(j)}`)];
  const body = METRICS.map((m) => {
    const val = (k) => (k < 0 ? ref : models[k])[m.key];
    const ds = pairs.map(([i, j]) => (val(i) == null || val(j) == null ? null : val(i) - val(j)));
    const digs = pairs.map(([i, j]) => deltaDigits(m, val(i), val(j)));
    return { m, cells: [ref[m.key], ...models.map((r) => r[m.key])], ds, digs };
  }).filter((r) => r.cells.some((v) => v != null));
  return { head, body, pairs };
}

function render() {
  for (const b of $$("#split button")) b.setAttribute("aria-pressed", String(b.dataset.v === st.split));
  for (const b of $$("#axis button")) b.setAttribute("aria-pressed", String(b.dataset.v === st.axis));
  $("#rule").value = st.rule;
  $("#k").value = st.k;
  [0, 1, 2].forEach((k) => fillSelect($("#m" + k), k));
  const models = picked.filter(Boolean).map((id) => byId[id]).filter((r) => r && r.split === st.split);
  const ref = REF[st.split];
  $("#status").textContent = models.length < 2 ? "Choisir au moins deux modèles." :
    `Référence : ${ref.label}, ${SPLIT_NAME[st.split]}, époque ${ref.epoch}.` +
    (models.includes(ref) ? " La référence fait partie des modèles choisis." : "");
  $("#panels").replaceChildren(...METRICS.map((m) => panel(m, models, ref)).filter(Boolean));
  $("#axisnote").textContent = st.axis === "tight"
    ? "Axe resserré : les barres des pourcentages partent de la borne indiquée sous chaque graphique, pas de zéro ; elles exagèrent visuellement les écarts. Temps par batch en échelle logarithmique."
    : "Pourcentages sur un axe de 0 à 100. Tranches invalides sur un axe partant de zéro. Temps par batch en échelle logarithmique.";

  const t = deltas(models, ref);
  $("#deltas thead").replaceChildren(el("tr", {}, t.head.map((h, i) => el("th", { class: i ? "num" : null, scope: "col", text: h }))));
  $("#deltas tbody").replaceChildren(...t.body.map((r) => el("tr", {},
    el("th", { scope: "row" }, term(r.m.label, r.m.tip)),
    ...r.cells.map((v) => el("td", { class: "num" + (v == null ? " na" : ""), text: v == null ? "–" : fmtMetric(r.m, v) })),
    ...r.ds.map((d, k) => el("td", { class: "num" + (d == null ? " na" : ""), text: fmtSigned(d, r.digs[k]) })))));
  writeState({ split: st.split, axis: st.axis, rule: st.rule, k: st.k, m: picked.filter(Boolean).join(",") });
  return t;
}

function init() {
  for (const b of $$("#split button")) b.addEventListener("click", () => {
    if (st.split === b.dataset.v) return;
    st.split = b.dataset.v;
    picked = DEFAULTS[st.split];
    render();
  });
  for (const b of $$("#axis button")) b.addEventListener("click", () => { st.axis = b.dataset.v; render(); });
  const opt = (sel, values, all) => sel.replaceChildren(el("option", { value: "", text: all }), ...values.map((v) => el("option", { value: v, text: v })));
  opt($("#rule"), [...RULES, "aucune"], "toutes");
  opt($("#k"), [...new Set(D.models.map((r) => r.samples).filter((k) => k != null))].sort((a, b) => a - b).map(String), "tous");
  for (const id of ["rule", "k"]) $("#" + id).addEventListener("change", (e) => { st[id] = e.target.value; render(); });
  [0, 1, 2].forEach((k) => $("#m" + k).addEventListener("change", (e) => { picked[k] = e.target.value; picked = [...picked]; render(); }));
  $("#link").addEventListener("click", copyLink);
  $("#csv").addEventListener("click", () => {
    const models = picked.filter(Boolean).map((id) => byId[id]);
    const t = render();
    const legend = [["Réf.", REF[st.split].label], ...models.map((r, i) => [WHO[i], r.label])];
    downloadCSV(`comparaison_${st.split}.csv`, t.head,
      [...t.body.map((r) => [r.m.key, ...r.cells, ...r.ds.map((d, k) => (d == null ? null : +d.toFixed(r.digs[k])))]),
        [], ...legend]);
  });
  picked = [...picked, "", ""].slice(0, 3);
  render();
}
init();
