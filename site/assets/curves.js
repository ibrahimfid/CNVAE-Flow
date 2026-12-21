"use strict";

const SEL = Object.fromEntries(D.selection.map((s) => [s.id, s]));
const LOSS = Object.fromEntries(D.losses.map((l) => [l.id, l]));
const st = Object.assign({ sel: "sd-finetune-flow", loss: "sd-finetune-flow", scale: "lin" }, readState());

function group(id) {
  if (id.startsWith("pc-")) return "CNVAE pixel";
  if (/^sd-(frozen|finetune)$/.test(id)) return "Autoencodeurs SD";
  if (id.startsWith("sd-finetune-") && !/flow$|regression$/.test(id)) return "Générateurs sur latents SD affinés";
  if (id.startsWith("sd-")) return "Condition pixel, latents SD";
  return id.startsWith("ref") ? "Latents ref" : "Latents noise0.3";
}

function fillSelect(sel, items, value) {
  const groups = [...new Set(items.map((i) => group(i.id)))];
  sel.replaceChildren(...groups.map((g) => el("optgroup", { label: g },
    items.filter((i) => group(i.id) === g).map((i) => el("option", { value: i.id, text: i.label })))));
  sel.value = value;
}

function renderSelection() {
  const s = SEL[st.sel] || D.selection[0];
  st.sel = s.id;
  $("#selrun").value = s.id;
  const best = s.points.find((p) => p.best_loss);
  const vlines = [{ x: s.selected, label: "retenu" }];
  if (best) vlines.push({ x: best.epoch, label: "meilleure perte", dash: true, dy: best.epoch === s.selected ? 14 : 0 });
  const xl = "Époque";
  lineChart($("#seldice"), { series: [{ name: "Dice", cls: "s-main", dots: true, points: s.points.map((p) => [p.epoch, p.dice]) }],
    xLabel: xl, yLabel: "Dice", vlines, readout: $("#seldice-r") });
  lineChart($("#selinv"), {
    series: [{ name: "brutes", cls: "s-main", dots: true, points: s.points.map((p) => [p.epoch, p.inv_raw]) },
      { name: "post", cls: "s-dash", dots: true, points: s.points.map((p) => [p.epoch, p.inv_post]) }],
    xLabel: xl, yLabel: "Tranches invalides", vlines, readout: $("#selinv-r"), fmtY: (v) => fmt(v, Number.isInteger(v) ? 0 : 1), height: 220 });
  const sp = s.points.find((p) => p.epoch === s.selected);
  $("#status").textContent = `${s.label} : ${s.points.length} checkpoints évalués ; retenu à l'époque ${s.selected} ` +
    `(Dice ${fmt(sp.dice)}, ${sp.inv_raw} / ${sp.inv_post} tranches invalides). Source : ${s.source}.`;
  $("#seltable thead").replaceChildren(el("tr", {}, ["Époque", "Dice", "Invalides brutes", "Invalides post", "AV brute (%)", ""].map((h, i) =>
    el("th", { scope: "col", class: i && i < 5 ? "num" : null, text: h }))));
  $("#seltable tbody").replaceChildren(...s.points.map((p) => el("tr", { class: p.epoch === s.selected ? "current" : null },
    el("td", { class: "num", text: p.epoch }), el("td", { class: "num", text: fmt(p.dice) }),
    el("td", { class: "num", text: p.inv_raw }), el("td", { class: "num", text: p.inv_post }), el("td", { class: "num", text: fmt(p.av_raw) }),
    el("td", { text: [p.epoch === s.selected ? "retenu" : "", p.best_loss ? "meilleure perte de validation" : ""].filter(Boolean).join(", ") }))));
}

function renderLoss() {
  const l = LOSS[st.loss] || D.losses[0];
  st.loss = l.id;
  $("#lossrun").value = l.id;
  for (const b of $$("#scale button")) b.setAttribute("aria-pressed", String(b.dataset.v === st.scale));
  const every = l.train_kind === "step" ? Math.round((l.train[1][0] - l.train[0][0]) * l.steps_per_epoch) : null;
  $("#trainkind").textContent = l.train_kind === "step" ? `entraînement, un point tous les ${every} pas` : "entraînement, moyenne par époque";
  lineChart($("#loss"), {
    series: [{ name: "validation", cls: "s-main", points: l.val.map((v, e) => [e, v]) },
      { name: "entraînement", cls: "s-thin", points: l.train }],
    xLabel: "Époque", yLabel: "Perte", log: st.scale === "log", vlines: [{ x: l.best, label: "meilleure perte" }],
    readout: $("#loss-r"), fmtY: (v) => (Math.abs(v) >= 100 ? fmt(v, 0) : Math.abs(v) >= 1 ? fmt(v, 2) : fmt(v, 3)), height: 300 });
  $("#losscap").textContent = `${l.label}. ${l.val.length} époques, ${l.steps_per_epoch} pas par époque ; perte de validation minimale ` +
    `${fmt(l.val[l.best], 1)} à l'époque ${l.best}, finale ${fmt(l.val[l.val.length - 1], 1)}. Source : ${l.source}.` +
    (st.scale === "log" && l.train.some((p) => p[1] <= 0) ? " Les valeurs négatives ou nulles ne sont pas tracées en échelle logarithmique." : "");
}

function update() {
  renderSelection();
  renderLoss();
  writeState(st);
}

function init() {
  fillSelect($("#selrun"), D.selection, st.sel);
  fillSelect($("#lossrun"), D.losses, st.loss);
  $("#selrun").addEventListener("change", (e) => { st.sel = e.target.value; update(); });
  $("#lossrun").addEventListener("change", (e) => { st.loss = e.target.value; update(); });
  for (const b of $$("#scale button")) b.addEventListener("click", () => { st.scale = b.dataset.v; update(); });
  for (const b of $$(".link")) b.addEventListener("click", copyLink);
  update();
}
init();
