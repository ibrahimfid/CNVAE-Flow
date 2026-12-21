"use strict";

const SEG = D.slices;
const N = SEG.size;
const U = D.uncertainty;
const st = Object.assign({ s: String(SEG.slices[0].idx), v: "raw", op: "55", uop: "70", z: "1", cx: String(N / 2), cy: String(N / 2), m: SEG.models[0].key, x: "50" }, readState());
const RGB = CLASSES.map((c) => [1, 3, 5].map((i) => parseInt(c.color.slice(i, i + 2), 16)));
const ERR = [1, 3, 5].map((i) => parseInt(ERR_COLOR.slice(i, i + 2), 16));

function bytes(b64) { return Uint8Array.from(atob(b64), (c) => c.charCodeAt(0)); }
function unpack(b64) {
  const p = bytes(b64), out = new Uint8Array(N * N);
  for (let i = 0; i < p.length; i++) for (let k = 0; k < 4; k++) out[4 * i + k] = (p[i] >> (2 * k)) & 3;
  return out;
}
const cache = new Map();
function decoded(s) {
  if (!cache.has(s.idx)) {
    const pred = {};
    for (const m of SEG.models) pred[m.key] = { raw: unpack(s.pred[m.key].raw.mask), post: unpack(s.pred[m.key].post.mask) };
    cache.set(s.idx, { scan: bytes(s.scan), gt: unpack(s.gt), pred });
  }
  return cache.get(s.idx);
}
// Uncertainty maps: entropy quantised on U.levels levels (4 bits per pixel), errors of the mean of U.K samples
function unpack4(b64) {
  const p = bytes(b64), out = new Uint8Array(N * N);
  for (let i = 0; i < p.length; i++) { out[2 * i] = p[i] & 15; out[2 * i + 1] = p[i] >> 4; }
  return out;
}
const ucache = new Map();
function udecoded(s) {
  if (!ucache.has(s.idx)) {
    const m = {};
    for (const [key, v] of Object.entries(U.maps[s.idx])) m[key] = { entropy: unpack4(v.entropy), err: unpack(v.err) };
    ucache.set(s.idx, m);
  }
  return ucache.get(s.idx);
}
// Magma, restricted to [0.2, 1] so that low levels stay visible on the MRI
const MAGMA = ["#3b0f70", "#641a80", "#8c2981", "#b73779", "#de4968", "#f7705c", "#fe9f6d", "#fecf92", "#fcfdbf"]
  .map((c) => [1, 3, 5].map((i) => parseInt(c.slice(i, i + 2), 16)));
function magma(t) {
  const x = Math.max(0, Math.min(1, t)) * (MAGMA.length - 1), i = Math.min(MAGMA.length - 2, Math.floor(x)), f = x - i;
  return MAGMA[i].map((v, k) => v + f * (MAGMA[i + 1][k] - v));
}
function uimage(d, map, mode) {
  const img = new ImageData(N, N), a = +st.uop / 100;
  for (let i = 0; i < N * N; i++) {
    let c = [d.scan[i], d.scan[i], d.scan[i]];
    if (mode === "entropy" && map[i]) { const m = magma(map[i] / U.levels); c = c.map((v, k) => (1 - a) * v + a * m[k]); }
    if (mode === "err" && map[i]) c = ERR;
    img.data.set([c[0], c[1], c[2], 255], 4 * i);
  }
  return img;
}

const current = () => SEG.slices.find((s) => String(s.idx) === st.s) || SEG.slices[0];

// Render a 128 x 128 image: scan, then class colours (mode "mask") or error pixels (mode "diff")
function image(d, labels, mode) {
  const img = new ImageData(N, N), a = +st.op / 100;
  for (let i = 0; i < N * N; i++) {
    let c = [d.scan[i], d.scan[i], d.scan[i]];
    if (mode === "mask" && labels && labels[i]) c = c.map((v, k) => (1 - a) * v + a * RGB[labels[i] - 1][k]);
    if (mode === "diff" && labels[i] !== d.gt[i]) c = ERR;
    img.data.set([c[0], c[1], c[2], 255], 4 * i);
  }
  return img;
}
const scratch = el("canvas", { width: N, height: N });
function draw(canvas, img, clip) {
  scratch.getContext("2d").putImageData(img, 0, 0);
  const ctx = canvas.getContext("2d"), W = canvas.width, z = +st.z, w = N / z;
  const sx = Math.max(0, Math.min(N - w, +st.cx - w / 2)), sy = Math.max(0, Math.min(N - w, +st.cy - w / 2));
  ctx.imageSmoothingEnabled = false;
  ctx.save();
  if (clip) { ctx.beginPath(); ctx.rect(clip[0] * W, 0, (clip[1] - clip[0]) * W, W); ctx.clip(); }
  ctx.drawImage(scratch, sx, sy, w, w, 0, 0, W, W);
  ctx.restore();
}

// Zoom and pan shared by every canvas
function attachNav(canvas) {
  let drag = null;
  canvas.addEventListener("pointerdown", (e) => { drag = { x: e.clientX, y: e.clientY, cx: +st.cx, cy: +st.cy }; canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener("pointermove", (e) => {
    if (!drag) return;
    const k = N / +st.z / canvas.getBoundingClientRect().width;
    st.cx = String(clampC(drag.cx - (e.clientX - drag.x) * k));
    st.cy = String(clampC(drag.cy - (e.clientY - drag.y) * k));
    paint();
  });
  canvas.addEventListener("pointerup", () => { drag = null; save(); });
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    const r = canvas.getBoundingClientRect(), w = N / +st.z;
    const px = +st.cx - w / 2 + ((e.clientX - r.left) / r.width) * w, py = +st.cy - w / 2 + ((e.clientY - r.top) / r.height) * w;
    st.z = String(Math.max(1, Math.min(4, +st.z + (e.deltaY < 0 ? 1 : -1))));
    st.cx = String(clampC(px)); st.cy = String(clampC(py));
    paint(); save();
  }, { passive: false });
}
function clampC(c) { const h = N / +st.z / 2; return Math.max(h, Math.min(N - h, c)); }

function dice(d) { return d.map((v) => (v == null ? "–" : fmt(v, 1))).join(" / "); }

function buildGrid() {
  const grid = $("#grid");
  const heads = [["IRM", null], ["Référence", "gt"], ...SEG.models.map((m) => [m.short, m.key])];
  grid.replaceChildren();
  for (const row of ["mask", "diff"]) {
    if (row === "diff") grid.append(el("div", { class: "rowlabel", text: "Différences avec la référence" }));
    for (const [label, key] of heads) {
      const fig = el("figure", {});
      if (row === "mask") fig.append(el("div", { class: "head", text: label }));
      if (row === "diff" && (key === null || key === "gt")) { grid.append(el("div")); continue; }
      const c = el("canvas", { width: 384, height: 384, "data-row": row, "data-key": key ?? "scan",
        "aria-label": `${label}, ${row === "mask" ? "classes" : "différences"}` });
      attachNav(c);
      fig.append(c, el("figcaption", { "data-cap": `${row}:${key ?? "scan"}` }));
      grid.append(fig);
    }
  }
}

function buildUGrid() {
  const grid = $("#ugrid");
  grid.replaceChildren();
  for (const row of ["entropy", "err"]) {
    grid.append(el("div", { class: "rowlabel", text: row === "entropy" ? "Entropie de la moyenne, superposée à l'IRM" : `Erreurs de la moyenne de ${U.K} échantillons` }));
    for (const m of U.models) {
      const fig = el("figure", {});
      if (row === "entropy") fig.append(el("div", { class: "head", text: m.label }));
      const c = el("canvas", { width: 384, height: 384, "data-row": row, "data-key": m.key,
        "aria-label": `${m.label}, ${row === "entropy" ? "entropie" : "erreurs"}` });
      attachNav(c);
      fig.append(c, el("figcaption", { "data-ucap": `${row}:${m.key}` }));
      grid.append(fig);
    }
  }
  const stops = Array.from({ length: 9 }, (_, i) => `rgb(${magma(i / 8).map(Math.round).join(",")}) ${(100 * i) / 8}%`);
  $("#ulegend").replaceChildren(
    el("span", {}, el("span", { class: "ramp", style: `background:linear-gradient(to right, ${stops.join(", ")})`, "aria-hidden": "true" }),
      `entropie, de ${fmt(U.hmax / U.levels / 2, 2)} à ${fmt(U.hmax, 2)} nats (ln 4)`),
    el("span", {}, el("span", { class: "swatch", style: `background:${ERR_COLOR}` }), "pixel erroné"));
}

function paint() {
  const s = current(), d = decoded(s);
  for (const c of $$("#grid canvas")) {
    const key = c.dataset.key, row = c.dataset.row;
    const labels = key === "scan" ? null : key === "gt" ? d.gt : d.pred[key][st.v];
    draw(c, image(d, labels, row === "diff" ? "diff" : "mask"));
  }
  const um = udecoded(s);
  for (const c of $$("#ugrid canvas")) draw(c, uimage(d, um[c.dataset.key][c.dataset.row], c.dataset.row));
  const cmp = $("#cmp"), x = +st.x / 100;
  draw(cmp, image(d, d.gt, "mask"), [0, x]);
  draw(cmp, image(d, d.pred[st.m][st.v], "mask"), [x, 1]);
  const ctx = cmp.getContext("2d");
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(Math.round(x * cmp.width) - 1, 0, 2, cmp.height);
}

function captions() {
  const s = current();
  for (const f of $$("[data-ucap]")) {
    const [row, key] = f.dataset.ucap.split(":"), m = U.maps[s.idx][key];
    f.textContent = row === "entropy" ? `Maximum ${fmt(m.hmax, 2)} nats`
      : `${fmt(m.wrong, 0)} pixels erronés · ${m.valid ? "valide" : "invalide"}`;
  }
  for (const f of $$("[data-cap]")) {
    const [row, key] = f.dataset.cap.split(":");
    if (key === "scan") f.textContent = `Tranche ${s.idx}, volume ${s.volume}, ${s.ed ? "ED" : "ES"}`;
    else if (key === "gt") f.textContent = s.valid_gt ? "Valide" : "Invalide";
    else {
      const p = s.pred[key][st.v];
      f.textContent = row === "mask" ? `${p.valid ? "Valide" : "Invalide"} · Dice 2D ${dice(p.dice)}` : `${fmt(p.wrong, 0)} pixels différents`;
    }
  }
}

function table() {
  const thead = $("#slices thead");
  thead.replaceChildren(el("tr", {}, el("th", { scope: "col", text: "Tranche" }), el("th", { scope: "col", text: "Volume" }),
    el("th", { scope: "col", text: "Phase" }), el("th", { scope: "col", text: "Tirage" }), el("th", { scope: "col", text: "Référence" }),
    ...SEG.models.map((m) => el("th", { scope: "col", class: "num", text: m.short }))));
  $("#slices tbody").replaceChildren(...SEG.slices.map((s) => {
    const tr = el("tr", { class: "clickable" + (String(s.idx) === st.s ? " current" : ""), tabindex: "0",
      "aria-current": String(s.idx) === st.s ? "true" : null },
      el("td", { class: "num", text: s.idx }), el("td", { class: "num", text: s.volume }), el("td", { text: s.ed ? "ED" : "ES" }),
      el("td", { text: s.random ? "aléatoire" : "résiduelle" }), el("td", { text: s.valid_gt ? "valide" : "inv." }),
      ...SEG.models.map((m) => {
        const p = s.pred[m.key][st.v];
        return el("td", { class: "num" }, p.valid ? "" : el("span", { class: "badge-invalid", text: "inv. " }), fmt(p.wrong, 0));
      }));
    const go = () => { st.s = String(s.idx); update(); };
    tr.addEventListener("click", go);
    tr.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); } });
    return tr;
  }));
}

function save() { writeState(st); }
function update() {
  for (const b of $$("#variant button")) b.setAttribute("aria-pressed", String(b.dataset.v === st.v));
  for (const b of $$("#zoom button")) b.setAttribute("aria-pressed", String(b.dataset.v === st.z));
  $("#slice").value = st.s;
  $("#opacity").value = st.op;
  $("#uopacity").value = st.uop;
  $("#split").value = st.x;
  $("#cmpmodel").value = st.m;
  $("#cmplabel").textContent = SEG.models.find((m) => m.key === st.m).short;
  const s = current();
  $("#status").textContent = `Tranche ${s.idx} (${s.random ? "tirée au hasard" : "résiduelle"}), masques ${st.v === "raw" ? "bruts" : "post-traités"}, zoom ${st.z}×.`;
  paint(); captions(); table(); save();
}

function init() {
  $("#nslices").textContent = SEG.slices.length;
  $("#nrandom").textContent = SEG.slices.filter((s) => s.random).length;
  $("#legend").append(...CLASSES.map((c) => el("span", {}, el("span", { class: "swatch", style: `background:${c.color}` }), c.name)),
    el("span", {}, el("span", { class: "swatch", style: `background:${ERR_COLOR}` }), "pixel différent de la référence"));
  $("#slice").append(...SEG.slices.map((s) => el("option", { value: s.idx,
    text: `${s.idx} · volume ${s.volume} · ${s.ed ? "ED" : "ES"}${s.random ? "" : " · résiduelle"}` })));
  $("#cmpmodel").append(...SEG.models.map((m) => el("option", { value: m.key, text: m.label })));
  $("#models").textContent = "Modèles : " + SEG.models.map((m) => m.label).join(" ; ") + ".";
  const empty = SEG.slices.filter((s) => s.empty_gt).map((s) => s.idx);
  $("#emptygt").textContent = empty.length ? ` ; la référence des tranches ${empty.join(" et ")} ne contient aucune structure` : "";
  buildGrid();
  buildUGrid();
  attachNav($("#cmp"));
  const step = (k) => {
    const i = SEG.slices.findIndex((s) => String(s.idx) === st.s);
    st.s = String(SEG.slices[(i + k + SEG.slices.length) % SEG.slices.length].idx);
    update();
  };
  $("#prev").addEventListener("click", () => step(-1));
  $("#next").addEventListener("click", () => step(1));
  $("#slice").addEventListener("change", (e) => { st.s = e.target.value; update(); });
  for (const b of $$("#variant button")) b.addEventListener("click", () => { st.v = b.dataset.v; update(); });
  for (const b of $$("#zoom button")) b.addEventListener("click", () => { st.z = b.dataset.v; st.cx = String(clampC(+st.cx)); st.cy = String(clampC(+st.cy)); update(); });
  $("#opacity").addEventListener("input", (e) => { st.op = e.target.value; paint(); save(); });
  $("#uopacity").addEventListener("input", (e) => { st.uop = e.target.value; paint(); save(); });
  $("#split").addEventListener("input", (e) => { st.x = e.target.value; paint(); save(); });
  $("#cmpmodel").addEventListener("change", (e) => { st.m = e.target.value; update(); });
  $("#link").addEventListener("click", copyLink);
  update();
}
init();
