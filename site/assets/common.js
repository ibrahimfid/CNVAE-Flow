"use strict";

const D = window.SITE_DATA;
const F = D.facts;
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];

function el(tag, attrs = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === "class") e.className = v;
    else if (k === "text") e.textContent = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) if (c != null) e.append(c);
  return e;
}

// Display numbers in French (decimal comma, narrow space for thousands)
function fmt(v, digits = 2) {
  if (v == null) return "–";
  return v.toLocaleString("fr-FR", { minimumFractionDigits: digits, maximumFractionDigits: digits });
}
function fmtSigned(v, digits = 2) {
  if (v == null) return "–";
  const s = fmt(Math.abs(v), digits);
  return (v > 0 ? "+" : v < 0 ? "−" : "±") + s;
}
function fact(key) {
  const v = F[key];
  return /^\d+\.\d+$/.test(v) ? v.replace(".", ",") : v;
}

const CLASSES = [
  { key: "rv", name: "VD (RV)", color: "#4477aa" },
  { key: "myo", name: "Myocarde (MYO)", color: "#228833" },
  { key: "lv", name: "VG (LV)", color: "#ee6677" },
];
const ERR_COLOR = "#ccbb44";
const RULES = ["moyenne", "moyenne des valides", "plus proche valide", "un échantillon"];

const TIPS = {
  dice: () => `Coefficient de Dice 3D par volume (fond exclu), moyenné sur les volumes ; « Dice » est la moyenne des trois classes VD, MYO et VG. Test : ${fact("test_volumes")} volumes complets. Validation : ${fact("val_volumes")} volumes partiels de ${fact("val_min")} à ${fact("val_max")} tranches ; les valeurs des deux splits ne sont pas comparables.`,
  rv: () => "Dice 3D du ventricule droit, mêmes conventions que le Dice moyen.",
  myo: () => "Dice 3D du myocarde, mêmes conventions que le Dice moyen.",
  lv: () => "Dice 3D du ventricule gauche, mêmes conventions que le Dice moyen.",
  dice_post: () => "Dice moyen après post-traitement, calculé contre la vérité terrain non traitée.",
  av: () => "Validité anatomique : pourcentage de tranches sans aucune violation selon AnatomicalValidityChecker (trou, plusieurs composantes d'une classe, VD séparé du myocarde, contact VG–VD, contact VG–fond). Calculée par tranche.",
  invalid: () => "Nombre de tranches qui présentent au moins une violation anatomique.",
  post: () => "Post-traitement du masque discrétisé, tranche par tranche : on garde la plus grande composante 8-connexe de VD, MYO et VG, puis on bouche les trous de leur union. Les règles de contact et de connexion ne sont pas corrigées.",
  ms: () => `Médiane du temps par batch complet de ${fact("batch")} tranches sur MPS (Apple M4), après un batch de chauffe, transfert des étiquettes sur le CPU compris. Le second nombre inclut l'encodage SD de l'IRM (environ ${fact("sd_enc_ms")} ms par batch). Modèles retenus : mesuré sur le test par un script séparé. Lignes des règles d'échantillonnage : mesuré dans le run des règles, contrôle d'AnatomicalValidityChecker compris ; à ne comparer qu'entre les règles d'un même modèle.`,
  samples: () => `K : nombre d'échantillons par tranche, ${fact("steps")} pas d'intégration chacun, décodés séparément. « 1 » pour un modèle déterministe ou un seul échantillon.`,
  rule: () => "Règle d'échantillonnage, appliquée aux K mêmes échantillons. Moyenne : argmax de la moyenne des probabilités softmax. Moyenne des valides : même chose sur les seuls échantillons anatomiquement valides. Plus proche valide : l'échantillon valide le plus proche (L1) de la moyenne des probabilités. Les deux dernières reviennent à la moyenne quand aucun échantillon n'est valide ; la validité est jugée sans la vérité terrain.",
  entropy: () => `Entropie de la moyenne des probabilités des ${D.uncertainty.K} échantillons, H(p̄) = −Σ p̄ log p̄, en nats ; de 0 (tous les échantillons certains et d'accord) à ln 4 ≈ 1,39 (quatre classes équiprobables). Elle mélange le désaccord entre échantillons et l'incertitude propre à chacun.`,
  mi: () => "Information mutuelle : entropie de la moyenne moins moyenne des entropies des échantillons. Seule la part due au désaccord entre échantillons reste ; elle est nulle si tous donnent les mêmes probabilités.",
  disagreement: () => `Désaccord : 1 − n / ${D.uncertainty.K}, où n est le nombre d'échantillons qui donnent l'étiquette la plus fréquente. Avec ${D.uncertainty.K} échantillons il prend peu de valeurs, et il est nul partout où les échantillons s'accordent, qu'ils aient raison ou non.`,
  auroc: () => "Aire sous la courbe ROC de la carte d'incertitude prise comme détecteur des pixels erronés : probabilité qu'un pixel erroné tiré au hasard soit plus incertain qu'un pixel correct tiré au hasard. 50 % : pas mieux que le hasard ; 100 % : séparation parfaite. Sur tous les pixels, le fond loin du cœur, sans erreur ni incertitude, la gonfle ; d'où la seconde valeur, restreinte à la région où une erreur est possible.",
  ece: () => `Erreur de calibration attendue : les pixels sont répartis en ${D.uncertainty.bins} intervalles de confiance de même largeur (confiance : probabilité de la classe prédite) ; dans chacun on compare la confiance moyenne à la part de pixels corrects, et on moyenne ces écarts pondérés par le nombre de pixels. 0 : confiance égale à la justesse observée.`,
  review: () => "On trie les tranches de la plus incertaine à la moins incertaine et on trace la part de tous les pixels erronés du split contenue dans les x % premières, comme si un expert relisait ces tranches. Hasard : diagonale. Ordre idéal : tranches triées par leur nombre réel de pixels erronés, inconnu en pratique ; c'est la borne supérieure.",
  no_valid: () => "Nombre de tranches dont aucun des K échantillons n'est valide. Les règles de filtrage n'y peuvent rien : elles reviennent à la moyenne.",
  epoch: () => "Époque du checkpoint, comptée à partir de 0. Modèles latents : règle pré-enregistrée sur la validation (Dice le plus élevé, puis le moins de tranches invalides après post-traitement, puis l'époque la plus précoce). CNVAE pixel : meilleure perte de validation.",
  seed: () => "Graine d'entraînement. Les modèles latents d'un même run partagent la graine de l'autoencodeur.",
  split: () => `Test : ${fact("test_slices")} tranches, ${fact("test_volumes")} volumes complets, une évaluation par modèle retenu. Validation : ${fact("val_slices")} tranches tirées par tranche, qui partagent des patients avec l'entraînement ; valeurs optimistes.`,
  machine: () => "Machine d'entraînement : Mac (Apple M4, MPS) ou PC (RTX 3080, CUDA).",
};

const METRICS = [
  { key: "dice", label: "Dice", digits: 2, better: "high", tip: "dice", scale: [0, 100] },
  { key: "rv", label: "VD", digits: 2, better: "high", tip: "rv", scale: [0, 100], cls: "rv" },
  { key: "myo", label: "MYO", digits: 2, better: "high", tip: "myo", scale: [0, 100], cls: "myo" },
  { key: "lv", label: "VG", digits: 2, better: "high", tip: "lv", scale: [0, 100], cls: "lv" },
  { key: "dice_post", label: "Dice post", digits: 2, better: "high", tip: "dice_post", scale: [0, 100] },
  { key: "av_raw", label: "AV brute (%)", short: "AV brute", digits: 2, better: "high", tip: "av", scale: [0, 100] },
  { key: "inv_raw", label: "Invalides brutes", short: "Inv. brutes", digits: 0, better: "low", tip: "invalid" },
  { key: "av_post", label: "AV post (%)", short: "AV post", digits: 2, better: "high", tip: "post", scale: [0, 100] },
  { key: "inv_post", label: "Invalides post", short: "Inv. post", digits: 0, better: "low", tip: "post" },
  { key: "no_valid", label: "Sans échantillon valide", short: "Sans valide", digits: 0, better: "low", tip: "no_valid" },
  { key: "ms", label: "ms / batch", digits: 0, better: "low", tip: "ms", log: true },
];
function fmtMetric(m, v) {
  if (m.key === "ms" && v != null && !Number.isInteger(v)) return fmt(v, 1);
  return fmt(v, m.digits);
}

function term(text, tipKey) {
  return el("span", { class: "term", tabindex: "0", "data-tip": tipKey, text });
}

// Tooltips: hover or keyboard focus on any [data-tip]
(function () {
  const tip = el("div", { id: "tooltip", role: "tooltip", hidden: true });
  let owner = null;
  function show(t) {
    const key = t.dataset.tip;
    tip.textContent = TIPS[key] ? TIPS[key]() : key;
    tip.hidden = false;
    owner = t;
    t.setAttribute("aria-describedby", "tooltip");
    const r = t.getBoundingClientRect();
    const w = tip.offsetWidth;
    const left = Math.min(window.scrollX + r.left, window.scrollX + document.documentElement.clientWidth - w - 8);
    tip.style.left = Math.max(8, left) + "px";
    tip.style.top = window.scrollY + r.bottom + 6 + "px";
  }
  function hide() {
    tip.hidden = true;
    if (owner) owner.removeAttribute("aria-describedby");
    owner = null;
  }
  document.addEventListener("DOMContentLoaded", () => document.body.append(tip));
  for (const [on, off] of [["mouseover", "mouseout"], ["focusin", "focusout"]]) {
    document.addEventListener(on, (e) => { const t = e.target.closest?.("[data-tip]"); if (t) show(t); });
    document.addEventListener(off, (e) => { if (e.target.closest?.("[data-tip]")) hide(); });
  }
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") hide(); });
})();

// Theme: light by default, choice kept in localStorage
function setTheme(t, persist) {
  document.documentElement.dataset.theme = t;
  if (persist) try { localStorage.setItem("theme", t); } catch (e) { /* file:// may forbid storage */ }
  const b = $("#theme");
  if (b) {
    b.textContent = t === "dark" ? "Thème clair" : "Thème sombre";
    b.setAttribute("aria-pressed", "false");
  }
}

// View state in the URL fragment, so that a view can be shared
function readState() {
  return Object.fromEntries(new URLSearchParams(location.hash.slice(1)));
}
function writeState(o) {
  const p = new URLSearchParams();
  for (const [k, v] of Object.entries(o)) if (v !== "" && v != null) p.set(k, v);
  history.replaceState(null, "", "#" + p.toString());
}

function copyLink(button) {
  const done = (ok) => {
    const s = $("#status");
    if (s) s.textContent = ok ? "Lien de la vue copié." : "Copie impossible ; le lien est dans la barre d'adresse.";
  };
  if (navigator.clipboard) navigator.clipboard.writeText(location.href).then(() => done(true), () => done(false));
  else done(false);
}

function downloadCSV(name, header, rows) {
  const esc = (v) => {
    if (v == null) return "";
    const s = String(v);
    return /[",\n;]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
  };
  const text = [header, ...rows].map((r) => r.map(esc).join(",")).join("\n") + "\n";
  const a = el("a", { href: URL.createObjectURL(new Blob([text], { type: "text/csv;charset=utf-8" })), download: name });
  document.body.append(a);
  a.click();
  a.remove();
}

const SPLIT_NAME = { test: "test", val: "validation" };
const byId = Object.fromEntries(D.models.map((r) => [r.id, r]));
const REF = { test: byId["test-cnvae-mac1969"], val: byId["val-cnvae-mac1969"] };

function modelSub(r) {
  const bits = [r.space, r.condition && r.condition !== "IRM" ? "condition : " + r.condition : null].filter(Boolean);
  return bits.join(" · ");
}

// Line chart in SVG. series: [{name, cls, points: [[x, y], ...], dots}], vlines: [{x, label, dash}]
function lineChart(host, { series, xLabel, yLabel, log = false, vlines = [], height = 260, readout, fmtY = (v) => fmt(v, 2) }) {
  host.textContent = "";
  const W = 720, H = height, m = { l: 58, r: 16, t: 14, b: 38 };
  const pts = series.flatMap((s) => s.points);
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]).filter((v) => v != null && (!log || v > 0));
  let [x0, x1] = [Math.min(...xs), Math.max(...xs)];
  if (x0 === x1) { x0 -= 1; x1 += 1; }
  let [y0, y1] = [Math.min(...ys), Math.max(...ys)];
  if (!log) { const pad = (y1 - y0 || Math.abs(y1) || 1) * 0.08; y0 -= pad; y1 += pad; }
  const tf = log ? Math.log10 : (v) => v;
  const X = (v) => m.l + ((v - x0) / (x1 - x0)) * (W - m.l - m.r);
  const Y = (v) => H - m.b - ((tf(v) - tf(y0)) / (tf(y1) - tf(y0) || 1)) * (H - m.t - m.b);
  const ns = "http://www.w3.org/2000/svg";
  const S = (tag, attrs, text) => {
    const e = document.createElementNS(ns, tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    if (text != null) e.textContent = text;
    return e;
  };
  const svg = S("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${yLabel} en fonction de ${xLabel}` });
  for (const t of ticks(y0, y1, log)) {
    svg.append(S("line", { class: "gridline", x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t) }));
    svg.append(S("text", { x: m.l - 6, y: Y(t) + 4, "text-anchor": "end" }, fmtY(t)));
  }
  for (const t of ticks(x0, x1, false)) {
    svg.append(S("line", { class: "axisline", x1: X(t), x2: X(t), y1: H - m.b, y2: H - m.b + 4 }));
    svg.append(S("text", { x: X(t), y: H - m.b + 16, "text-anchor": "middle" }, fmt(t, Number.isInteger(t) ? 0 : 1)));
  }
  svg.append(S("line", { class: "axisline", x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b }));
  svg.append(S("text", { x: (m.l + W - m.r) / 2, y: H - 4, "text-anchor": "middle" }, xLabel));
  svg.append(S("text", { x: 12, y: (m.t + H - m.b) / 2, "text-anchor": "middle", transform: `rotate(-90 12 ${(m.t + H - m.b) / 2})` },
    yLabel + (log ? " (échelle log.)" : "")));
  for (const v of vlines) {
    svg.append(S("line", { class: "vref" + (v.dash ? " dash" : ""), x1: X(v.x), x2: X(v.x), y1: m.t, y2: H - m.b }));
    svg.append(S("text", { class: "vlabel", x: X(v.x) + 4, y: m.t + 10 + (v.dy || 0) }, v.label));
  }
  for (const s of series) {
    const p = s.points.filter((q) => q[1] != null && (!log || q[1] > 0));
    if (!p.length) continue;
    svg.append(S("path", { class: s.cls, d: p.map((q, i) => (i ? "L" : "M") + X(q[0]).toFixed(1) + " " + Y(q[1]).toFixed(1)).join("") }));
    if (s.dots) for (const q of p) svg.append(S("circle", { class: "dot", cx: X(q[0]), cy: Y(q[1]), r: 2.6 }));
  }
  // Readout: nearest x among all series, by pointer or arrow keys
  const xsAll = [...new Set(xs)].sort((a, b) => a - b);
  const guide = S("line", { class: "guide", y1: m.t, y2: H - m.b, visibility: "hidden" });
  const overlay = S("rect", { class: "overlay", x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, tabindex: "0",
    "aria-label": "Parcourir les valeurs avec les flèches gauche et droite" });
  svg.append(guide, overlay);
  let k = -1;
  const showAt = (i) => {
    k = Math.max(0, Math.min(xsAll.length - 1, i));
    const x = xsAll[k];
    guide.setAttribute("x1", X(x)); guide.setAttribute("x2", X(x)); guide.setAttribute("visibility", "visible");
    if (readout) {
      const parts = series.map((s) => {
        const q = s.points.find((p) => p[0] === x);
        return q ? `${s.name} ${fmtY(q[1])}` : null;
      }).filter(Boolean);
      readout.textContent = `${xLabel} ${fmt(x, Number.isInteger(x) ? 0 : 2)} : ${parts.join(" ; ")}`;
    }
  };
  overlay.addEventListener("mousemove", (e) => {
    const r = svg.getBoundingClientRect();
    const x = x0 + ((((e.clientX - r.left) / r.width) * W - m.l) / (W - m.l - m.r)) * (x1 - x0);
    let best = 0;
    xsAll.forEach((v, i) => { if (Math.abs(v - x) < Math.abs(xsAll[best] - x)) best = i; });
    showAt(best);
  });
  overlay.addEventListener("keydown", (e) => {
    if (e.key === "ArrowRight") { showAt(k + 1); e.preventDefault(); }
    if (e.key === "ArrowLeft") { showAt(k < 0 ? xsAll.length - 1 : k - 1); e.preventDefault(); }
  });
  overlay.addEventListener("mouseleave", () => guide.setAttribute("visibility", "hidden"));
  host.append(svg);
}

function ticks(a, b, log) {
  if (log) {
    const out = [];
    for (let e = Math.floor(Math.log10(a)); e <= Math.ceil(Math.log10(b)); e++)
      for (const m of [1, 2, 5]) { const v = m * 10 ** e; if (v >= a && v <= b) out.push(v); }
    return out.length >= 2 ? out : [a, b];
  }
  const span = b - a, raw = span / 5, p = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((s) => s * p).find((s) => span / s <= 6);
  const out = [];
  for (let v = Math.ceil(a / step) * step; v <= b + 1e-9; v += step) out.push(Math.round(v * 1e6) / 1e6);
  return out;
}

document.addEventListener("DOMContentLoaded", () => {
  const b = $("#theme");
  if (b) {
    setTheme(document.documentElement.dataset.theme || "light");
    b.addEventListener("click", () => setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark", true));
  }
  for (const e of $$("[data-fact]")) e.textContent = fact(e.dataset.fact);
  const meta = $("#meta");
  if (meta) meta.textContent = `Données : results.md et JSON de ~/notes (commit ${D.meta.notes_commit}), dépôt au commit ${D.meta.repo_commit}. ` +
    `${D.meta.compared} valeurs contrôlées contre results.md, aucun écart ; ${D.meta.json_only} valeurs lues dans les JSON sans équivalent dans results.md (soulignées en pointillé dans les tableaux).`;
});
