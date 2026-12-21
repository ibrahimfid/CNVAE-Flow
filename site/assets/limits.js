"use strict";

// Test models compared with the reference pixel CNVAE; values from models.json
const GAP_IDS = ["test-sd-flow-8", "test-sd-flow-1", "test-sd-regression", "test-sd-diffusion-8", "test-sd-flow-sd-8",
  "test-latent-cnvae", "test-sd-pix2rep-8", "test-noise0.3-flow-8", "test-noise0.3-regression"];

function init() {
  const ref = REF.test;
  const lo = Number(F.cnvae_lo), hi = Number(F.cnvae_hi);
  const rows = GAP_IDS.map((id) => byId[id]);
  const under = rows.filter((r) => Math.abs(r.dice - ref.dice) < 1);
  $("#gaptext").textContent =
    `Sur le test, ${under.length} des ${rows.length} modèles latents ci-dessous ont un Dice à moins d'un point du CNVAE pixel de référence ` +
    `(${fmt(ref.dice)}). L'étendue des runs CNVAE pixel non échoués est de ${fmt(hi - lo)} point (${fmt(lo)} à ${fmt(hi)}), ` +
    `pour une seule graine de chaque modèle latent : ces écarts ne permettent pas de classer les modèles sur le Dice. ` +
    `Les écarts de validité, en nombre de tranches invalides, sont plus nets.`;
  $("#gapcap").textContent = `Test, ${fact("test_slices")} tranches. Référence : ${ref.label}, époque ${ref.epoch}. ` +
    `« Dans l'étendue » : Dice compris entre ${fmt(lo)} et ${fmt(hi)}.`;
  $("#gaps thead").replaceChildren(el("tr", {},
    el("th", { scope: "col", text: "Modèle" }), el("th", { scope: "col", class: "num" }, term("Dice", "dice")),
    el("th", { scope: "col", class: "num", text: "Écart à la réf." }), el("th", { scope: "col", text: "Dans l'étendue CNVAE" }),
    el("th", { scope: "col", class: "num" }, term("Invalides brutes", "invalid")), el("th", { scope: "col", class: "num" }, term("Invalides post", "post"))));
  $("#gaps tbody").replaceChildren(
    el("tr", { class: "ref" }, el("td", { text: ref.label + " (référence)" }), el("td", { class: "num", text: fmt(ref.dice) }),
      el("td", { class: "num na", text: "–" }), el("td", { text: "oui" }),
      el("td", { class: "num", text: ref.inv_raw }), el("td", { class: "num", text: ref.inv_post })),
    ...rows.map((r) => el("tr", {}, el("td", { text: r.label }), el("td", { class: "num", text: fmt(r.dice) }),
      el("td", { class: "num", text: fmtSigned(r.dice - ref.dice) }), el("td", { text: r.dice >= lo && r.dice <= hi ? "oui" : "non" }),
      el("td", { class: "num" + (r.inv_raw == null ? " na" : ""), text: r.inv_raw ?? "–" }),
      el("td", { class: "num" + (r.inv_post == null ? " na" : ""), text: r.inv_post ?? "–" }))));
  uncertaintyLimits();
  $("#jsononly").textContent = `${D.meta.json_only} valeurs des tableaux de validation (Dice par classe, Dice post-traité, AV) sont lues dans les JSON ` +
    `de ~/notes sans équivalent dans results.md ; elles sont soulignées en pointillé. Les ${D.meta.compared} autres comparaisons avec results.md ne montrent aucun écart.`;
}
// Review of the most uncertain slices, and slices without any valid sample, from D.uncertainty and D.models
function uncertaintyLimits() {
  const U = D.uncertainty, n = U.slices, k10 = Math.round(n / 10), k20 = Math.round(n / 5);
  const scores = ["entropy", "mutual information", "disagreement"];
  const range = (vals) => `${fmt(Math.min(...vals), 1)} à ${fmt(Math.max(...vals), 1)} %`;
  const at = (k) => U.models.flatMap((m) => scores.map((s) => m.review[s][k]));
  const oracle = (k) => U.models.map((m) => m.review.oracle[k]);
  $("#reviewtext").textContent =
    `Sur la validation, revoir les ${k10} tranches les plus incertaines (10 %) couvre ${range(at(k10))} des pixels erronés selon le modèle et le score, ` +
    `contre ${fmt((100 * k10) / n, 1)} % au hasard et ${range(oracle(k10))} dans l'ordre idéal. À 20 % (${k20} tranches) : ${range(at(k20))}, ` +
    `contre ${fmt((100 * k20) / n, 1)} % et ${range(oracle(k20))}. Le tri par incertitude fait mieux que le hasard, mais reste loin de l'ordre idéal.`;

  const S = D.sampling, names = Object.keys(S.labels);
  const pick = (split, name, k, rule) => D.models.find((r) => r.split === split && r.samples === k && r.rule === rule &&
    r.label.startsWith(S.labels[name] + ","));
  const testKs = [...new Set([8, S.K])];
  const ks = [...new Set(D.models.filter((r) => r.split === "val" && r.no_valid != null).map((r) => r.samples))].sort((a, b) => a - b);
  $("#novalid thead").replaceChildren(el("tr", {}, el("th", { scope: "col", text: "Modèle" }),
    ...ks.map((k) => el("th", { scope: "col", class: "num", text: `Validation, K = ${k}` })),
    ...testKs.flatMap((k) => [el("th", { scope: "col", class: "num", text: `Test, K = ${k}` }),
      el("th", { scope: "col", class: "num" }, term(`Invalides brutes, test, K = ${k}`, "invalid"))])));
  $("#novalid tbody").replaceChildren(...names.map((name) => {
    const rule = S.retained_rule[name];
    return el("tr", {}, el("td", { text: `${S.labels[name]} (${rule})` }),
      ...ks.map((k) => { const r = pick("val", name, k, rule); return el("td", { class: "num", text: r ? r.no_valid : "–" }); }),
      ...testKs.flatMap((k) => { const t = pick("test", name, k, rule);
        return [el("td", { class: "num", text: t ? t.no_valid : "–" }), el("td", { class: "num", text: t ? t.inv_raw : "–" })]; }));
  }));
  $("#novalidcap").textContent = `Nombre de tranches dont aucun des K échantillons n'est valide (validation : ${fact("val_slices")} tranches ; ` +
    `test : ${fact("test_slices")}). Il ne dépend pas de la règle, seulement des échantillons. Invalides brutes : avec la règle retenue du modèle. K retenu sur la validation : ${S.K}.`;
}

init();
