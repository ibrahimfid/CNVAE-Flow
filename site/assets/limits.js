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
  $("#jsononly").textContent = `${D.meta.json_only} valeurs des tableaux de validation (Dice par classe, Dice post-traité, AV) sont lues dans les JSON ` +
    `de ~/notes sans équivalent dans results.md ; elles sont soulignées en pointillé. Les ${D.meta.compared} autres comparaisons avec results.md ne montrent aucun écart.`;
}
init();
