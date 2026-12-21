"use strict";

// AUROC, ECE and slice-review curves of the generators (validation), from D.uncertainty
(function () {
  const U = D.uncertainty;
  const SCORES = [["entropy", "Entropie"], ["mutual information", "Information mutuelle"], ["disagreement", "Désaccord"]];
  // View state shared with seg.js (st, save), so that the URL keeps both
  const ust = st;
  ust.rm = ust.rm || U.models[0].key;
  ust.rs = ust.rs || "entropy";

  for (const e of $$(".unc-k")) e.textContent = U.K;
  for (const e of $$(".unc-n")) e.textContent = U.slices;
  $("#udefs").append(
    el("dt", { text: "Entropie" }), el("dd", { text: TIPS.entropy() }),
    el("dt", { text: "Information mutuelle" }), el("dd", { text: TIPS.mi() }),
    el("dt", { text: "Désaccord" }), el("dd", { text: TIPS.disagreement() }),
    el("dt", { text: "AUROC" }), el("dd", { text: TIPS.auroc() }),
    el("dt", { text: "ECE" }), el("dd", { text: TIPS.ece() }),
    el("dt", { text: "Courbe de revue" }), el("dd", { text: TIPS.review() }));

  const head = (cols) => el("tr", {}, cols.map((c, i) => el("th", { scope: "col", class: i ? "num" : null, text: c })));
  $("#auroc thead").replaceChildren(head(["Modèle", ...SCORES.map((s) => s[1] + ", tous les pixels"), ...SCORES.map((s) => s[1] + ", région")]));
  $("#auroc tbody").replaceChildren(...U.models.map((m) => el("tr", {}, el("td", { text: m.label }),
    ...SCORES.map(([k]) => el("td", { class: "num", text: fmt(m.auroc[k], 1) })),
    ...SCORES.map(([k]) => el("td", { class: "num", text: fmt(m.auroc_region[k], 1) })))));
  $("#ece thead").replaceChildren(head(["Modèle", `Moyenne de ${U.K}, tous les pixels`, "1 échantillon, tous les pixels",
    `Moyenne de ${U.K}, région`, "1 échantillon, région"]));
  $("#ece tbody").replaceChildren(...U.models.map((m) => el("tr", {}, el("td", { text: m.label }),
    ...["mean of 16", "1 sample", "mean of 16, region", "1 sample, region"].map((k) => el("td", { class: "num", text: fmt(m.ece[k], 2) })))));

  $("#revmodel").append(...U.models.map((m) => el("option", { value: m.key, text: m.label })));
  $("#revscore").append(...SCORES.map(([k, l]) => el("option", { value: k, text: l })));

  function render() {
    const m = U.models.find((x) => x.key === ust.rm) || U.models[0];
    ust.rm = m.key;
    $("#revmodel").value = m.key;
    $("#revscore").value = ust.rs;
    const n = U.slices, x = (i) => (100 * i) / n;
    const curve = (c) => c.map((v, i) => [x(i), v]);
    lineChart($("#review"), {
      series: [{ name: "tri par incertitude", cls: "s-main", points: curve(m.review[ust.rs]) },
        { name: "ordre idéal", cls: "s-dash", points: curve(m.review.oracle) },
        { name: "hasard", cls: "s-thin", points: m.review.oracle.map((_, i) => [x(i), x(i)]) }],
      xLabel: "Tranches revues (%)", yLabel: "Pixels erronés couverts (%)", readout: $("#review-r"),
      fmtY: (v) => fmt(v + 0, 1), height: 300 });
    const at = (c, p) => c[Math.round((p * n) / 100)];
    const score = SCORES.find((s) => s[0] === ust.rs)[1].toLowerCase();
    $("#revcap").textContent = `${m.label} ; score d'une tranche : somme de la carte « ${score} ». En revoyant les ${Math.round(n / 10)} tranches ` +
      `(10 %) les plus incertaines, on couvre ${fmt(at(m.review[ust.rs], 10), 1)} % des ${fmt(m.error_pixels, 0)} pixels erronés, ` +
      `contre ${fmt(x(Math.round(n / 10)), 1)} % au hasard et ${fmt(at(m.review.oracle, 10), 1)} % dans l'ordre idéal ; ` +
      `à 20 % : ${fmt(at(m.review[ust.rs], 20), 1)} %, ${fmt(x(Math.round(n / 5)), 1)} % et ${fmt(at(m.review.oracle, 20), 1)} %.`;
    save();
  }
  $("#revmodel").addEventListener("change", (e) => { ust.rm = e.target.value; render(); });
  $("#revscore").addEventListener("change", (e) => { ust.rs = e.target.value; render(); });
  render();
})();
