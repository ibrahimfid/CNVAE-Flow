"""
Data of the results site. Reads ~/notes/results.md, the validation JSON files of
~/notes, the sampling-rule and uncertainty results of ~/notes/uncertainty, the
TensorBoard event files of the Mac runs, runs/site/slices.npz (written by
export_slices.py) and runs/uncertainty/*.pt (written by val_uncertainty.py), and
writes site/data/*.json and site/data/bundle.js (the same objects, loadable from
file://).

Test values are read from the tables of results.md. Validation values are read
from the JSON files and compared with results.md wherever results.md gives them;
the script stops at the first mismatch and prints the number of comparisons.
Run from the repository root, with .venv activated:
python site/build_data.py
"""
import base64
import glob
import json
import os
import re
import subprocess

import numpy as np
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

NOTES = os.path.expanduser("~/notes")
RUNS = "runs"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
MD = open(os.path.join(NOTES, "results.md")).read().splitlines()
checked = {"md": 0}
verified = set()  # (row id, field) of JSON values found in results.md

def section(*path):
    """Lines under a heading path, e.g. section("Baseline CNVAE seed runs")."""
    start, level = 0, 0
    for title in path:
        for i in range(start, len(MD)):
            m = re.match(r"(#+) (.*)", MD[i])
            if m and m.group(2) == title:
                start, level = i + 1, len(m.group(1))
                break
        else:
            raise KeyError(title)
    end = next((j for j in range(start, len(MD))
                if re.match(r"#+ ", MD[j]) and len(MD[j].split()[0]) <= level), len(MD))
    return MD[start:end]

def cells(line):
    return [c.strip().replace("**", "") for c in line.strip().strip("|").split("|")]

class Table:
    def __init__(self, lines, ffill=0):
        assert set(lines[1].replace("|", "")) <= set("-: "), lines[:2]
        self.header = cells(lines[0])
        self.rows = [cells(l) for l in lines[2:]]
        for prev, r in zip(self.rows, self.rows[1:]):
            for k in range(ffill):
                r[k] = r[k] or prev[k]

    def get(self, key, col):
        """Cell of column @col in the single row matching @key (first column, or a dict; int values match the leading number)."""
        key = key if isinstance(key, dict) else {self.header[0]: key}
        def match(r):
            return all(num(r[self.header.index(k)]) == v if isinstance(v, int) else r[self.header.index(k)] == v
                       for k, v in key.items())
        rows = [r for r in self.rows if match(r)]
        assert len(rows) == 1, (key, len(rows))
        return rows[0][self.header.index(col)]

def tables(lines, ffill=0):
    out, cur = [], []
    for l in lines + [""]:
        if l.startswith("|"):
            cur.append(l)
        elif cur:
            out.append(cur)
            cur = []
    return [Table(t, ffill) for t in out if len(t) > 2]

def num(s):
    m = re.match(r"-?\d+(\.\d+)?", s.strip())
    return None if m is None else (float(m.group()) if m.group(1) else int(m.group()))

def pair(s):
    a, b = s.split("/")
    return num(a), num(b)

def same(value, cell, what, tol=0):
    """Compare a value read from a JSON or event file with a results.md cell, at the precision of the cell."""
    s = re.match(r"-?\d+(\.(\d+))?", cell.strip())
    assert s, (what, cell)
    digits = len(s.group(2) or "")
    got = f"{value:.{digits}f}"
    assert got == s.group() or abs(float(got) - float(s.group())) <= tol + 1e-9, \
        f"{what}: {got} in JSON, {s.group()} in results.md"
    checked["md"] += 1

def r2(x):
    return None if x is None else float(f"{x:.2f}")

def from_json(r):
    """Row values from a val_report.py / val_generators.py entry."""
    d, p = r["dice"], r["dice_post"]
    return {"dice": r2(d[0]), "rv": r2(d[1]), "myo": r2(d[2]), "lv": r2(d[3]), "dice_post": r2(p[0]),
            "av_raw": r2(r["valid"]), "inv_raw": r["invalid"], "av_post": r2(r["valid_post"]), "inv_post": r["invalid_post"]}

def select(candidates):
    """Pre-registered rule: highest validation Dice rounded to 0.01, then fewest invalid after post, then earliest."""
    return min(candidates, key=lambda c: (-round(c["dice"][0], 2), c["invalid_post"], c["epoch"]))

def check_row(row, t, key, cols):
    """Compare the fields of @row with the cells of table @t; @cols maps field to column."""
    for field, col in cols.items():
        cell = t.get(key, col)
        if field == "inv_raw/inv_post":
            a, b = pair(cell)
            same(row["inv_raw"], str(a), f"{row['id']} inv_raw")
            same(row["inv_post"], str(b), f"{row['id']} inv_post")
            verified.update({(row["id"], "inv_raw"), (row["id"], "inv_post")})
        else:
            same(row[field], cell, f"{row['id']} {field}")
            verified.add((row["id"], field))

rows = []
FIELDS = ("id", "label", "family", "space", "condition", "split", "seed", "machine", "epoch", "samples",
          "dice", "rv", "myo", "lv", "dice_post", "av_raw", "inv_raw", "av_post", "inv_post", "ms", "ms_enc",
          "rule", "no_valid", "note", "source")

def add(**kw):
    assert set(kw) <= set(FIELDS), set(kw) - set(FIELDS)
    row = {f: kw.get(f) for f in FIELDS}
    assert row["id"] not in {r["id"] for r in rows}, row["id"]
    rows.append(row)
    return row

SD_SECTION = "Stable Diffusion autoencoder and latent generators (branch `latent-generators`, Mac M4)"

# Pixel-space CNVAE, validation (baseline/*_val.json) and test (results.md)
CNVAE_RUNS = [  # suffix, machine, seed, label in "Validation, per-slice", label in "Baseline CNVAE seed runs"
    ("", "Mac", 1969, "CNVAE, Mac seed 1969", "Mac, seed 1969"),
    ("-gpu1969", "PC", 1969, "CNVAE, PC seed 1969", "PC, seed 1969"),
    ("-s1", "PC", 1, "CNVAE, PC seed 1", "PC, seed 1"),
    ("-s1-rerun", "PC", 1, "CNVAE, PC seed 1 rerun", "PC, seed 1 rerun"),
    ("-s2", "PC", 2, "CNVAE, PC seed 2 (diverged)", "PC, seed 2"),
    ("-s2-rerun", "PC", 2, "CNVAE, PC seed 2 rerun", "PC, seed 2 rerun"),
    ("-s3", "PC", 3, "CNVAE, PC seed 3", "PC, seed 3"),
    ("-s4", "PC", 4, "CNVAE, PC seed 4", "PC, seed 4"),
]
t_val = tables(section("Latent seeds with latent noise 0.3, validation only", "Validation, per-slice"))[0]
t_seed = tables(section("Baseline CNVAE seed runs"))[0]
t_test = tables(section(SD_SECTION, "Test: one evaluation per retained model"))[0]
t_mac = tables(section("Pixel-space CNVAE baseline, 200 epochs", "Test set"))[0]
t_post = tables(section("Anatomical validity of the mask autoencoder reconstructions", "Post-processing"))[0]
t_s1 = tables(section("Pixel-space CNVAE baseline, second seed (`-s1`)"))[0]
for suffix, machine, seed, val_label, seed_label in CNVAE_RUNS:
    name = f"pc-4-ws-6420-b-3-cb-1-e200{suffix}"
    j = json.load(open(os.path.join(NOTES, "baseline", f"{name}_val.json")))
    epoch = int(re.search(r"epoch=(\d+)", j["ckpt"]).group(1))
    failed = t_seed.get(seed_label, "Failed") == "yes"
    note = "échec : AV brute de validation < 90 %" if failed else None
    if suffix in ("-s1-rerun", "-s2-rerun"):
        note = "; ".join(x for x in ("relance de la même graine", note) if x)
    raw, post = j["raw"], j["post"]
    r = add(id=f"val-cnvae{suffix or '-mac1969'}", label=f"CNVAE pixel, {machine}, graine {seed}" + (" (relance)" if "rerun" in suffix else ""),
            family="CNVAE pixel", space="pixels", condition="IRM", split="val", seed=seed, machine=machine,
            epoch=epoch, samples=1, dice=r2(raw["dice"][0]), rv=r2(raw["dice"][1]), myo=r2(raw["dice"][2]),
            lv=r2(raw["dice"][3]), dice_post=r2(post["dice"][0]), av_raw=r2(raw["av_slice"]), inv_raw=raw["invalid"],
            av_post=r2(post["av_slice"]), inv_post=post["invalid"], note=note, source=f"baseline/{name}_val.json")
    check_row(r, t_val, val_label, {"dice": "Dice", "av_raw": "AV raw (%)", "av_post": "AV post (%)",
                                     "inv_raw/inv_post": "Invalid raw / post", "epoch": "Selected epoch"})
    same(r["dice"], t_seed.get(seed_label, "Val Dice"), f"{r['id']} seed table")
    same(epoch, t_seed.get(seed_label, "Best epoch"), f"{r['id']} epoch")

    if t_seed.get(seed_label, "Test Dice mean") == "not evaluated":
        continue
    t = add(id=f"test-cnvae{suffix or '-mac1969'}", label=r["label"], family="CNVAE pixel", space="pixels",
            condition="IRM", split="test", seed=seed, machine=machine, epoch=epoch, samples=1,
            dice=num(t_seed.get(seed_label, "Test Dice mean")), av_raw=num(t_seed.get(seed_label, "Test AV, slice (%)")),
            inv_raw=num(t_seed.get(seed_label, "Test invalid")), note=note,
            source="results.md, Baseline CNVAE seed runs")
    if suffix == "":
        jt = json.load(open(os.path.join(NOTES, "baseline", f"{name}_test.json")))
        for k, field in enumerate(("dice", "rv", "myo", "lv")):
            col = ("Dice", "RV", "MYO", "LV")[k]
            t[field] = num(t_mac.get("All", col))
            # the test JSON was recomputed on CUDA: MYO 87.40 against 87.39 on MPS (commands.md)
            same(jt["raw"]["dice"][k], t_mac.get("All", col), f"{t['id']} {field} vs test JSON", tol=0.01)
        key = {"Masks (test)": "CNVAE, epoch 135 (best)", "Post": "yes"}
        t["dice_post"] = num(t_post.get(key, "Dice"))
        t["av_post"] = num(t_post.get(key, "AV, per slice (%)"))
        t["inv_post"] = num(t_post.get(key, "Invalid slices"))
        t["ms"] = num(t_test.get("Pixel CNVAE, 5 runs (raw only)", "ms / batch"))
        assert "Mac seed 1969" in t_test.get("Pixel CNVAE, 5 runs (raw only)", "ms / batch")
        same(jt["raw"]["av_slice"], t_seed.get(seed_label, "Test AV, slice (%)"), f"{t['id']} AV vs test JSON")
    if suffix == "-s1":
        for field, col in zip(("rv", "myo", "lv"), ("RV", "MYO", "LV")):
            t[field] = num(t_s1.get({"Run": "seed 1", "Subset": "All"}, col))
        same(t["dice"], t_s1.get({"Run": "seed 1", "Subset": "All"}, "Dice"), f"{t['id']} dice")

# Convolutional mask autoencoders (ref, noise0.3), four seeds each, validation (sweep/*.json)
t_ae = tables(section("Latent seeds with latent noise 0.3, validation only", "Mask autoencoder"))[0]
t_flow, _, t_reg, _ = tables(section("Validation: ref seeds and sampling rules", "All latent runs"))
CONV = [("noise0.3", 1969), ("noise0.3-s1", 1), ("noise0.3-s2", 2), ("noise0.3-s3", 3),
        ("ref", 1969), ("ref-s1", 1), ("ref-s2", 2), ("ref-s3", 3)]
AE_LABEL = {"noise0.3": "noise0.3, seed 1969", "ref": "ref, seed 1969"}
VAL_LABEL = {"noise0.3": "noise0.3 seed 1969", "ref": "ref seed 1969", "noise0.3-s1": "noise0.3 s1",
             "noise0.3-s2": "noise0.3 s2", "noise0.3-s3": "noise0.3 s3"}
selected = {}
for cfg, seed in CONV:
    j = json.load(open(os.path.join(NOTES, "sweep", f"{cfg}.json")))
    family = cfg.split("-")[0]
    space = f"AE conv. {family}"
    ae_epoch = int(re.search(r"epoch=(\d+)", j["ae"]).group(1))
    if cfg in AE_LABEL or cfg.startswith("noise0.3-"):
        label = AE_LABEL.get(cfg, cfg)
        r = add(id=f"val-ae-{cfg}", label=f"Reconstruction AE {family}, graine {seed}", family="Reconstruction AE",
                space=space, condition="masque de référence", split="val", seed=seed, machine="PC", epoch=ae_epoch,
                **from_json(j["recon"]), source=f"sweep/{cfg}.json")
        check_row(r, t_ae, label, {"dice": "Recon Dice", "inv_raw/inv_post": "Recon invalid", "epoch": "AE epoch"})
    for kind, t, fam in (("flow", t_flow, "Flow"), ("regression", t_reg, "Régression")):
        s = select(j[kind])
        selected[f"{cfg}-{kind}"] = s["epoch"]
        r = add(id=f"val-{cfg}-{kind}", label=f"{fam} sur latents {family}, graine {seed}" + (", moyenne de 8" if kind == "flow" else ""),
                family=fam, space=space, condition="IRM", split="val", seed=seed, machine="PC", epoch=s["epoch"],
                samples=8 if kind == "flow" else 1, **from_json(s), source=f"sweep/{cfg}.json")
        check_row(r, t, cfg, {"dice": "Dice", "rv": "RV", "myo": "MYO", "lv": "LV",
                              "inv_raw/inv_post": "Invalid raw / post", "dice_post": "Dice post", "epoch": "Epoch"})
        if cfg in VAL_LABEL:
            check_row(r, t_val, f"{'Flow' if kind == 'flow' else 'Regression'}, {VAL_LABEL[cfg]}",
                      {"av_raw": "AV raw (%)", "av_post": "AV post (%)"})

# Stable Diffusion autoencoders, validation
t_pre = tables(section(SD_SECTION, "Starting point: pretrained Stable Diffusion autoencoder, unchanged"))[0]
j = json.load(open(os.path.join(NOTES, "sd", "pretrained_recon.json")))
r = add(id="val-ae-sd-pretrained", label="Reconstruction AE SD pré-entraîné, sans entraînement", family="Reconstruction AE",
        space="AE SD pré-entraîné", condition="masque de référence", split="val", machine="Mac", **from_json(j),
        source="sd/pretrained_recon.json")
check_row(r, t_pre, "SD autoencoder, pretrained",
          {"dice": "Dice", "rv": "RV", "myo": "MYO", "lv": "LV", "inv_raw": "invalid raw", "av_raw": "AV raw",
           "dice_post": "Dice post", "inv_post": "invalid post", "av_post": "AV post"})

t_sdae, t_sdck = tables(section(SD_SECTION, "Stable Diffusion mask autoencoders (validation)"))[1:3]
t_gen = tables(section(SD_SECTION, "Generators on the sd-finetune latents (validation)"), ffill=2)
for cfg, desc in (("sd-frozen", "gelé"), ("sd-finetune", "affiné")):
    j = json.load(open(os.path.join(NOTES, "sweep", f"{cfg}.json")))
    space = f"AE SD {desc} ({cfg})"
    plural = desc + "s"
    ae_epoch = int(re.search(r"epoch=(\d+)", j["ae"]).group(1))
    r = add(id=f"val-ae-{cfg}", label=f"Reconstruction AE SD {desc}", family="Reconstruction AE", space=space,
            condition="masque de référence", split="val", seed=1969, machine="Mac", epoch=ae_epoch,
            **from_json(j["recon"]), note="10 époques au lieu de 100", source=f"sweep/{cfg}.json")
    check_row(r, t_sdae, cfg, {"dice": "Dice recon.", "inv_raw/inv_post": "Invalid recon."})
    for kind, fam in (("flow", "Flow"), ("regression", "Régression")):
        s = select(j[kind])
        selected[f"{cfg}-{kind}"] = s["epoch"]
        cap = "Flow" if kind == "flow" else "Regression"
        r = add(id=f"val-{cfg}-{kind}", label=f"{fam}, condition pixel, latents SD {plural}" + (", moyenne de 8" if kind == "flow" else ""),
                family=fam, space=space, condition="IRM", split="val", seed=1969, machine="Mac", epoch=s["epoch"],
                samples=8 if kind == "flow" else 1, **from_json(s), source=f"sweep/{cfg}.json")
        cols = {"dice": f"{cap} Dice", "inv_raw/inv_post": f"{cap} invalid", "epoch": f"{cap} epoch"}
        if kind == "flow":
            cols.update(av_raw="Flow AV raw", av_post="Flow AV post")
        check_row(r, t_sdae, cfg, cols)
        if cfg == "sd-finetune":
            check_row(r, t_gen[0], f"{kind}, pixel condition (sweep)", {"rv": "RV", "myo": "MYO", "lv": "LV"})
    for c in j["flow"]:
        same(c["dice"][0], t_sdck.get({"Run": cfg, "Epoch": c["epoch"]}, "Flow Dice"), f"{cfg} flow epoch {c['epoch']}")
        a, b = pair(t_sdck.get({"Run": cfg, "Epoch": c["epoch"]}, "Invalid"))
        same(c["invalid"], str(a), f"{cfg} flow epoch {c['epoch']} invalid")
        same(c["invalid_post"], str(b), f"{cfg} flow epoch {c['epoch']} invalid post")

# Generators on the sd-finetune latents, validation (sd/val/sd-finetune.json)
p2r_line = next(l for l in MD if l.startswith("| Pix2Rep condition |"))
t_p2r = Table(["| " + " | ".join(t_gen[0].header) + " |", "|---" * len(t_gen[0].header) + "|", p2r_line])
SD_GEN = {  # run: (label, family, condition, table, key builder)
    "sd-finetune-flow-sd": ("Flow, condition latent SD de l'IRM, moyenne de 8", "Flow", "latent SD de l'IRM",
                            t_gen[0], lambda e: {"Run": "flow, SD condition", "Epoch": e}),
    "sd-finetune-diffusion-sd": ("Diffusion, condition latent SD de l'IRM, moyenne de 8", "Diffusion", "latent SD de l'IRM",
                                 t_gen[0], lambda e: {"Run": "diffusion, SD condition", "Epoch": e}),
    "sd-finetune-cnvae": ("CNVAE latent", "CNVAE latent", "latent SD de l'IRM",
                          t_gen[0], lambda e: {"Run": "latent CNVAE", "Epoch": e}),
    "sd-finetune-cnvae-rs0.05": ("CNVAE latent, recon_sigma 0.05 (60 époques)", "CNVAE latent", "latent SD de l'IRM",
                                 t_gen[0], lambda e: {"Run": "latent CNVAE, `--recon_sigma 0.05`", "Epoch": e}),
    "sd-finetune-cnvae-rs0.2": ("CNVAE latent, recon_sigma 0.2 (60 époques)", "CNVAE latent", "latent SD de l'IRM",
                                t_gen[0], lambda e: {"Run": "latent CNVAE, `--recon_sigma 0.2`", "Epoch": e}),
    "sd-finetune-cnvae-zs": ("CNVAE latent, zero_top_prior et spectral_norm (50 époques)", "CNVAE latent", "latent SD de l'IRM",
                             t_gen[0], lambda e: {"Run": "latent CNVAE, `--zero_top_prior --spectral_norm`", "Epoch": e}),
    "sd-finetune-flow-image-n0": ("Flow depuis le latent de l'IRM, bruit de source 0", "Flow", "latent SD de l'IRM, source IRM",
                                  t_gen[1], lambda e: {"Source noise": "0", "Epoch": e}),
    "sd-finetune-flow-image-n0.5": ("Flow depuis le latent de l'IRM, bruit de source 0.5, moyenne de 8", "Flow", "latent SD de l'IRM, source IRM",
                                    t_gen[1], lambda e: {"Source noise": "0.5", "Epoch": e}),
    "sd-finetune-flow-image-n1": ("Flow depuis le latent de l'IRM, bruit de source 1, moyenne de 8", "Flow", "latent SD de l'IRM, source IRM",
                                  t_gen[1], lambda e: {"Source noise": "1", "Epoch": e}),
    "sd-finetune-control": ("ControlNet sur un prior non conditionnel, moyenne de 8", "Flow", "ControlNet, latent SD de l'IRM",
                            t_gen[2], lambda e: {"Epoch": e}),
    "sd-finetune-flow-pix2rep": ("Flow, condition Pix2Rep (20 époques), moyenne de 8", "Flow", "Pix2Rep",
                                 t_p2r, lambda e: {"Run": "Pix2Rep condition", "Epoch": e}),
}
sd_val = json.load(open(os.path.join(NOTES, "sd", "val", "sd-finetune.json")))["runs"]
COLS = {"dice": "Dice", "rv": "RV", "myo": "MYO", "lv": "LV", "inv_raw/inv_post": "Invalid", "av_raw": "AV raw", "av_post": "AV post"}
for run, (label, fam, cond, t, key) in SD_GEN.items():
    for c in sd_val[run]:
        probe = {"id": f"val-{run}@{c['epoch']}", **from_json(c)}
        check_row(probe, t, key(c["epoch"]), COLS)
    s = select(sd_val[run])
    selected[run] = s["epoch"]
    verified.update((f"val-{run}", f) for i, f in verified.copy() if i == f"val-{run}@{s['epoch']}")
    add(id=f"val-{run}", label=label, family=fam, space="AE SD affiné (sd-finetune)", condition=cond, split="val",
        seed=1969, machine="Mac", epoch=s["epoch"], samples=1 if "cnvae" in run else 8, **from_json(s),
        note="les 8 échantillons sont identiques (pas de bruit de source)" if run.endswith("-n0") else None,
        source="sd/val/sd-finetune.json")

# Test, one evaluation per retained model (results.md only)
TEST = [  # label in results.md, id, label, family, space, condition, run giving the epoch, samples
    ("noise0.3 AE reconstruction", "ae-noise0.3", "Reconstruction AE noise0.3", "Reconstruction AE", "AE conv. noise0.3", "masque de référence", None, None),
    ("noise0.3 flow, 1 sample", "noise0.3-flow-1", "Flow sur latents noise0.3, 1 échantillon", "Flow", "AE conv. noise0.3", "IRM", "noise0.3-flow", 1),
    ("noise0.3 flow, mean of 8", "noise0.3-flow-8", "Flow sur latents noise0.3, moyenne de 8", "Flow", "AE conv. noise0.3", "IRM", "noise0.3-flow", 8),
    ("noise0.3 regression", "noise0.3-regression", "Régression sur latents noise0.3", "Régression", "AE conv. noise0.3", "IRM", "noise0.3-regression", 1),
    ("sd-finetune AE reconstruction", "ae-sd-finetune", "Reconstruction AE SD affiné", "Reconstruction AE", "AE SD affiné (sd-finetune)", "masque de référence", None, None),
    ("sd-finetune, pixel flow, 1 sample", "sd-flow-1", "Flow, condition pixel, latents SD affinés, 1 échantillon", "Flow", "AE SD affiné (sd-finetune)", "IRM", "sd-finetune-flow", 1),
    ("sd-finetune, pixel flow, mean of 8", "sd-flow-8", "Flow, condition pixel, latents SD affinés, moyenne de 8", "Flow", "AE SD affiné (sd-finetune)", "IRM", "sd-finetune-flow", 8),
    ("sd-finetune, regression", "sd-regression", "Régression, condition pixel, latents SD affinés", "Régression", "AE SD affiné (sd-finetune)", "IRM", "sd-finetune-regression", 1),
    ("flow, SD condition, mean of 8", "sd-flow-sd-8", "Flow, condition latent SD de l'IRM, moyenne de 8", "Flow", "AE SD affiné (sd-finetune)", "latent SD de l'IRM", "sd-finetune-flow-sd", 8),
    ("diffusion, SD condition, mean of 8", "sd-diffusion-8", "Diffusion, condition latent SD de l'IRM, moyenne de 8", "Diffusion", "AE SD affiné (sd-finetune)", "latent SD de l'IRM", "sd-finetune-diffusion-sd", 8),
    ("latent CNVAE", "latent-cnvae", "CNVAE latent", "CNVAE latent", "AE SD affiné (sd-finetune)", "latent SD de l'IRM", "sd-finetune-cnvae", 1),
    ("flow from the MRI latent (noise 1), mean of 8", "sd-flow-image-8", "Flow depuis le latent de l'IRM, bruit de source 1, moyenne de 8", "Flow", "AE SD affiné (sd-finetune)", "latent SD de l'IRM, source IRM", "sd-finetune-flow-image-n1", 8),
    ("ControlNet, mean of 8", "sd-control-8", "ControlNet sur un prior non conditionnel, moyenne de 8", "Flow", "AE SD affiné (sd-finetune)", "ControlNet, latent SD de l'IRM", "sd-finetune-control", 8),
    ("Pix2Rep flow (20 epochs), mean of 8", "sd-pix2rep-8", "Flow, condition Pix2Rep (20 époques), moyenne de 8", "Flow", "AE SD affiné (sd-finetune)", "Pix2Rep", "sd-finetune-flow-pix2rep", 8),
]
AE_EPOCH = {"ae-noise0.3": "val-ae-noise0.3", "ae-sd-finetune": "val-ae-sd-finetune"}
by_id = lambda i: next(r for r in rows if r["id"] == i)
for md_label, rid, label, fam, space, cond, run, samples in TEST:
    g = lambda col: t_test.get(md_label, col)
    ms = g("ms / batch")
    m = re.match(r"([\d.]+)(?: / ([\d.]+) \+ enc\.)?(?: \((.*)\))?$", ms)
    assert m, ms
    note = {"decoder": "temps du décodeur seul", "test log": "temps tiré du journal de test"}.get(m.group(3))
    epoch = selected[run] if run else by_id(AE_EPOCH[rid])["epoch"]
    add(id=f"test-{rid}", label=label, family=fam, space=space, condition=cond, split="test", seed=1969,
        machine="PC" if "noise0.3" in rid else "Mac", epoch=epoch, samples=samples,
        dice=num(g("Dice")), rv=num(g("RV")), myo=num(g("MYO")), lv=num(g("LV")), av_raw=num(g("AV raw")),
        inv_raw=num(g("Invalid raw")), av_post=num(g("AV post")), inv_post=num(g("Invalid post")),
        ms=num(m.group(1)), ms_enc=num(m.group(2)) if m.group(2) else None, note=note,
        source="results.md, Test: one evaluation per retained model")

one = next(l for l in MD if l.startswith("One-sample rows of the SD-condition models"))
ONE = {"flow": ("sd-flow-sd-1", "Flow, condition latent SD de l'IRM, 1 échantillon", "Flow", "latent SD de l'IRM", "sd-finetune-flow-sd"),
       "diffusion": ("sd-diffusion-1", "Diffusion, condition latent SD de l'IRM, 1 échantillon", "Diffusion", "latent SD de l'IRM", "sd-finetune-diffusion-sd"),
       "image source": ("sd-flow-image-1", "Flow depuis le latent de l'IRM, bruit de source 1, 1 échantillon", "Flow", "latent SD de l'IRM, source IRM", "sd-finetune-flow-image-n1"),
       "ControlNet": ("sd-control-1", "ControlNet sur un prior non conditionnel, 1 échantillon", "Flow", "ControlNet, latent SD de l'IRM", "sd-finetune-control"),
       "Pix2Rep": ("sd-pix2rep-1", "Flow, condition Pix2Rep (20 époques), 1 échantillon", "Flow", "Pix2Rep", "sd-finetune-flow-pix2rep")}
found = re.findall(r"([A-Za-z][\w ]*?) (\d+\.\d+), (\d+) / (\d+)", one.split(":", 1)[1])
assert [f[0] for f in found] == list(ONE), found
for name, dice, a, b in found:
    rid, label, fam, cond, run = ONE[name]
    add(id=f"test-{rid}", label=label, family=fam, space="AE SD affiné (sd-finetune)", condition=cond, split="test",
        seed=1969, machine="Mac", epoch=selected[run], samples=1, dice=float(dice), inv_raw=int(a), inv_post=int(b),
        note="seuls le Dice moyen et les tranches invalides sont donnés dans results.md",
        source="results.md, Test: one evaluation per retained model (one-sample rows)")
for r in rows:
    if r["family"] in ("Flow", "Diffusion"):
        r["rule"] = "moyenne" if r["samples"] == 8 else "un échantillon"

# Sampling rules and number of samples K (uncertainty/*.json), each row compared with results.md
UNC = os.path.join(NOTES, "uncertainty")
SAMPLING = "Sampling uncertainty and validity-guided sampling (no training, Mac M4)"
GEN = {  # model of uncertainty/common.py: label, family, space, condition, machine, val row, test row, label in results.md
    "sd-finetune-flow": ("Flow, condition pixel, latents SD affinés", "Flow", "AE SD affiné (sd-finetune)", "IRM", "Mac",
                         "val-sd-finetune-flow", "test-sd-flow-8", "sd-finetune, pixel flow"),
    "sd-finetune-diffusion-sd": ("Diffusion, condition latent SD de l'IRM", "Diffusion", "AE SD affiné (sd-finetune)",
                                 "latent SD de l'IRM", "Mac", "val-sd-finetune-diffusion-sd", "test-sd-diffusion-8",
                                 "sd-finetune, diffusion, SD condition"),
    "noise0.3-flow": ("Flow sur latents noise0.3", "Flow", "AE conv. noise0.3", "IRM", "PC", "val-noise0.3-flow",
                      "test-noise0.3-flow-8", "noise0.3, pixel flow"),
}
RULE_FR = {"mean": "moyenne", "valid mean": "moyenne des valides", "valid closest": "plus proche valide"}
MS_NOTE = "temps mesuré dans le même run que les autres règles de ce modèle ; ne se compare qu'à elles"
anchor = {}

def rule_of(r):
    return "mean" if r["rule"].startswith("mean of") else r["rule"]

def rule_row(name, r, split, k, source, note=None):
    label, fam, space, cond, machine, val_id, test_id, _ = GEN[name]
    base = by_id(val_id if split == "val" else test_id)
    rule = rule_of(r)
    text = {"mean": f"moyenne de {k}", "valid mean": f"moyenne des valides parmi {k}",
            "valid closest": f"plus proche valide parmi {k}"}[rule]
    row = add(id=f"{split}-{name}-{rule.replace(' ', '-')}-k{k}", label=f"{label}, {text}", family=fam, space=space,
              condition=cond, split=split, seed=1969, machine=machine, epoch=base["epoch"], samples=k, **from_json(r),
              ms=round(r["ms"]), rule=RULE_FR[rule], no_valid=r["no_valid_sample"],
              note="; ".join(x for x in (note, MS_NOTE) if x), source=source)
    anchor[row["id"]] = base["id"]
    return row

def same_draw(row, r):
    return (row["dice"], row["inv_raw"], row["inv_post"]) == (r2(r["dice"][0]), r["invalid"], r["invalid_post"])

RULE_COLS = {"dice": "Dice", "rv": "RV", "myo": "MYO", "lv": "LV", "no_valid": "Slices without a valid sample", "ms": "ms / batch"}
t_vr = tables(section(SAMPLING, "2. Validity-guided sampling (validation)"), ffill=1)[0]
t_tr = tables(section(SAMPLING, "3. Test: one evaluation per model, retained rule"), ffill=1)[0]
t_vk = tables(section(SAMPLING, "4. Number of samples per slice (validation)"), ffill=2)[0]
val_rules = json.load(open(os.path.join(UNC, "val_rules.json")))
test_rules = json.load(open(os.path.join(UNC, "test_rules.json")))
val_k = json.load(open(os.path.join(UNC, "val_k.json")))
for name, (*_, val_id, test_id, md) in GEN.items():
    for r in val_rules["models"][name]["rows"]:
        key = {"Model": md, "Rule": r["rule"]}
        if r["rule"] == "mean of 8" and same_draw(by_id(val_id), r):
            continue
        note = "même règle que la ligne de sélection, autre tirage du bruit (décalé d'un batch, voir results.md)" \
            if r["rule"] == "mean of 8" else None
        row = rule_row(name, r, "val", 8, "uncertainty/val_rules.json", note)
        check_row(row, t_vr, key, {**RULE_COLS, "inv_raw/inv_post": "Invalid raw / post", "dice_post": "Dice post"})
    for r in test_rules["models"][name]["rows"]:
        key = {"Model": md, "Rule": r["rule"]}
        if r["rule"] == "mean of 8":
            assert same_draw(by_id(test_id), r), name
            by_id(test_id)["no_valid"] = r["no_valid_sample"]
            same(r["no_valid_sample"], t_tr.get(key, "Slices without a valid sample"), f"{test_id} no_valid")
            continue
        row = rule_row(name, r, "test", 8, "uncertainty/test_rules.json")
        check_row(row, t_tr, key, {**RULE_COLS, "av_raw": "AV raw", "inv_raw": "Invalid raw", "av_post": "AV post",
                                   "inv_post": "Invalid post"})
    for k, v in val_k["models"][name].items():
        for r in v["rows"]:
            if k == "8":
                ref = next(x for x in val_rules["models"][name]["rows"] if rule_of(x) == rule_of(r))
                assert all(r[f] == ref[f] for f in ("dice", "invalid", "invalid_post", "no_valid_sample")), (name, r["rule"])
                continue
            row = rule_row(name, r, "val", int(k), "uncertainty/val_k.json")
            check_row(row, t_vk, {"Model": md, "K": int(k), "Rule": r["rule"]},
                      {**RULE_COLS, "inv_raw/inv_post": "Invalid raw / post", "dice_post": "Dice post",
                       "av_raw": "AV raw", "av_post": "AV post"})
K = val_k["K"]
if K != 8:
    t_tk = tables(section(SAMPLING, f"5. Test with K = {K}"), ffill=1)[0]
    test_k = json.load(open(os.path.join(UNC, "test_k.json")))
    assert test_k["K"] == K
    for name, (*_, md) in GEN.items():
        for r in test_k["models"][name][str(K)]["rows"]:
            row = rule_row(name, r, "test", K, "uncertainty/test_k.json")
            check_row(row, t_tk, {"Model": md, "Rule": r["rule"]},
                      {**RULE_COLS, "av_raw": "AV raw", "inv_raw": "Invalid raw", "av_post": "AV post", "inv_post": "Invalid post"})
sampling = {"K": K, "per_model": val_k["K_per_model"], "retained_rule": {n: RULE_FR[rule_of({"rule": r})]
            for n, r in val_rules["retained"].items()}, "labels": {n: g[0] for n, g in GEN.items()}}

order = [r["id"] for r in rows]
rows.sort(key=lambda r: (r["split"] != "test", order.index(anchor.get(r["id"], r["id"])), order.index(r["id"])))

# Checkpoint selection curves (validation metrics per checkpoint)
selection = []
def sel_run(rid, label, entries, source):
    pts = [{"epoch": c["epoch"], "dice": r2(c["dice"][0]), "inv_raw": c["invalid"], "inv_post": c["invalid_post"],
            "av_raw": r2(c["valid"]), "best_loss": any(f.startswith("epoch=") for f in c["files"]) if "files" in c else False}
           for c in sorted(entries, key=lambda c: c["epoch"])]
    selection.append({"id": rid, "label": label, "points": pts, "selected": select(entries)["epoch"], "source": source})
for cfg, seed in CONV:
    j = json.load(open(os.path.join(NOTES, "sweep", f"{cfg}.json")))
    for kind, fam in (("flow", "Flow"), ("regression", "Régression")):
        sel_run(f"{cfg}-{kind}", f"{fam}, latents {cfg.split('-')[0]}, graine {seed}", j[kind], f"sweep/{cfg}.json")
for cfg, desc in (("sd-frozen", "gelés"), ("sd-finetune", "affinés")):
    j = json.load(open(os.path.join(NOTES, "sweep", f"{cfg}.json")))
    for kind, fam in (("flow", "Flow"), ("regression", "Régression")):
        sel_run(f"{cfg}-{kind}", f"{fam}, condition pixel, latents SD {desc}", j[kind], f"sweep/{cfg}.json")
for run, (label, *_rest) in SD_GEN.items():
    sel_run(run, label, sd_val[run], "sd/val/sd-finetune.json")
for s in selection:
    assert s["selected"] == selected.get(s["id"], s["selected"]), s["id"]

# Losses from the TensorBoard event files of the Mac runs
LOSS_RUNS = [
    ("cnvae_acdc/pc-4-ws-6420-b-3-cb-1-e200", "CNVAE pixel, Mac, graine 1969", "loss/train"),
    ("mask_ae_acdc/sd-frozen", "AE SD gelé (sd-frozen)", "loss/train"),
    ("mask_ae_acdc/sd-finetune", "AE SD affiné (sd-finetune)", "loss/train"),
    ("latent_flow_acdc/sd-frozen-flow", "Flow, condition pixel, latents SD gelés", "loss/train_epoch"),
    ("latent_flow_acdc/sd-frozen-regression", "Régression, condition pixel, latents SD gelés", "loss/train_epoch"),
    ("latent_flow_acdc/sd-finetune-flow", "Flow, condition pixel, latents SD affinés", "loss/train_epoch"),
    ("latent_flow_acdc/sd-finetune-regression", "Régression, condition pixel, latents SD affinés", "loss/train_epoch"),
] + [(f"latent_flow_acdc/{run}", label, "loss/train_epoch") for run, (label, *_r) in SD_GEN.items() if "cnvae" not in run] \
  + [(f"latent_cnvae_acdc/{run}", label, "loss/train") for run, (label, *_r) in SD_GEN.items() if "cnvae" in run]
losses = []
for path, label, train_tag in LOSS_RUNS:
    d = os.path.join(RUNS, path)
    assert len(glob.glob(os.path.join(d, "events.out.tfevents.*"))) == 1, d
    acc = EventAccumulator(d, size_guidance={"scalars": 0})
    acc.Reload()
    epoch_at = {e.step: int(e.value) for e in acc.Scalars("epoch")}
    val = [(epoch_at[e.step], e.value) for e in acc.Scalars("loss/val")]
    assert [e for e, _ in val] == list(range(len(val))), path
    steps_per_epoch = acc.Scalars("loss/val")[0].step + 1  # loss/val of epoch 0 is logged at its last step
    train = [(round(e.step / steps_per_epoch, 3) if train_tag == "loss/train" else epoch_at[e.step], e.value)
             for e in acc.Scalars(train_tag)]
    best = min(range(len(val)), key=lambda k: val[k][1])
    ckpts = [os.path.basename(p) for p in glob.glob(os.path.join(d, "checkpoints", "epoch=*.ckpt"))]
    assert len(ckpts) == 1 and int(re.search(r"epoch=(\d+)", ckpts[0]).group(1)) == best, (path, best, ckpts)
    losses.append({"id": path.split("/")[-1], "label": label, "val": [round(v, 6) for _, v in val],
                   "train": [[x, round(v, 6)] for x, v in train], "train_kind": "step" if train_tag == "loss/train" else "epoch",
                   "steps_per_epoch": steps_per_epoch, "best": best, "source": f"runs/{path}"})
cn = losses[0]
q = section("Pixel-space CNVAE baseline, 200 epochs", "Training")
tq = tables(q)[0]
same(cn["val"][135], tq.get("`loss/val`, best (epoch 135, step 29104 checkpoint)", "Value"), "CNVAE loss/val best")
same(cn["val"][199], tq.get("`loss/val`, epoch 199", "Value"), "CNVAE loss/val epoch 199")
t_sdtrain = tables(section(SD_SECTION, "Stable Diffusion mask autoencoders (validation)"))[0]
for lr in losses[1:3]:
    a, b = t_sdtrain.get(lr["id"], "loss/val, epoch 0 → 9").split("→")
    same(lr["val"][0], a, f"{lr['id']} loss/val epoch 0")
    same(lr["val"][9], b, f"{lr['id']} loss/val epoch 9")

# Numbers quoted in the text of the site: each value must occur in its sentence of results.md
FACTS = {
    "seed": ("1969", "One seed (1969) for every model."),
    "ae_epochs": ("10", "Autoencoders: 10 epochs instead of 100"),
    "ae_epochs_req": ("100", "Autoencoders: 10 epochs instead of 100"),
    "var_a": ("60", "Latent CNVAE variants: 60 and 50 epochs instead of 200"),
    "var_b": ("50", "Latent CNVAE variants: 60 and 50 epochs instead of 200"),
    "var_req": ("200", "Latent CNVAE variants: 60 and 50 epochs instead of 200"),
    "p2r_epochs": ("20", "Pix2Rep flow: 20 instead of 400"),
    "p2r_req": ("400", "Pix2Rep flow: 20 instead of 400"),
    "noise_lo": ("89.34", "89.34 to 89.91 on four seeds"),
    "noise_hi": ("89.91", "89.34 to 89.91 on four seeds"),
    "sd_gap": ("0.9", "the 0.9 Dice gap between variants is of the order of the seed spread"),
    "failed": ("3", "Failed: 3 of 8, Wilson 95% interval 13.7% to 69.4%"),
    "runs": ("8", "Failed: 3 of 8, Wilson 95% interval 13.7% to 69.4%"),
    "wilson_lo": ("13.7", "Failed: 3 of 8, Wilson 95% interval 13.7% to 69.4%"),
    "wilson_hi": ("69.4", "Failed: 3 of 8, Wilson 95% interval 13.7% to 69.4%"),
    "threshold": ("90", "A run has failed if its per-slice raw AV on val is below 90%."),
    "val_slices": ("191", "the validation split has 191 slices in 126 volumes"),
    "val_volumes": ("126", "the validation split has 191 slices in 126 volumes"),
    "val_min": ("1", "volumes are partial (1 to 5 slices each"),
    "val_max": ("5", "volumes are partial (1 to 5 slices each"),
    "test_slices": ("1076", "test split (1076 slices, 100 complete volumes)"),
    "test_volumes": ("100", "test split (1076 slices, 100 complete volumes)"),
    "candidates": ("17", "among up to 17 candidates (flow)"),
    "steps": ("20", "noise seed 1969, 20 steps, batch size 8"),
    "batch": ("8", "noise seed 1969, 20 steps, batch size 8"),
    "p2r_val": ("85.68", "Validation and test rankings disagree for Pix2Rep (85.68 on val, below the SD flow 88.29; 89.33 on test, above it 88.85)"),
    "p2r_test": ("89.33", "Validation and test rankings disagree for Pix2Rep (85.68 on val, below the SD flow 88.29; 89.33 on test, above it 88.85)"),
    "sdflow_val": ("88.29", "Validation and test rankings disagree for Pix2Rep (85.68 on val, below the SD flow 88.29; 89.33 on test, above it 88.85)"),
    "sdflow_test": ("88.85", "Validation and test rankings disagree for Pix2Rep (85.68 on val, below the SD flow 88.29; 89.33 on test, above it 88.85)"),
    "sd_dec_ms": ("469", "The SD decoder alone costs 469 ms per batch of 8 on MPS, 16 times the whole pixel CNVAE (29.7 ms)"),
    "sd_dec_ratio": ("16", "The SD decoder alone costs 469 ms per batch of 8 on MPS, 16 times the whole pixel CNVAE (29.7 ms)"),
    "sd_enc_ms": ("240", "includes the SD encoding of the MRI (about 240 ms / batch)"),
    "cnvae_lo": ("89.77", "| of which not failed (Mac 1969, PC 1969, PC s3) | 89.77 to 91.01 |"),
    "cnvae_hi": ("91.01", "| of which not failed (Mac 1969, PC 1969, PC s3) | 89.77 to 91.01 |"),
    "cnvae_min": ("63.21", "| Pixel CNVAE, 5 runs (raw only) | 63.21 to 91.01 |"),
    "contaminated": ("", "are exploratory and test-contaminated: the test split was used repeatedly, including to compare checkpoints. They are not reportable."),
    "val_optimistic": ("", "The validation split is by slice and shares patients with the training split, so these numbers are optimistic and are not comparable with the test numbers."),
    "selection_asym": ("", "CNVAE checkpoints are chosen by validation cross-entropy. This favours the latent models in a Dice comparison."),
    "timing_contention": ("", "these evaluations ran while other jobs used the GPU, so their ms / batch are not used"),
    "post_scope": ("", "It does not target the contact or disconnection rules."),
    "no_post_cnvae": ("", "Post-processed test values of the five pixel CNVAE runs were never computed and were not computed now"),
    "step7": ("", "Step 7 (pixel CNVAE with `--zero_top_prior`, then `--spectral_norm`, seed 1969, about 4 h each) was not run"),
}
flat = re.sub(r"\s+", " ", "\n".join(MD))
for k, (value, quote) in FACTS.items():
    assert quote in flat, k
    assert re.search(rf"(?<![\d.]){re.escape(value)}(?![\d])", quote), k
    checked["md"] += 1
facts = {k: v for k, (v, _) in FACTS.items()}

# Segmentation slices
z = np.load(os.path.join(RUNS, "site", "slices.npz"))
assert z["reproduced"].all(), "export_slices.py did not reproduce the stored validation metrics"
def pack2(m):
    m = m.astype(np.uint8).reshape(-1)
    assert m.max() < 4
    return base64.b64encode((m[0::4] | m[1::4] << 2 | m[2::4] << 4 | m[3::4] << 6).tobytes()).decode()
def dice2d(p, g):
    out = []
    for c in (1, 2, 3):
        a, b = p == c, g == c
        s = a.sum() + b.sum()
        out.append(None if s == 0 else round(200 * float((a & b).sum()) / float(s), 2))
    return out
MODELS = [("cnvae", "CNVAE pixel", "CNVAE pixel (Mac, graine 1969, époque 135)", "val-cnvae-mac1969"),
          ("sd_flow", "Flow, latents SD", "Flow, condition pixel, latents SD affinés (époque 199, moyenne de 8, 20 pas)", "val-sd-finetune-flow"),
          ("latent_cnvae", "CNVAE latent", "CNVAE latent sur latents SD affinés (époque 150)", "val-sd-finetune-cnvae")]
for key, _, _, rid in MODELS:
    assert by_id(rid)["epoch"] == {"cnvae": 135, "sd_flow": 199, "latent_cnvae": 150}[key]
slices = []
for i in range(len(z["idx"])):
    scan = z["scans"][i, 0]
    scan = np.round(255 * (scan - scan.min()) / (scan.max() - scan.min())).astype(np.uint8)
    s = {"idx": int(z["idx"][i]), "volume": int(z["volumes"][i]), "ed": bool(z["eds"][i]),
         "random": bool(i < int(z["n_random"])), "scan": base64.b64encode(scan.tobytes()).decode(),
         "gt": pack2(z["gt"][i]), "valid_gt": bool(z["valid_gt"][i]), "empty_gt": bool(z["gt"][i].max() == 0), "pred": {}}
    for key, *_ in MODELS:
        s["pred"][key] = {v: {"mask": pack2(z[f"{key}_{v}"][i]), "valid": bool(z[f"valid_{key}_{v}"][i]),
                              "dice": dice2d(z[f"{key}_{v}"][i], z["gt"][i]),
                              "wrong": int((z[f"{key}_{v}"][i] != z["gt"][i]).sum())}
                          for v in ("raw", "post")}
    slices.append(s)
seg = {"size": 128, "models": [{"key": k, "short": s, "label": l, "row": r} for k, s, l, r in MODELS], "slices": slices}

# Uncertainty of the generators (val_uncertainty.json, maps in runs/uncertainty/*.pt), compared with results.md
UNC_MD = {"sd-finetune-flow": "sd-finetune, pixel flow", "sd-finetune-diffusion-sd": "sd-finetune, diffusion, SD condition",
          "noise0.3-flow": "noise0.3, pixel flow"}
SCORES = ("entropy", "mutual information", "disagreement")
LEVELS, HMAX = 15, float(np.log(4))
u_json = json.load(open(os.path.join(UNC, "val_uncertainty.json")))
t_um, t_rev = tables(section(SAMPLING, "1. Uncertainty maps (validation)"), ffill=1)[:2]
def pack4(h):
    q = np.clip(np.round(h.reshape(-1) / HMAX * LEVELS), 0, LEVELS).astype(np.uint8)
    return base64.b64encode((q[0::2] | q[1::2] << 4).tobytes()).decode()
unc_models, unc_maps = [], {str(s["idx"]): {} for s in slices}
for name, md in UNC_MD.items():
    j = u_json["models"][name]
    g = lambda col: t_um.get(md, col)
    same(j["dice"][0], g("Dice"), f"{name} uncertainty Dice")
    same(j["invalid"], g("Invalid raw"), f"{name} uncertainty invalid")
    same(j["error_pixels"], g("Error pixels"), f"{name} error pixels")
    for field, col in (("auroc", "AUROC, all pixels: entropy / MI / disagreement"), ("auroc_region", "AUROC, region")):
        for score, cell in zip(SCORES, g(col).split("/")):
            same(j[field][score], cell, f"{name} {field} {score}")
    for keys, col in ((("mean of 16", "1 sample"), "ECE (%), all pixels: mean of 16 / 1 sample"),
                      (("mean of 16, region", "1 sample, region"), "ECE (%), region")):
        for key, cell in zip(keys, g(col).split("/")):
            same(j["ece"][key], cell, f"{name} ECE {key}")

    d = torch.load(os.path.join(RUNS, "uncertainty", f"{name}.pt"), weights_only=True)
    err = d["err"].flatten(1).sum(1).double().numpy()
    n = len(err)
    assert n == int(facts["val_slices"]) and int(err.sum()) == j["error_pixels"]
    review = {}
    for score in SCORES + ("oracle",):
        s_slice = err if score == "oracle" else d[score].float().flatten(1).sum(1).numpy()
        order_ = np.argsort(-s_slice, kind="stable") if score == "oracle" else \
            torch.tensor(s_slice).argsort(descending=True).numpy()  # the ordering of val_uncertainty.py
        curve = np.concatenate([[0], np.cumsum(err[order_])]) / err.sum() * 100
        key = "oracle (error pixels)" if score == "oracle" else score
        md_score = "oracle" if score == "oracle" else score
        for c, k in enumerate((5, 10, 20)):
            m = round(k * n / 100)
            # the oracle ranking can differ among slices with equal error counts; the share cannot
            assert abs(curve[m] - j["top"][key][str(k)]["errors"]) < 1e-9, (name, score, k)
            row = next(r for r in t_rev.rows if r[0] == md and r[1] == md_score)
            same(curve[m], row[2 + 2 * c], f"{name} review {score} {k}")
            if score != "oracle":
                inv = j["top"][key][str(k)]["invalid"] * j["invalid"] / 100
                assert row[3 + 2 * c] == f"{round(inv)} / {j['invalid']}", (name, score, k, row)
        review[score] = [round(float(v), 3) for v in curve]
    random_row = next(r for r in t_rev.rows if r[1] == "random")
    for c, k in enumerate((5, 10, 20)):
        same(100 * round(k * n / 100) / n, random_row[2 + 2 * c], f"random {k}")
    unc_models.append({"key": name, "label": GEN[name][0], "md": md, "dice": r2(j["dice"][0]), "invalid": j["invalid"],
                       "error_pixels": j["error_pixels"], "region_pixels": j["region_pixels"],
                       "auroc": {k: round(v, 1) for k, v in j["auroc"].items()},
                       "auroc_region": {k: round(v, 1) for k, v in j["auroc_region"].items()},
                       "ece": {k: round(v, 2) for k, v in j["ece"].items()}, "review": review})
    assert np.array_equal(d["scans"][z["idx"]].numpy(), z["scans"]) and np.array_equal(d["gt"][z["idx"]].numpy(), z["gt"])
    for i in z["idx"]:
        h = d["entropy"][i].float().numpy()
        unc_maps[str(int(i))][name] = {"entropy": pack4(h), "err": pack2(d["err"][i].numpy()),
                                       "valid": not bool(d["invalid"][i]), "wrong": int(d["err"][i].sum()),
                                       "hmax": round(float(h.max()), 3)}
uncertainty = {"K": u_json["K"], "steps": u_json["steps"], "bins": u_json["bins"], "slices": n, "levels": LEVELS,
               "hmax": HMAX, "models": unc_models, "maps": unc_maps}

def git(*args, cwd="."):
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True).stdout.strip()

print(f"{len(rows)} rows ({sum(r['split'] == 'val' for r in rows)} val, {sum(r['split'] == 'test' for r in rows)} test), "
      f"{len(selection)} selection curves, {len(losses)} loss curves, {len(slices)} slices, "
      f"{len(unc_models)} uncertainty models")
METRICS = ("dice", "rv", "myo", "lv", "dice_post", "av_raw", "inv_raw", "av_post", "inv_post")
json_only = sorted({(r["id"], f) for r in rows if r["source"].endswith(".json") for f in METRICS
                    if r[f] is not None} - verified)
for r in rows:
    r["json_only"] = [f for i, f in json_only if i == r["id"]]
print(f"{checked['md']} comparisons with results.md, 0 mismatches; {len(json_only)} values of the table "
      f"taken from JSON with no counterpart in results.md:")
for f in sorted({f for _, f in json_only}):
    print(f"  {f}: {sum(g == f for _, g in json_only)}")

meta = {"notes_commit": git("rev-parse", "--short", "HEAD", cwd=NOTES), "repo_commit": git("rev-parse", "--short", "HEAD"),
        "compared": checked["md"], "json_only": len(json_only)}
os.makedirs(OUT, exist_ok=True)
data = {"models": rows, "selection": selection, "losses": losses, "facts": facts, "slices": seg,
        "uncertainty": uncertainty, "sampling": sampling, "meta": meta}
for k, v in data.items():
    with open(os.path.join(OUT, f"{k}.json"), "w") as f:
        json.dump(v, f, ensure_ascii=False, separators=(",", ":"))
with open(os.path.join(OUT, "bundle.js"), "w") as f:
    f.write("window.SITE_DATA=" + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n")
