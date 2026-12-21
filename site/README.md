# Results site

Static, read-only pages (in French) that present the results of `~/notes/results.md`: metrics table, comparison of two or three models, validation segmentations, training and checkpoint-selection curves, limitations. No server, no network access, no framework.

Open locally from the repository root:

```
open site/index.html
```

The data are loaded from `site/data/bundle.js`, so the pages also work from `file://`. `site/data/*.json` hold the same objects.

Rebuild the data, from the repository root with `.venv` activated:

```
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=1 python site/export_slices.py
python site/build_data.py
```

`export_slices.py` runs inference only (pixel-conditioned flow on the sd-finetune latents and latent CNVAE, validation split), checks that it reproduces the stored validation metrics and writes `runs/site/slices.npz`. `build_data.py` reads `results.md`, the JSON files of `~/notes`, the TensorBoard event files under `runs/` and that npz; it compares every value it can with the tables of `results.md` and stops at the first mismatch.
