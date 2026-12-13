# Model weights (placeholders)

Put trained artifacts here after training (or mount this folder in Dokploy):

| File | Produced by |
|---|---|
| `custom_cnn.keras` | `notebooks/…ipynb` or `scripts/train.py` → `outputs/` |
| `vgg16.keras` | same |
| `class_names.json` | same (a starter copy may be committed) |

These `.keras` files are **gitignored**. Options:

1. Train on Kaggle GPU, copy from `outputs/` into `models/`.
2. Upload weights to a **GitHub Release**, then:
   `RELEASE_BASE=… bash scripts/download_models.sh`
3. Track with **Git LFS** (see `.gitattributes`) if you must keep them in-repo.

`app/app.py` reads `MODELS_DIR` (default `models/`) and shows a clear message if files are missing.
