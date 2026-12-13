# Dataset (not committed)

Official: [New Plant Diseases Dataset (Augmented)](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset)

```bash
# From repo root — Kaggle (preferred)
python scripts/download_dataset.py --source kaggle

# Hugging Face mirror (optional subset)
python scripts/download_dataset.py --source hf --max-per-class 50
```

Expected layout:

```
data/plant/train/<class>/*.jpg
data/plant/valid/<class>/*.jpg
```
