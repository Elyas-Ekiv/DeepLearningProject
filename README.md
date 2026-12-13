# Plant Disease Detection — Custom CNN vs VGG16

CSDS4208 Deep Learning Project · UTAS Muscat · 2026–2027

Classifies plant leaf images into **38 classes** (14 species, healthy + diseased):

| Model | Approach |
|---|---|
| Custom CNN | 5 conv blocks trained from scratch (baseline) |
| VGG16 | ImageNet-pretrained, frozen base → fine-tune `block5` |

**Live demo (Dokploy):** _add your Dokploy URL after deploy_

## Dataset

[New Plant Diseases Dataset (Augmented)](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset) (~87K RGB images).

- `train/` → **90% train / 10% val** (seed 42; early stopping)
- `valid/` → held-out **test** set

## Layout

```
app/app.py                              # Gradio demo (Dokploy entrypoint)
notebooks/plant_disease_cnn_vs_vgg16.ipynb
scripts/train.py                        # CLI training + evaluation
scripts/download_dataset.py
scripts/download_models.sh              # fetch Release weights → models/
models/                                 # weights + class_names.json (weights gitignored)
results/                                # plots / metrics for the report
data/                                   # dataset (not committed; see data/README.md)
Dockerfile  requirements.txt
```

## How to run

### Train (GPU recommended)

```bash
pip install -r requirements.txt
python scripts/download_dataset.py --source kaggle   # needs ~/.kaggle/kaggle.json
python scripts/train.py --epochs-cnn 20 --epochs-vgg 10 --epochs-ft 10
# or open notebooks/plant_disease_cnn_vs_vgg16.ipynb on Kaggle with the dataset + GPU
```

Subset smoke check (CPU):

```bash
python scripts/download_dataset.py --source hf --max-per-class 40
python scripts/train.py --data-dir data/plant --max-per-class 40 \
  --epochs-cnn 2 --epochs-vgg 1 --epochs-ft 1 --batch-size 16
```

### Demo

```bash
# ensure models/{custom_cnn,vgg16}.keras and models/class_names.json exist
python app/app.py
# PORT=8080 MODELS_DIR=/path/to/models python app/app.py
```

Missing weights → app still starts with setup instructions (no crash).

### Dokploy

1. Connect this repo / build the `Dockerfile`.
2. Env: `PORT=7860` (or mapped port); optional `MODELS_DIR=/app/models`.
3. Provide weights (volume mount, bake-in, or `download_models.sh` + `RELEASE_BASE`).
4. Expose the port and paste the public URL above.

## Training setup

224×224 · batch 32 · Adam · sparse categorical cross-entropy · softmax ·  
LR 1e-3 (CNN + VGG head), 1e-5 (fine-tune) · EarlyStopping + ReduceLROnPlateau + ModelCheckpoint ·  
Augmentation on train only: flip, rotation, zoom, brightness ·  
CNN: `/255.0` · VGG16: `preprocess_input`.

## Results (test set)

Fill from `results/comparison.csv` after a **full** GPU training run:

| Metric | Custom CNN | VGG16 |
|---|---|---|
| Accuracy | – | – |
| Precision (macro) | – | – |
| Recall (macro) | – | – |
| F1-score (macro) | – | – |
| Test loss | – | – |
| Training time | – | – |

## Team

Khalid Nasser Al Rooshdi · Hassan Ali Harib Al-Hasani · Ehab Hamed Said Al-Musalami
