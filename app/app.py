"""Plant Disease Detection – Gradio web demo.

Upload a leaf photo, choose a model, get top-5 predicted diseases.

From repo root:
  python app/app.py

Dokploy / Docker:
  PORT from the environment (default 7860).
  Weights from MODELS_DIR (default: <repo>/models).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import gradio as gr
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
IMG_SIZE = 224
MODELS_DIR = Path(os.environ.get("MODELS_DIR", REPO_ROOT / "models")).resolve()
PORT = int(os.environ.get("PORT", os.environ.get("GRADIO_SERVER_PORT", "7860")))
HOST = os.environ.get("HOST", "0.0.0.0")

REQUIRED = ("custom_cnn.keras", "vgg16.keras", "class_names.json")


def _missing_models_message() -> str:
    missing = [name for name in REQUIRED if not (MODELS_DIR / name).exists()]
    lines = [
        "Trained model files are not available yet.",
        f"Expected directory: {MODELS_DIR}",
        "Required files:",
        "  - custom_cnn.keras",
        "  - vgg16.keras",
        "  - class_names.json",
    ]
    if missing:
        lines.append("Missing: " + ", ".join(missing))
    lines.extend(
        [
            "",
            "How to obtain them:",
            "  1. Train: python scripts/train.py --help",
            "     or run notebooks/plant_disease_cnn_vs_vgg16.ipynb",
            "  2. Or: bash scripts/download_models.sh  (set RELEASE_BASE)",
            "  3. Copy files into models/, then restart this app.",
        ]
    )
    return "\n".join(lines)


def load_artifacts():
    """Load class names and models. Returns (artifacts_dict, error_message)."""
    missing = [name for name in REQUIRED if not (MODELS_DIR / name).exists()]
    if missing:
        return None, _missing_models_message()

    try:
        from tensorflow import keras
    except Exception as exc:  # pragma: no cover
        return None, f"TensorFlow failed to import: {exc}"

    try:
        with open(MODELS_DIR / "class_names.json", encoding="utf-8") as f:
            class_names = json.load(f)

        models = {
            "VGG16 (transfer learning)": (
                keras.models.load_model(MODELS_DIR / "vgg16.keras"),
                keras.applications.vgg16.preprocess_input,
            ),
            "Custom CNN": (
                keras.models.load_model(MODELS_DIR / "custom_cnn.keras"),
                lambda x: x / 255.0,
            ),
        }
        return {"class_names": class_names, "models": models}, None
    except Exception as exc:
        return None, f"Failed to load models from {MODELS_DIR}:\n{exc}"


ARTIFACTS, LOAD_ERROR = load_artifacts()


def predict(image, model_name):
    if LOAD_ERROR:
        return {"error": LOAD_ERROR}
    if image is None:
        return {}
    model, preprocess = ARTIFACTS["models"][model_name]
    class_names = ARTIFACTS["class_names"]
    img = image.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    x = preprocess(np.expand_dims(np.array(img, dtype="float32"), 0))
    probs = model.predict(x, verbose=0)[0]
    top5 = np.argsort(probs)[::-1][:5]
    return {
        class_names[i].replace("___", " – ").replace("_", " "): float(probs[i])
        for i in top5
    }


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="Plant Disease Detection") as demo:
        gr.Markdown("# Plant Disease Detection")
        gr.Markdown(
            "CSDS4208 Deep Learning Project – Custom CNN vs VGG16 "
            "on 38 plant disease classes."
        )
        if LOAD_ERROR:
            gr.Markdown(
                "### Models not loaded\n"
                "The demo UI is up, but predictions are disabled until "
                "weights are present.\n\n"
                f"```\n{LOAD_ERROR}\n```"
            )
            gr.Textbox(
                value=LOAD_ERROR,
                label="Setup required",
                lines=12,
                interactive=False,
            )
        else:
            model_names = list(ARTIFACTS["models"].keys())
            with gr.Row():
                image_in = gr.Image(type="pil", label="Leaf image")
                model_in = gr.Radio(
                    model_names, value=model_names[0], label="Model"
                )
            out = gr.Label(num_top_classes=5, label="Prediction")
            btn = gr.Button("Predict", variant="primary")
            btn.click(fn=predict, inputs=[image_in, model_in], outputs=out)
    return demo


demo = build_demo()

if __name__ == "__main__":
    print(f"MODELS_DIR={MODELS_DIR}")
    if LOAD_ERROR:
        print(LOAD_ERROR)
        print("Launching Gradio with a clear setup message (no crash).")
    demo.launch(server_name=HOST, server_port=PORT)
