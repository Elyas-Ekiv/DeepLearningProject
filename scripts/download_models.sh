#!/usr/bin/env bash
# Download trained weights into models/ from a GitHub Release (or any URL).
# After you train on Kaggle/GPU, create a Release with:
#   custom_cnn.keras  vgg16.keras  class_names.json
# then set RELEASE_BASE to that release download prefix.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODELS_DIR="${MODELS_DIR:-$ROOT/models}"
mkdir -p "$MODELS_DIR"

# Example (replace after publishing a release):
# RELEASE_BASE="https://github.com/Elyas-Ekiv/DeepLearningProject/releases/download/v1.0.0"
RELEASE_BASE="${RELEASE_BASE:-}"

if [[ -z "$RELEASE_BASE" ]]; then
  cat <<EOF
RELEASE_BASE is not set.

Train first, then either:
  1) Copy outputs/* into models/ manually, or
  2) Upload weights to a GitHub Release and run:
       RELEASE_BASE=https://github.com/<user>/DeepLearningProject/releases/download/<tag> \\
         bash scripts/download_models.sh

Required files: custom_cnn.keras  vgg16.keras  class_names.json
EOF
  exit 1
fi

for f in custom_cnn.keras vgg16.keras class_names.json; do
  echo "Downloading $f …"
  curl -fL "$RELEASE_BASE/$f" -o "$MODELS_DIR/$f"
done

echo "Models ready in $MODELS_DIR"
ls -lh "$MODELS_DIR"
