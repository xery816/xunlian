#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

pip install -r requirements.txt
python scripts/Kfenge.py --copy
rm -rf runs/kfold_train
python scripts/Ktrain.py
