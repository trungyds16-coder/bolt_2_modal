#!/usr/bin/env bash
set -euo pipefail

echo "=== [1/4] Installing system tools (rclone, kalign, curl, unzip) ==="
if ! command -v rclone >/dev/null 2>&1 || ! command -v kalign >/dev/null 2>&1; then
  if command -v apt-get >/dev/null 2>&1 && [ "$(id -u)" -eq 0 ]; then
    apt-get update -y
    apt-get install -y rclone kalign curl unzip libxrender1 libxext6
  elif command -v sudo >/dev/null 2>&1; then
    sudo apt-get update -y
    sudo apt-get install -y rclone kalign curl unzip libxrender1 libxext6
  else
    echo "WARN: no root/sudo for apt-get; installing standalone rclone binary into ~/.local/bin if missing..."
    mkdir -p "$HOME/.local/bin"
    if ! command -v rclone >/dev/null 2>&1; then
      curl -fsSL https://rclone.org/install.sh | bash || true
    fi
  fi
fi

echo "=== [2/4] Installing Chai-1 + pyarrow (Parquet required by a3m-to-pqt) ==="
python -m pip install --upgrade "chai_lab>=0.6.0,<1.0.0" pyarrow requests

echo "=== [3/4] Verifying packages & CLI ==="
python -c "import chai_lab, pyarrow; print('OK: chai_lab + pyarrow installed')"
rclone version | head -n 2

echo "=== [4/4] Next: Connect Google Drive once on CPU Studio ==="
echo "Option A (recommended): paste RCLONE_CONF_TEXT (same base64 secret as Modal) into Lightning Studio Env Vars, OR run:"
echo "  export RCLONE_CONF_TEXT='<base64_tu_secret_modal>'"
echo "  export RCLONE_REMOTE='gdrive_trung:AbAg_Consensus_42'"
echo "Option B: run 'rclone config file' / copy rclone.conf to ~/.config/rclone/rclone.conf (auto-detected)."
echo ""
echo "Then run CPU Prep (\$0 GPU):"
echo "  python scripts/lightning_gpu_companion.py --mode prep_cpu --csv data/complexes_41.csv"
echo "  python scripts/lightning_gpu_companion.py --mode prep_cpu --csv data/complexes_viral_150.csv"
echo ""
echo "Finally switch Studio to GPU and fold (pure GPU):"
echo "  python scripts/lightning_gpu_companion.py --mode fold --csv data/complexes_41.csv --start_idx 0 --limit 41"
