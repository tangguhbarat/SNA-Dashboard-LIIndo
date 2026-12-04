#!/usr/bin/env bash
# ==============================================================================
# ONE-CLICK UBUNTU SERVER INSTALLER FOR LII 24/7 AUTO-PIPELINE
# (Nahdlatul Ulama, Muhammadiyah, BAZNAS)
# Server: chickuro@100.71.56.44 (Core i7, 32GB RAM, Ubuntu LTS)
# Jadwal Otomatis (Staggered agar TIDAK bentrok dengan SNA-KEMENPU!):
#   1. lii-fast30.timer  -> Menit ke :15 & :45 tiap jam (News + X + FB + IndoBERT + Publish)
#   2. lii-daily00.timer -> Tiap jam 01:00 WIB dini hari (YT + IG + Threads + TikTok + SNA + Publish)
#   3. lii-retrain.timer -> Tiap Minggu jam 03:30 WIB (Fine-Tuning IndoBERT Active Learning)
# ==============================================================================
set -euo pipefail

APP_DIR="${APP_DIR:-$HOME/SNA-LII}"
VENV_PY="$APP_DIR/.venv/bin/python"
USER_NAME="$(whoami)"
REAL_HOME="$HOME"
ROOM_HOME="${ROOM_HOME:-$REAL_HOME/rooms/lii}"
ROOM_TMP="$ROOM_HOME/tmp"
LOCKS_DIR="$REAL_HOME/rooms/_locks"
HF_CACHE_DIR="$REAL_HOME/.cache/huggingface"

mkdir -p "$ROOM_HOME" "$ROOM_TMP" "$LOCKS_DIR" "$HF_CACHE_DIR" "$ROOM_HOME/.config" "$ROOM_HOME/.cache" "$ROOM_HOME/.local/share"
for prof in .lii_tw_scraper_profile .lii_tiktok_scraper_profile .lii_ig_scraper_profile .lii_threads_scraper_profile .lii_facebook_scraper_profile; do
    if [ -d "$REAL_HOME/$prof" ] && [ ! -d "$ROOM_HOME/$prof" ]; then
        mv "$REAL_HOME/$prof" "$ROOM_HOME/$prof" && echo "[MIGRATED] $prof -> $ROOM_HOME/$prof" || true
    fi
done
if [ -d "$REAL_HOME/.local/share/undetected_chromedriver" ] && [ ! -d "$ROOM_HOME/.local/share/undetected_chromedriver" ]; then
    cp -a "$REAL_HOME/.local/share/undetected_chromedriver" "$ROOM_HOME/.local/share/" || true
fi

echo "[1/5] Memastikan timezone Asia/Jakarta (WIB) & paket sistem headless browser..."
sudo timedatectl set-timezone Asia/Jakarta
sudo apt-get install -y wget gnupg ca-certificates unzip xvfb

if ! command -v google-chrome >/dev/null 2>&1; then
    echo "Menginstal Google Chrome Stable untuk headless scraping..."
    wget -q -O /tmp/google-chrome.deb https://dl.google.com/linux/direct/google-chrome-stable_current_amd64.deb
    sudo apt-get install -y /tmp/google-chrome.deb
    rm -f /tmp/google-chrome.deb
fi

echo "[2/5] Menginstal paket Python scraper, PyTorch CPU & Transformers di .venv..."
"$APP_DIR/.venv/bin/pip" install -q python-dotenv requests beautifulsoup4 lxml feedparser selenium webdriver-manager undetected-chromedriver playwright nest_asyncio scikit-learn googlesearch-python psutil
if ! "$VENV_PY" -c "import torch, transformers" >/dev/null 2>&1; then
    "$APP_DIR/.venv/bin/pip" install -q torch --index-url https://download.pytorch.org/whl/cpu
    "$APP_DIR/.venv/bin/pip" install -q transformers safetensors accelerate
fi

echo "[3/5] Menginisialisasi SQLite Master Warehouse LII & cabang data-live..."
cd "$APP_DIR"
"$VENV_PY" -m server_pipeline.orchestrator --mode init

echo "[4/5] Mendaftarkan Systemd Services & Timers LII (Staggered dari KemenPU)..."

# --- A. Siklus 30 Menit pada :15 dan :45 (News, X, Facebook) ---
sudo tee /etc/systemd/system/lii-fast30.service > /dev/null << EOF
[Unit]
Description=LII 30-Minute Auto Scraper & IndoBERT Labeler (News, X, FB)
After=network-online.target
Wants=network-online.target

[Service]
Type=oneshot
User=${USER_NAME}
WorkingDirectory=${APP_DIR}
Environment="HOME=${ROOM_HOME}"
Environment="TMPDIR=${ROOM_TMP}"
Environment="XDG_CONFIG_HOME=${ROOM_HOME}/.config"
Environment="XDG_CACHE_HOME=${ROOM_HOME}/.cache"
Environment="XDG_DATA_HOME=${ROOM_HOME}/.local/share"
Environment="HF_HOME=${HF_CACHE_DIR}"
Environment="SNA_ROOM_HOME=${ROOM_HOME}"
Environment="SNA_ROOM_LOCK_DIR=${LOCKS_DIR}"
PrivateTmp=yes
ExecStart=/usr/bin/xvfb-run -a --server-args="-screen 0 1920x1080x24" ${VENV_PY} -m server_pipeline.orchestrator --mode fast30
TimeoutStartSec=1800
EOF

sudo tee /etc/systemd/system/lii-fast30.timer > /dev/null << 'EOF'
[Unit]
Description=Run LII Fast Scraper every 30 minutes (06:15 - 23:45 WIB)

[Timer]
OnCalendar=*-*-* 06,07,08,09,10,11,12,13,14,15,16,17,18,19,20,21,22,23:15,45:00
Persistent=false
RandomizedDelaySec=15

[Install]
WantedBy=timers.target
EOF

# --- B. Siklus Malam 03:00 - 06:00 WIB (YouTube, IG, Threads, TikTok + Full SNA) ---
sudo tee /etc/systemd/system/lii-daily00.service > /dev/null << EOF
[Unit]
Description=LII Overnight 03:00-06:00 WIB Scraper & SNA Rebuilder (YT, IG, Threads, TikTok)
After=network-online.target
Wants=network-online.target

[Service]
Type=oneshot
User=${USER_NAME}
WorkingDirectory=${APP_DIR}
Environment="HOME=${ROOM_HOME}"
Environment="TMPDIR=${ROOM_TMP}"
Environment="XDG_CONFIG_HOME=${ROOM_HOME}/.config"
Environment="XDG_CACHE_HOME=${ROOM_HOME}/.cache"
Environment="XDG_DATA_HOME=${ROOM_HOME}/.local/share"
Environment="HF_HOME=${HF_CACHE_DIR}"
Environment="SNA_ROOM_HOME=${ROOM_HOME}"
Environment="SNA_ROOM_LOCK_DIR=${LOCKS_DIR}"
PrivateTmp=yes
ExecStart=/usr/bin/xvfb-run -a --server-args="-screen 0 1920x1080x24" ${VENV_PY} -m server_pipeline.orchestrator --mode daily00
TimeoutStartSec=10500
EOF

sudo tee /etc/systemd/system/lii-daily00.timer > /dev/null << 'EOF'
[Unit]
Description=Run LII Overnight Social Scraper daily at 03:00 WIB (until ~05:55 WIB)

[Timer]
OnCalendar=*-*-* 03:00:00
Persistent=true

[Install]
WantedBy=timers.target
EOF

# --- C. Siklus Mingguan Minggu 03:30 WIB (IndoBERT Active-Learning Retrain) ---
sudo tee /etc/systemd/system/lii-retrain.service > /dev/null << EOF
[Unit]
Description=LII Weekly IndoBERT Active-Learning Fine-Tuning
After=network-online.target

[Service]
Type=oneshot
User=${USER_NAME}
WorkingDirectory=${APP_DIR}
Environment="HOME=${ROOM_HOME}"
Environment="TMPDIR=${ROOM_TMP}"
Environment="XDG_CONFIG_HOME=${ROOM_HOME}/.config"
Environment="XDG_CACHE_HOME=${ROOM_HOME}/.cache"
Environment="XDG_DATA_HOME=${ROOM_HOME}/.local/share"
Environment="HF_HOME=${HF_CACHE_DIR}"
Environment="SNA_ROOM_HOME=${ROOM_HOME}"
Environment="SNA_ROOM_LOCK_DIR=${LOCKS_DIR}"
PrivateTmp=yes
ExecStart=${VENV_PY} -m server_pipeline.orchestrator --mode retrain
TimeoutStartSec=14400
EOF

sudo tee /etc/systemd/system/lii-retrain.timer > /dev/null << 'EOF'
[Unit]
Description=Run LII Weekly IndoBERT Retraining every Sunday at 05:45 WIB

[Timer]
OnCalendar=Sun *-*-* 05:45:00
Persistent=true

[Install]
WantedBy=timers.target
EOF

echo "[5/5] Mengaktifkan seluruh jadwal otomatis LII..."
sudo systemctl daemon-reload
sudo systemctl enable --now lii-fast30.timer lii-daily00.timer lii-retrain.timer

echo "=================================================================="
echo "SUKSES! Jadwal Otomatis Server LII + KemenPU Aktif Berdampingan:"
systemctl list-timers --all | grep -E "lii-|kemenpu-" || true
echo "=================================================================="
