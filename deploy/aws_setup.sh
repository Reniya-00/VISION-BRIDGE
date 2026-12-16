#!/usr/bin/env bash
# Vision Bridge - one-time setup on an AWS EC2 Ubuntu server.
# Run from inside the project folder:   bash deploy/aws_setup.sh
set -euo pipefail

APP_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$APP_DIR"

echo "== 1. System packages"
sudo apt-get update -y
sudo apt-get install -y python3-venv python3-pip libgl1 libglib2.0-0 ffmpeg wget

echo "== 2. Python environment"
python3 -m venv .venv
.venv/bin/pip install --upgrade pip

echo "== 3. PyTorch (GPU if this server has an NVIDIA card, else CPU)"
if command -v nvidia-smi >/dev/null 2>&1; then
    .venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
else
    .venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
fi

echo "== 4. App packages"
.venv/bin/pip install -r requirements.txt

echo "== 5. Face models (attendance)"
mkdir -p models database
ZOO="https://github.com/opencv/opencv_zoo/raw/main/models"
[ -f models/face_detection_yunet_2023mar.onnx ] || \
    wget -q -O models/face_detection_yunet_2023mar.onnx "$ZOO/face_detection_yunet/face_detection_yunet_2023mar.onnx"
[ -f models/face_recognition_sface_2021dec.onnx ] || \
    wget -q -O models/face_recognition_sface_2021dec.onnx "$ZOO/face_recognition_sface/face_recognition_sface_2021dec.onnx"

echo "== 6. Start automatically (also after reboot)"
sed -e "s|__APP_DIR__|$APP_DIR|g" -e "s|__USER__|$USER|g" deploy/visionbridge.service \
    | sudo tee /etc/systemd/system/visionbridge.service >/dev/null
sudo systemctl daemon-reload
sudo systemctl enable --now visionbridge

.venv/bin/python -c "import torch; print('GPU available:', torch.cuda.is_available())"
IP="$(curl -s --max-time 3 https://checkip.amazonaws.com || echo YOUR-SERVER-IP)"
echo "Done. Open:  http://$IP:8501"
