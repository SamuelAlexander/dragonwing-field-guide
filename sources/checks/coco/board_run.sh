#!/bin/bash
# The board runs behind results/2026-12-27-coco: bash board_run.sh VENV, in a folder with prepare.py, detect.py, images.txt, jpg/ and m/ (models).
# Everything on the board's own QAIRT 2.46 first, then YOLOX again on 2.50 in Qualcomm's container, which borrows the board's Python (as in ../04/container_run.sh).
cd "$(dirname "$0")" || exit 1
VENV=$1; PY="$VENV/bin/python -B"
IMAGE=artifacts.codelinaro.org/iot-solutions-microservices/qimsdk-python@sha256:92fe270aeda45040d20d500a299d0b24114beadd824bd4873cd7bb724a799f4e   # 2.1.0
mkdir -p log out t
hot() { echo "hottest zone $(cat /sys/class/thermal/thermal_zone*/temp 2>/dev/null | sort -n | tail -1) millidegrees C, $(date '+%d %b %Y %H:%M:%S %Z')"; }
{ hot; . /etc/os-release; echo "Dragonwing IQ-9075 EVK, $PRETTY_NAME, kernel $(uname -r), governor $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
  dpkg-query -W -f '${Package} ${Version}\n' 'qairt*' 'libqnn*' 'tensorflow-lite-qcom*' 2>/dev/null
  $PY -c 'import platform, importlib.metadata as m; print("Python", platform.python_version(), "ai-edge-litert", m.version("ai-edge-litert"), "numpy", m.version("numpy"))'
  sha256sum *.py images.txt m/*; } > log/versions.log 2>&1
$PY prepare.py images.txt jpg t gray black stretch > log/runs.log 2>&1 || exit 2

run() { echo "\$ python3 detect.py m/$1.tflite $2 t/$3.npy out/$4.npz $5"; $PY detect.py m/$1.tflite $2 t/$3.npy out/$4.npz $5 2>&1 | grep -v 'Starting stage\|Completed stage'; echo "exit ${PIPESTATUS[0]}"; }
{ run yolox_w8a8 htp gray yolox_w8a8_htp
  run yolox_w8a8 cpu gray yolox_w8a8_cpu
  run yolox_float cpu gray yolox_float_cpu
  run yolo26n_float htp gray yolo26n_float_htp
  run yolo26n_sigmoid_w8a8 htp gray yolo26n_sigmoid_w8a8_htp
  run yolo26n_float cpu gray yolo26n_float_cpu
  run yolo26n_sigmoid_w8a8 cpu gray yolo26n_sigmoid_w8a8_cpu
  run yolox_w8a8 htp black yolox_w8a8_htp_black
  run yolox_w8a8 htp stretch yolox_w8a8_htp_stretch
  run yolox_w8a8 htp gray yolox_w8a8_htp_bgr --bgr
  run yolox_float cpu gray yolox_float_cpu_bgr --bgr
} >> log/runs.log

cat > inside.sh <<'IN'
echo "container qimsdk-python 2.1.0, QAIRT $(grep -a -o -m1 -E 'v2\.[0-9]{2}\.[0-9]+\.[0-9]+' /usr/lib/libQnnHtp.so | head -1)"
for m in yolox_w8a8 yolox_float; do echo "\$ python3 detect.py m/$m.tflite htp t/gray.npy out/${m}_htp250.npz"; python3.12 detect.py m/$m.tflite htp t/gray.npy out/${m}_htp250.npz 2>&1 | grep -v 'Starting stage\|Completed stage'; echo "exit ${PIPESTATUS[0]}"; done
chown "$OWNER" out/*htp250.npz
IN
timeout 400 docker run --rm --name field-guide-coco --env-file /etc/docker/env/qimsdk.env --device qualcomm.com/device=qimsdk \
  -v "$PWD":/w -v "$VENV"/lib/python3.12/site-packages:/packages:ro -v /usr/bin/python3.12:/usr/bin/python3.12:ro -v /usr/lib/python3.12:/usr/lib/python3.12:ro \
  -e PYTHONPATH=/packages -e PYTHONDONTWRITEBYTECODE=1 -e OWNER="$(id -u):$(id -g)" -w /w --entrypoint bash "$IMAGE" inside.sh > log/container.log 2>&1
hot >> log/versions.log
echo finished >> log/runs.log
