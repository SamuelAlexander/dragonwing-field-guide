#!/bin/bash
# The same files on QAIRT 2.50, inside Qualcomm's QIM SDK container: bash container_run.sh VENV, in the folder of board_run.sh, after it.
# The image has Python 3.13, so it borrows the board's Python 3.12 and the project's packages, read-only. Nothing gets installed.
cd "$(dirname "$0")" || exit 1
IMAGE=artifacts.codelinaro.org/iot-solutions-microservices/qimsdk-python@sha256:92fe270aeda45040d20d500a299d0b24114beadd824bd4873cd7bb724a799f4e   # 2.1.0
gov=/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor; before=$(cat $gov)
trap 'echo "$before" | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor > /dev/null; echo "governor back to $(cat $gov)"' EXIT
echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor > /dev/null
cat > inside.sh <<'IN'
cmp() { echo "\$ python3 compare.py $1.tflite ${*:2}"; python3.12 compare.py m/$1.tflite "${@:2}" 2>&1; echo "exit $?"; }
{ echo "container qimsdk-python 2.1.0, QAIRT $(grep -a -o -m1 -E 'v2\.[0-9]{2}\.[0-9]+\.[0-9]+' /usr/lib/libQnnHtp.so | head -1)"
  python3.12 -c 'import platform, importlib.metadata as m; print("Python", platform.python_version(), "ai-edge-litert", m.version("ai-edge-litert"), "numpy", m.version("numpy"))'
  echo '$ python3 look.py'; python3.12 look.py 2>&1; } > log/container_look.raw.log
{ for m in bytes picture_cast picture_io; do cmp $m in/ramp.npy; done; for m in class_cast class_int class_bytes; do cmp $m in/scores.npy; done; } > log/container_zeros.raw.log
{ cmp yolox_float in/f32/*.npy; cmp yolox_w8a8 in/u8/*.npy; cmp yolo26n_float in/f32/*.npy; cmp heads_float in/heads/*.npy; cmp face_attrib_net in/faces/*.npy; } > log/container_compare.raw.log
mkdir -p log/container
for round in 1 2 3; do echo "## round $round"; for m in yolox_w8a8 yolox_float; do for how in "htp" "htp 1"; do echo "\$ python3 time_model.py $m.tflite $how"; python3.12 time_model.py m/$m.tflite $how 2>&1; done; done; done > log/container_time.raw.log
for m in yolo26n_float yolo26n_join_w8a8 yolo26n_sigmoid_w8a8 yolox_float; do python3.12 outputs.py m/$m.tflite htp log/container/${m}_htp.npz in/f32/*.npy > /dev/null 2>&1; done
python3.12 outputs.py m/yolox_w8a8.tflite htp log/container/yolox_w8a8_htp.npz in/u8/*.npy > /dev/null 2>&1
python3.12 outputs.py m/yolo26n_old_w8a8.tflite htp log/container/yolo26n_old_w8a8_htp.npz in/bus_nchw/bus.npy > /dev/null 2>&1
chown -R "$OWNER" log
IN
timeout 400 docker run --rm --name field-guide-check --env-file /etc/docker/env/qimsdk.env --device qualcomm.com/device=qimsdk \
  -v "$PWD":/w -v "$1"/lib/python3.12/site-packages:/packages:ro -v /usr/bin/python3.12:/usr/bin/python3.12:ro -v /usr/lib/python3.12:/usr/lib/python3.12:ro \
  -e PYTHONPATH=/packages -e PYTHONDONTWRITEBYTECODE=1 -e OWNER="$(id -u):$(id -g)" -w /w --entrypoint bash "$IMAGE" inside.sh
