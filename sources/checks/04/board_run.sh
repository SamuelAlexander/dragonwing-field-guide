#!/bin/bash
# The board runs behind results/2026-12-27-board: TIMED="model model" bash board_run.sh PYTHON, in a folder with time_model.py, compare.py, whole_graph.py
# (scripts/printed.py writes them), outputs.py, look.py, m/ (models) and in/ (inputs). Without TIMED it skips the timing.
# It pins the CPU governor and puts back what it found, also after an error.
cd "$(dirname "$0")" || exit 1
PY="$1 -B"
gov=/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor
before=$(cat $gov)
trap 'echo "$before" | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor > /dev/null; echo "governor back to $(cat $gov)"' EXIT
mkdir -p log
hot() { echo "hottest zone $(cat /sys/class/thermal/thermal_zone*/temp 2>/dev/null | sort -n | tail -1) millidegrees C, $(date '+%d %b %Y %H:%M')"; }

{ date '+%d %b %Y'; . /etc/os-release; echo "Dragonwing IQ-9075 EVK, $PRETTY_NAME, kernel $(uname -r)"
  dpkg-query -W -f '${Package} ${Version}\n' 'qairt*' 'libqnn*' 'tensorflow-lite-qcom*' 2>/dev/null
  $PY -c 'import platform, importlib.metadata as m; print("Python", platform.python_version(), "ai-edge-litert", m.version("ai-edge-litert"), "numpy", m.version("numpy"))'
  echo "governor found: $before"; hot; sha256sum time_model.py compare.py m/*; } > log/versions.log 2>&1

echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor > /dev/null

# 1. time_model.py as printed in chapter 3: three rounds in turns
[ -n "$TIMED" ] && for round in 1 2 3; do
  echo "## round $round, $(hot)"
  for m in $TIMED; do
    for how in "cpu" "htp" "htp 1" "htp 2"; do
      echo "\$ python3 time_model.py $m.tflite $how"; $PY time_model.py m/$m.tflite $how 2>&1; echo "exit $?"
    done
  done
done > log/time_model.raw.log.new; [ -s log/time_model.raw.log.new ] && mv log/time_model.raw.log.new log/time_model.raw.log; rm -f log/time_model.raw.log.new

# 2. compare.py as printed in chapter 4
cmp() { echo "\$ python3 compare.py $1.tflite ${*:2}"; $PY compare.py m/$1.tflite "${@:2}" 2>&1; echo "exit $?"; }
{ cmp yolox_w8a8 in/u8/*.npy; cmp yolox_float in/f32/*.npy; cmp yolo26n_float in/f32/*.npy; cmp heads_float in/heads/*.npy; cmp face_attrib_net in/faces/*.npy; } > log/compare.raw.log
{ cmp yolo26n_old_w8a8 in/bus_nchw/bus.npy; for m in join sigmoid; do cmp yolo26n_${m}_w8a8 in/f32/*.npy; done; } > log/flat_scores.raw.log
{ for m in bytes picture_cast picture_io; do cmp $m in/ramp.npy; done; for m in class_cast class_int class_bytes; do cmp $m in/scores.npy; done; } > log/zeros.raw.log

$PY look.py > log/look.raw.log 2>&1

# 3. the answers themselves, for scores.py
for b in cpu htp; do
  for m in yolo26n_float yolo26n_join_w8a8 yolo26n_sigmoid_w8a8 yolox_float; do $PY outputs.py m/$m.tflite $b log/${m}_$b.npz in/f32/*.npy > /dev/null 2>&1; done
  $PY outputs.py m/yolox_w8a8.tflite $b log/yolox_w8a8_$b.npz in/u8/*.npy > /dev/null 2>&1
  $PY outputs.py m/yolo26n_old_w8a8.tflite $b log/yolo26n_old_w8a8_$b.npz in/bus_nchw/bus.npy > /dev/null 2>&1
done
hot >> log/versions.log
