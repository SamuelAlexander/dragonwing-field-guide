# How fast is it, and how to measure without fooling yourself

For months my NPU numbers were slower than they had to be.

The models ran, the numbers looked fine, and the NPU sat at low clock the whole time, because of a setting I didn't know existed. Most slow numbers I've met since had an equally dull cause. This chapter starts with those.

## The short answers

| Question | Answer |
|---|---|
| Why is my number slower than AI Hub's? | The farm clocks its NPU to burst unless you ask otherwise. Your delegate asks for nothing. In that state the board took 1.4 to 2.1 times as long as the farm. [More](#why-is-my-number-slower-than-ai-hubs) |
| Which performance mode? | Set `htp_performance_mode` to `"1"`. It made most of my models 1.4 to 1.8 times faster, and a few tiny ones more. `"2"` is burst, another 9 to 14% faster on the eight models I tried. [More](#which-performance-mode) |
| One NPU core or two? | Two, if the NPU is your slowest stage. If it isn't, the second core buys nothing, so time both. [More](#one-npu-core-or-two) |
| Why does the first inference take seconds? | It's the load. The delegate prepares the graph for the NPU, for 1 second to over a minute. Give it a cache folder and it does this once. [More](#why-does-the-first-inference-take-seconds) |
| Why does a 6 ms model give me 30 FPS? | Your camera sends 30, or your own CPU code takes the rest of the time. [More](#why-does-a-6-ms-model-give-me-30-fps) |
| What must I write beside a number? | Board, runtime, model, input size, precision, mode, governor, number of runs, and what was inside the timer. [More](#what-must-i-write-beside-a-number) |

### How to read the numbers here

Every number links to the public file it came from, or says that the log isn't public yet. Unless a row says otherwise, it means: Dragonwing IQ-9075 EVK, Ubuntu 24.04, a `.tflite` model on NPU core 0 through the QNN TFLite delegate, delegate mode left at its default, CPU governor pinned to `performance`, the mean of 50 runs after 5 warm-up runs. Sizes are width x height. `w8a8` is 8-bit weights and 8-bit values between the layers.

Many rows end with the name of a setup from this table. Three of them are the board's own Python with its own QAIRT, and only the LiteRT version differs.

| Setup | What it is | Used for |
|---|---|---|
| **LiteRT 2.1.6** | On the board itself, QAIRT 2.46 | [depth models](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/board_env.log#L4-L7), [V-JEPA](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/board-run-2026-12-10.md?plain=1#L1-L5), [RTMDet, HRNet, YOLOX sample](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/results/bench/README.md?plain=1#L8-L9) |
| **LiteRT 2.4.1** | On the board itself, QAIRT 2.46 | [YOLOX-s smoke and fire](https://github.com/SamuelAlexander/dragonwing-smoke-fire/blob/623afdf2a6cb5068922d4e99b27cec9187f0accf/results/board_env.log#L8-L22) |
| **LiteRT not logged** | On the board itself, [QAIRT 2.46](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/results/bench/README.md?plain=1#L8-L9) | YOLOv11n, YOLO26n, the gaze models, YOLOX-s shelf, DM-Count. I should have logged it. |
| **container** | IMSDK (QIM SDK) 2.1, in Qualcomm's container, [QAIRT 2.50](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/README.md?plain=1#L326) | whole apps |

"Measured, not published yet" means I ran it on the same board and the log isn't public. The mode, clock and graph-cache figures marked that way are from 3 Nov 2026, with LiteRT 2.1.6, 50 runs after 10 warm-ups. "Read, not measured" means it comes from a document. For the time of each model, see [Will my model run on the NPU?](02-will-my-model-run.md)

## The recipe

This is how I measure now. My oldest guides skipped steps 3 and 7, and their numbers show it.

1. **Let the board go idle.** Stop everything else, wait about five minutes, then write down the hottest thermal zone. My idle readings were [47.2 °C](https://github.com/SamuelAlexander/dragonwing-near-miss-twin/blob/809bff587f57b06a15ffed724060e18161e3e159/results/gate3_final/speed.json#L4) and [48.7 °C](https://github.com/SamuelAlexander/dragonwing-shelf-monitor/blob/9ad57f13bc6bdc181afcb0b452113c3dc30e809b/results/bench/README.md?plain=1#L6), and that second run ended at 55.4 °C.

   ```bash
   cat /sys/class/thermal/thermal_zone*/temp 2>/dev/null | sort -n | tail -1    # millidegrees C
   ```

2. **Pin the CPU governor on every core.** `cpupower` isn't installed on my board, so write to the files.

   ```bash
   cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor    # remember this, mine says schedutil
   echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
   ```

3. **Set the NPU's performance mode, and note it.** It's a number in quotes, never a word.
4. **Load the model and time that alone.** Then time the first inference alone.
5. **Warm up, then time.** 5 runs you throw away, 50 you keep. Report mean, p50 and p90. If p90 is far from p50, something else was running, or the clock was moving.
6. **Time three things apart:** the invoke, the invoke with its tensor copies, and the whole pipeline.
7. **Repeat the lot three to five times, in turns.** Model A, B, C, then A, B, C again. Publish the middle round and say how wide the rounds were.
8. **Check that the answers are right.** A fast wrong model is easy to build. See [It runs, but the answers are wrong](04-right-answers.md).
9. **Put the governor back.**

   ```bash
   echo schedutil | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
   ```

In a script, restore the governor in a `trap ... EXIT`, so a crash restores it too. [`bench_all.sh`](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/scripts/bench_all.sh#L18-L43) does that, runs five sweeps, and [`bench.py`](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/scripts/bench.py#L76-L97) keeps the three times apart.

Steps 4 to 6 without the pipeline fit in a short script:

```python
"""Time a .tflite on the IQ-9075: python3 time_model.py MODEL.tflite htp 1"""
import os, sys, time
import numpy as np
from ai_edge_litert.interpreter import Interpreter, load_delegate

path, backend = sys.argv[1], sys.argv[2]            # cpu or htp
mode = sys.argv[3] if len(sys.argv) > 3 else None   # NPU: 0 to 8, left out = the default
now = lambda: time.perf_counter() * 1000

t = now()
if backend == "cpu":
    it = Interpreter(model_path=path, num_threads=8)
else:
    opts = {"backend_type": "htp", "htp_device_id": "0"}   # numbers as strings, never words
    if mode is not None:
        opts["htp_performance_mode"] = mode
    it = Interpreter(model_path=path, experimental_delegates=[
        load_delegate("/usr/lib/libQnnTFLiteDelegate.so", options=opts)])
it.allocate_tensors()
load = now() - t

rng = np.random.default_rng(0)
inputs = []
for d in it.get_input_details():
    x = rng.random(d["shape"]) * (1 if d["dtype"] == np.float32 else 255)
    inputs.append((d["index"], x.astype(d["dtype"])))
outputs = [d["index"] for d in it.get_output_details()]

def run():
    a = now()
    for i, x in inputs:
        it.set_tensor(i, x)
    b = now()
    it.invoke()
    c = now()
    for i in outputs:
        it.get_tensor(i)
    return c - b, now() - a

first = run()[0]
for _ in range(5):
    run()
invoke, copies = np.array([run() for _ in range(50)]).T

gov = "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"
gov = open(gov).read().strip() if os.path.exists(gov) else "unknown"
print(f"{os.path.basename(path)} {backend} mode {mode or 'default'} governor {gov}")
print(f"load {load:.0f} ms, first invoke {first:.1f} ms")
print(f"invoke mean {invoke.mean():.2f} p50 {np.median(invoke):.2f} p90 {np.percentile(invoke, 90):.2f} ms")
print(f"with tensor copies {copies.mean():.2f} ms")
```

I ran this exact script on the board on 27 Dec 2026: five files, four ways each, in three rounds. This is the middle round, invoke only, in ms ([raw log](../results/2026-12-27-board/time_model.raw.log), [versions](../results/2026-12-27-board/versions.log)):

| Model, 640x640 | CPU, 8 threads | NPU, mode not set | Mode `"1"` | Mode `"2"` |
|---|---|---|---|---|
| YOLOX from AI Hub, w8a8 | 34.7 | [5.56](../results/2026-12-27-board/time_model.raw.log#L540) | [3.36](../results/2026-12-27-board/time_model.raw.log#L571) | [3.02](../results/2026-12-27-board/time_model.raw.log#L602) |
| YOLO26n, float | 35.0 | [11.4](../results/2026-12-27-board/time_model.raw.log#L137) | [7.75](../results/2026-12-27-board/time_model.raw.log#L169) | [6.85](../results/2026-12-27-board/time_model.raw.log#L201) |
| YOLO26n, w8a8 | 13.8 | [6.55](../results/2026-12-27-board/time_model.raw.log#L743) | [4.11](../results/2026-12-27-board/time_model.raw.log#L774) | [3.70](../results/2026-12-27-board/time_model.raw.log#L301) |
| YOLO26n, w8a8, exported again | 15.4 | [5.91](../results/2026-12-27-board/time_model.raw.log#L339) | [3.68](../results/2026-12-27-board/time_model.raw.log#L370) | [3.35](../results/2026-12-27-board/time_model.raw.log#L905) |
| YOLO26n, w8a8, [sigmoid first](04-right-answers.md#why-do-my-scores-stop-at-050) | 13.9 | [6.03](../results/2026-12-27-board/time_model.raw.log#L943) | [3.70](../results/2026-12-27-board/time_model.raw.log#L974) | [3.36](../results/2026-12-27-board/time_model.raw.log#L1005) |

*LiteRT 2.1.6, governor pinned, hottest zone [51.2](../results/2026-12-27-board/time_model.raw.log#L1), [53.0](../results/2026-12-27-board/time_model.raw.log#L505) and [54.1 °C](../results/2026-12-27-board/time_model.raw.log#L1009) at the start of each round. The idle temperature before the run is missing from the log.*

With a mode set, the three rounds were within 1.1% of each other. With no mode set they were up to 13% apart. The script also gave my older numbers back: with its tensor copies, YOLO26n in mode `"1"` took [8.16 ms](../results/2026-12-27-board/time_model.raw.log#L170) in float and [4.51 ms](../results/2026-12-27-board/time_model.raw.log#L775) in w8a8, against 8.10 and 4.50 on 3 Nov (measured, not published yet).

## Why is my number slower than AI Hub's?

Same file, same chip, and AI Hub says 5 ms where you get 9. Nothing is wrong with your board.

| Model, input, precision | AI Hub farm | Board, mode not set | Board, mode `"1"` | Source |
|---|---|---|---|---|
| YOLO26n-depth, 768x576, w8a8 | 5.05 ms | 9.32 ms (1.85x) | 5.84 ms (1.16x) | [log](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/aihub_compare.log#L11), LiteRT 2.1.6 |
| YOLO26m-depth, 768x576, w8a8 | 8.64 ms | 14.51 ms (1.68x) | 9.83 ms (1.14x) | [log](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/aihub_compare.log#L13), LiteRT 2.1.6 |
| Depth Anything V2-S, 518x392, w8a8 | 24.46 ms | 41.85 ms (1.71x) | 29.13 ms (1.19x) | [log](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/aihub_compare.log#L6), LiteRT 2.1.6 |
| Depth Anything V2-S, 518x518, w8a8 | 35.05 ms | 73.71 ms (2.10x) | not run | [log](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/aihub_compare.log#L8), LiteRT 2.1.6 |
| V-JEPA 2.1 ViT-B, 384x288, float | 24.37 ms | 38.98 ms (1.60x) | 28.49 ms (1.17x) | [farm](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/export/export-log.md?plain=1#L34), [board](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/bench-384x288.txt#L2-L3), LiteRT 2.1.6 |
| V-JEPA 2.1 ViT-B, 512x384, float | 46.07 ms | 87.84 ms (1.91x) | 62.86 ms (1.36x) | [farm](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/export/export-log.md?plain=1#L33), [board](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/bench_log.csv#L3-L4), LiteRT 2.1.6 |
| YOLOv11n, 640x640, float | 4.97 ms | 9.27 ms (1.87x) | 6.05 ms (LiteRT 2.1.6), not published yet | [farm](https://github.com/SamuelAlexander/dragonwing-yolov11-cpu-to-npu/blob/e6e76b3656edc9877ce79f1a579d13ab71b3ead1/README.md?plain=1#L463), [board](https://github.com/SamuelAlexander/dragonwing-yolov11-cpu-to-npu/blob/e6e76b3656edc9877ce79f1a579d13ab71b3ead1/results/bench_log.csv#L4), LiteRT not logged |
| YOLO26n, 640x640, float | 8.74 ms | 12.43 ms (1.42x) | [7.75 ms](../results/2026-12-27-board/time_model.raw.log#L169) (0.89x), LiteRT 2.1.6 | [farm](https://github.com/SamuelAlexander/dragonwing-yolo26-cpu-to-npu/blob/5e5e97683da734af726fbf133030788f1d35206f/README.md?plain=1#L450), [board](https://github.com/SamuelAlexander/dragonwing-yolo26-cpu-to-npu/blob/5e5e97683da734af726fbf133030788f1d35206f/results/bench_log.csv#L4), LiteRT not logged |

There are two reasons, and you can check both.

**The farm runs in burst.** AI Hub's [API page](https://workbench.aihub.qualcomm.com/docs/hub/api.html) lists the profile option `qnn_htp_performance_mode` with `kHtpBurst` as its default (read 26 Dec 2026). My [profile jobs](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/scripts/aihub_quantize.py#L140) passed no options, so that's what they should have used. The delegate on your board starts from the other end. Its [option table](https://docs.qualcomm.com/bundle/publicresource/80-63442-10/topics/options.md) gives 0, "Default", and [Qualcomm's notes](https://docs.qualcomm.com/bundle/publicresource/80-63442-10/topics/support.md) say that this mode "doesn't perform any specific voting": the delegate asks for no clock, and the NPU picks for itself (both read 26 Dec 2026).

**The farm's headline is its best run.** I compared `estimated_inference_time` with the list of all inference times in twelve saved profiles, [eight of depth models](https://github.com/SamuelAlexander/dragonwing-monocular-depth/tree/0c387ed4706008a8557a308d398989df17b465bc/results/aihub_profiles) and [four of V-JEPA](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/tree/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/export). In all twelve it equals the fastest of 100 runs. The median was 0.4 to 6.8% slower. For V-JEPA at 512x384 the headline is [46.07 ms](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/export/profile-512x384.json#L3) and the median of the 100 is 48.20 ms.

So compare like with like: your board in mode `"2"` against the farm as it comes, or your board in mode `"1"` against a farm job that asks for it. The API page's syntax for the second is below. I haven't submitted a job with it yet.

```python
hub.submit_profile_job(model=model, device=device,
    options="--tflite_options qnn_htp_performance_mode=kHtpSustainedHighPerformance")
```

I did run a few models in burst on the board (measured, not published yet). A big float segmentation network at 512x512, through ONNX Runtime 1.32.0 with `onnxruntime-qnn` 2.9.0, took 275 ms against the farm's 274. With LiteRT 2.1.6, YOLOv11n float took 5.49 ms against 4.97, Depth Anything V2-S w8a8 at 518x392 took 27.59 against 24.46, and YOLO26n float took 7.18 against 8.74, so the board can win too. The farm's QAIRT may differ from yours, and I haven't separated that out.

What a farm profile is good for: comparing two builds of your model, and seeing whether every layer landed on the NPU, before you own a board. Don't quote it as your latency.

## Which performance mode?

Mode `"1"`. Leave it unset only when you want to compare with older numbers, and that includes most of mine.

| Model, input, precision | Not set | Mode `"1"` | Faster by | Source |
|---|---|---|---|---|
| V-JEPA 2.1 ViT-B, 512x384, float | 87.84 ms | 62.86 ms | 1.40x | [log](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/bench_log.csv#L3-L4), LiteRT 2.1.6 |
| DM-Count, 960x544, float | 143.87 ms | 102.42 ms | 1.40x | [log](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/results/bench_log.csv#L2-L3), LiteRT not logged |
| DM-Count, 960x544, w8a8 | 21.34 ms | 15.52 ms | 1.38x | [log](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/results/bench_log.csv#L4-L5), LiteRT not logged |
| Depth Anything V2-S, 518x392, w8a8 | 41.85 ms | 29.13 ms | 1.44x | [log](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/bench_log.csv#L3), [log](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/bench_log.csv#L18), LiteRT 2.1.6 |
| YOLO26n-depth, 768x576, w8a8 | 9.32 ms | 5.84 ms | 1.60x | [log](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/bench_log.csv#L12), [log](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/bench_log.csv#L19), LiteRT 2.1.6 |
| YOLOX-s smoke and fire, 640x640, w8a8 | 5.59 ms | 3.29 ms | 1.70x | [log](https://github.com/SamuelAlexander/dragonwing-smoke-fire/blob/623afdf2a6cb5068922d4e99b27cec9187f0accf/results/bench_log.csv#L5-L6), LiteRT 2.4.1 |
| YOLOX-s shelf, 640x640, w8a8 | 17.42 ms | 11.96 ms | 1.46x | [table](https://github.com/SamuelAlexander/dragonwing-shelf-monitor/blob/9ad57f13bc6bdc181afcb0b452113c3dc30e809b/results/bench/README.md?plain=1#L18-L20), LiteRT not logged |
| The same in mode `"2"`, burst | 17.42 ms | 10.93 ms | 1.59x | [table](https://github.com/SamuelAlexander/dragonwing-shelf-monitor/blob/9ad57f13bc6bdc181afcb0b452113c3dc30e809b/results/bench/README.md?plain=1#L18-L20), LiteRT not logged |

Tiny models can gain more. Qualcomm's 8-bit sample of face_det_lite went [from 1.77 to 0.60 ms](https://github.com/SamuelAlexander/dragonwing-driver-monitoring/blob/bb1f935bf37dec6284f2afe31848d580581a0b63/results/bench/bench_log.csv?plain=1#L3-L4).

The setting changes the NPU's clock and nothing else that I could see. I read the clock while YOLO26n float ran flat out: 921.6 MHz with no mode, 1,324.8 MHz in mode `"1"`, 1,459.2 MHz in mode `"2"`. Across seven other models, burst was another 10 to 14% faster than mode `"1"`, and modes 1, 2, 3 and 8 gave the same outputs as the default, byte for byte (all measured, not published yet).

The modes are numbers, from [Qualcomm's option table](https://docs.qualcomm.com/bundle/publicresource/80-63442-10/topics/options.md) (read, not measured, except 1, 2, 3 and 8):

| Value | Mode | Value | Mode |
|---|---|---|---|
| `"0"` | default | `"5"` | low power saver |
| `"1"` | sustained high performance | `"6"` | high power saver |
| `"2"` | burst | `"7"` | low balance |
| `"3"` | high performance | `"8"` | balance |
| `"4"` | power saver | | |

**Gotcha: burst is 2.** Some of my own logs label mode `"1"` as burst. The V-JEPA log says `npu-burst`, and [the script](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/scripts/bench.py#L59-L60) sets `"1"`. When you read somebody's number, look for the digit. (ONNX Runtime's QNN plug-in is different: there the value is a word, `burst`.)

**Gotcha: a word kills the process.** `"burst"` ends in `terminate called after throwing an instance of 'std::invalid_argument'`, and Python can't catch it ([with this option](https://github.com/SamuelAlexander/dragonwing-shelf-monitor/blob/9ad57f13bc6bdc181afcb0b452113c3dc30e809b/results/bench/README.md?plain=1#L24), [full message, from another option](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/delegate_stoi.log#L1-L4)). More in [Error messages, word for word](08-error-index.md).

**Gotcha: IMSDK complains, and it works anyway.** With the mode set in the element's delegate options, the log says `Failed to set powerConfig with error 0x32ce`. For a while I couldn't say whether the mode had taken effect. Then I timed a whole app both ways, and it ran 1.41 times faster with the error line. The numbers, and how to write the option, are in [IMSDK pipelines that work](05-imsdk-pipelines.md#how-do-i-pass-delegate-options).

The price should be power and heat. I haven't measured either on this board, which has no power sensor.

### Does the CPU governor matter for an NPU model?

A little with the mode unset, hardly at all with it set. Over seven models, going from a pinned governor back to `schedutil` cost 1 to 14% in the default mode, and at most 1.5% in mode `"1"` (measured, not published yet).

It matters more for your own code. In my four-camera warehouse app, NPU in mode `"1"`, tracking took 2.9 ms pinned and 5.0 ms on `schedutil`, and drawing 17.6 against 20.7 ms ([table](https://github.com/SamuelAlexander/dragonwing-near-miss-twin/blob/809bff587f57b06a15ffed724060e18161e3e159/README.md?plain=1#L255-L261), container). Pin it for a measurement. For the product, measure once with the governor you will ship.

## Why does the first inference take seconds?

Because the delegate compiles your graph for the NPU when the model loads. The inference itself is quick. For the shelf model, loading took 1,129 ms and the first invoke after it 18.7 ms, close to the 18.07 ms mean of that round ([log](https://github.com/SamuelAlexander/dragonwing-shelf-monitor/blob/9ad57f13bc6bdc181afcb0b452113c3dc30e809b/results/bench_log.csv#L2), LiteRT not logged). Time the two apart, or a one-second load ends up in your average.

| Model, input, precision | Load plus first inference | Source |
|---|---|---|
| YOLOX sample, 640x640, w8a8 | 1.1 s | [log](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/results/bench/bench_log.csv#L5), LiteRT 2.1.6 |
| YOLO26n, 640x640, float | about 1.4 s | [README](https://github.com/SamuelAlexander/dragonwing-yolo26-cpu-to-npu/blob/5e5e97683da734af726fbf133030788f1d35206f/README.md?plain=1#L319), LiteRT not logged |
| YOLOv11n, 640x640, float | about 7 s | [README](https://github.com/SamuelAlexander/dragonwing-yolov11-cpu-to-npu/blob/e6e76b3656edc9877ce79f1a579d13ab71b3ead1/README.md?plain=1#L340), LiteRT not logged |
| V-JEPA 2.1 ViT-B, 512x384, float | 22.9 s | [run notes](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/board-run-2026-12-10.md?plain=1#L20), LiteRT 2.1.6 |
| V-JEPA 2.1 ViT-B, 384x288, float | 36.5 to 38.6 s | [log](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/bench-384x288.txt#L2-L3), LiteRT 2.1.6 |
| V-JEPA 2 ViT-L target encoder, 8 frames of 256x256 | 59.7 s | [log](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/board-run-2026-12-10.md?plain=1#L30), LiteRT 2.1.6, load only |

The column *First load* in [chapter 2](02-will-my-model-run.md#nodes-loading-time-and-what-the-clock-covered) has the others.

You can't guess it from the outside. YOLOv11n and YOLO26n are both the smallest of their family, and their loads differ five times over. The smaller V-JEPA input took longer than the larger. The performance mode made no difference: V-JEPA took 22.9 s in both.

The wall of `Starting stage:` lines tells you where the time goes. For V-JEPA at 512x384, "Graph Sequencing for Target" took 14.6 s of the 22.9 and "Graph Optimizations" 4.4 s ([log](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/bench-512x384.txt)).

### Keep the prepared graph

Two options together save it to disk:

```python
import os
st = os.stat(model_path)
os.makedirs("cache", exist_ok=True)                 # must exist, or nothing is saved
opts = {"backend_type": "htp", "htp_performance_mode": "1",
        "cache_dir": os.path.abspath("cache"),
        "model_token": f"{name}-{st.st_size}-{int(st.st_mtime)}"}
```

| What starts | Without the cache | With it | Source |
|---|---|---|---|
| An app that chains several face models | 19.1 s | 5.0 s | [log](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/start-npu.jsonl#L1-L2), LiteRT 2.5.0, QAIRT 2.46 |
| The V-JEPA app, all four panels | about two minutes | 3 s | [README](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/README.md?plain=1#L246), LiteRT 2.1.6 |
| Depth Anything V2-S, 518x392, float | 9.29 s | 0.22 s | measured, not published yet, LiteRT 2.1.6, load only |
| YOLO26n, 640x640, float | 1.81 s | 0.18 s | measured, not published yet, LiteRT 2.1.6, load only |

**Gotcha: a missing folder fails silently.** If `cache_dir` doesn't exist, the delegate saves nothing and doesn't tell you. Create it first, as [this loader](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/scripts/chain.py#L36-L38) does.

**Gotcha: the token is the only name the cache knows.** Put the file's size and date in it, so a retrained model doesn't load yesterday's graph.

## Why does a 6 ms model give me 30 FPS?

Start with the camera. A 30 FPS camera gives you 30 frames, and no NPU changes that. The inference in my YOLO26n float demo ran at 68.4 frames a second, and the whole loop with a webcam at 28.9 ([README](https://github.com/SamuelAlexander/dragonwing-yolo26-cpu-to-npu/blob/5e5e97683da734af726fbf133030788f1d35206f/README.md?plain=1#L350-L351), LiteRT not logged). To see what the board can do, feed it a file as fast as it will go.

If a file is slow too, it's the work around the model. Here is a single model, measured in three layers, w8a8 at 768x576, LiteRT 2.1.6:

| YOLO26n-depth | Mode not set | Mode `"1"` |
|---|---|---|
| The invoke alone | 9.32 ms, 107 FPS | 5.84 ms, 171 FPS |
| With tensors copied in and out | 10.89 ms | 7.38 ms |
| With resize, color conversion and the picture for the screen | 22.42 ms, 45 FPS | 18.77 ms, 53 FPS |

Sources: [mode not set](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/bench_log.csv#L12), [mode 1](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/bench_log.csv#L19). The NPU got 1.6 times faster and the loop only 1.2 times, because 11 to 12 ms of it is CPU work that never touches the NPU.

The same thing hides in a speedup. In my gaze app the NPU ran the models 15.6 times faster than a single CPU thread, and the app 11.5 times. The host work was 3% of a frame before and 29% after ([table](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/README.md?plain=1#L302-L312), LiteRT not logged).

### Your drawing code is a suspect

These cost me more frames than any model did. All ran in the IMSDK container on 1080p clips, NPU mode not set.

| App | Slow | Fast | What changed |
|---|---|---|---|
| Smoke and fire, YOLOX-s w8a8 | 99.7 and 99.9 FPS | 158.8 FPS | boxes drawn in Python at 7.2 ms a frame, against IMSDK's own overlay ([table](https://github.com/SamuelAlexander/dragonwing-smoke-fire/blob/623afdf2a6cb5068922d4e99b27cec9187f0accf/results/bench/README.md?plain=1#L60-L64)) |
| Fall detection, RTMDet and HRNet | 29.3 and 28.8 FPS | 52.9 and 52.3 FPS | a shaded bed zone redrawn every frame at 25.81 ms, against drawn once per color, 2.67 ms ([table](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/results/bench/README.md?plain=1#L82-L89)) |
| Crowd density, DM-Count w8a8 | 7.01 FPS | 47.8 FPS | overlay and MP4 in Python, against no picture at all ([README](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/README.md?plain=1#L340)) |

The first two got past my benchmarks. I had timed the smoke app before the model was trained, when it drew almost nothing: 2.7 ms a frame, and [159 to 162 FPS](https://github.com/SamuelAlexander/dragonwing-smoke-fire/blob/623afdf2a6cb5068922d4e99b27cec9187f0accf/results/bench/README.md?plain=1#L31-L35). The trained model draws 7.5 boxes a frame, and the overlay grew with them. The fall app's test video had no bed zone in it, so two rounds of timing [missed the slowdown](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/results/bench/README.md?plain=1#L77-L89).

**So time the app with everything it can draw switched on, on a clip that makes it draw.**

### Let the stages overlap

If your loop reads, infers and draws in turn, the times add up. If each stage has its own thread, the slowest stage sets the pace. IMSDK's pipelines work that way: the shelf app needs 17.42 ms on the NPU and 10 ms in Python for every frame, and still runs at 55.2 FPS, close to what the NPU alone allows ([table](https://github.com/SamuelAlexander/dragonwing-shelf-monitor/blob/9ad57f13bc6bdc181afcb0b452113c3dc30e809b/README.md?plain=1#L365-L373), LiteRT not logged, and container).

![A timeline of one second on the IQ-9075. NPU core 0 encodes a frame in 62 ms while the CPU draws the previous frame in 67 ms and NPU core 1 works on 499 ms windows. A new frame comes out every 82 ms, 12.2 FPS](https://raw.githubusercontent.com/SamuelAlexander/dragonwing-vjepa-world-model/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/images/chart-live.png)

*My V-JEPA app from a webcam, NPU in mode `"1"`, LiteRT 2.1.6. Each frame takes 129 ms to encode and draw, yet a new frame comes out every 82 ms, because the two overlap.*

## One NPU core or two?

The IQ-9075 has two NPU cores, and everything uses core 0 until you say otherwise. Set `"htp_device_id"` to `"0"` or `"1"` for each delegate.

| What ran | Same core | Both cores | Gain | Source |
|---|---|---|---|---|
| Six 1080p detection apps, YOLOX w8a8, slowest stream | 37.8 FPS | 54.0 FPS | 1.43x | [table](https://github.com/SamuelAlexander/dragonwing-people-analytics/blob/cf93055785104d68ccd1fe421b4f47e8d721cdd3/results/bench/README.md?plain=1#L14-L16), container |
| Two copies of Depth Anything V2-S w8a8, invoke only, mode `"1"`, governor not pinned | 36.0 a second | 67.3 a second | 1.87x | measured, not published yet |
| Four cameras with depth, segmentation and pose each, invoke only, mode `"1"`, governor not pinned | 5.0 FPS | 10.0 FPS | 2.0x | measured, not published yet |
| A light app with four small models, 9 ms of NPU time a frame, 1080p, mean of 3 runs | 129.5 FPS | 129.0 FPS | none | [table](https://github.com/SamuelAlexander/dragonwing-driver-monitoring/blob/bb1f935bf37dec6284f2afe31848d580581a0b63/results/bench/README.md?plain=1#L40-L45) |

The last row is the useful warning: moving the largest of the four models to the second core changed nothing, so the NPU wasn't what held that app back.

Two processes on the same core don't help either: a lone copy of the depth model made 32.7 inferences a second, two copies on that core made 36.0 together.

**How to tell which case you have: run it both ways.** I'd like to give you a sum instead, invoke time times frame rate, but it misleads in the default mode. That light app needs 9.15 ms of invokes a frame when each model is timed alone, which would cap a core at 109 FPS, and it ran at 129.5 on a single core. Part of that may be the runtime: I timed the models with the board's QAIRT 2.46, and the app ran in the container. YOLOX took [4.88 ms](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/results/bench/README.md?plain=1#L9) in a lone stream, which would be 205 a second, and six streams got [about 220](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/results/bench/README.md?plain=1#L24-L28) out of the same core. A busy core did better than its own benchmark, and I don't know why.

A quicker test, which I reason out and haven't tried as a rule: switch from the default mode to `"1"`. If the app gets no faster, the NPU isn't the limit, and a second core won't be either.

Two cores are also handy for a slow model beside a fast model. In the picture above, a 499 ms window runs on core 1 without holding up the 62 ms encoder on core 0. More on that in [From boxes to decisions](06-live-cameras-and-robots.md).

You don't need two processes. Two threads in a single process, each with its own delegate and core, ran two body trackers at once: 7.1 ms and 4.8 ms alone, 7.8 ms for both. Those are medians of 200 frames, from picture to body points, not invokes (measured, not published yet, QAIRT 2.46, LiteRT 2.5.0, mode `"1"`).

## Many streams: count only while all of them run

On 15 Dec I counted eleven 1080p streams at 30 FPS or more each. The right answer is ten.

The streams start a second apart and finish apart. I had divided each stream's frames by its own running time, so each average included seconds when some of the others weren't running yet, or had already finished. The fix is to count only between the last stream's first frame and the first stream's last frame. [`all_at_once.py`](https://github.com/SamuelAlexander/dragonwing-people-analytics/blob/cf93055785104d68ccd1fe421b4f47e8d721cdd3/scripts/all_at_once.py#L33-L37) does that from a frame count written every second.

| Streams | NPU cores | Slowest stream over its own run | Slowest while all run |
|---|---|---|---|
| 7 | default core | 36.4 FPS | 32.4 FPS |
| 10 | both | 34.7 FPS | **30.7 FPS** |
| 11 | both | 31.5 FPS | 26.9 FPS (28.6 in a second run) |

IQ-9075, IMSDK 2.1 container, YOLOX 640x640 w8a8, mode not set, governor pinned, 1080p files with tracking, rules, my overlay and H.264 encoding, 25 Dec 2026 ([table](https://github.com/SamuelAlexander/dragonwing-people-analytics/blob/cf93055785104d68ccd1fe421b4f47e8d721cdd3/results/bench/README.md?plain=1#L12-L27)). The old method flattered the result by 4 to 5 FPS, enough to change the answer. An older 32.2 FPS for ten streams, from 9 Dec, came from the same mistake and an older overlay, so don't use that either.

![The slowest stream's FPS against the number of streams. On both NPU cores it falls from 54.0 at 6 streams to 30.7 at 10 and 26.9 at 11, crossing the 30 FPS line between 10 and 11](https://raw.githubusercontent.com/SamuelAlexander/dragonwing-people-analytics/cf93055785104d68ccd1fe421b4f47e8d721cdd3/images/streams.png)

*Counted only while all streams run. These are files, not live cameras.* The full capacity table, and what stops the 8th stream on a core, are in [IMSDK in depth](05b-imsdk-in-depth.md#how-many-streams-fit).

## How far apart are two runs of the same thing?

In the default mode, further than I liked. The same files, five sweeps within half an hour, 24 Dec 2026, LiteRT 2.1.6:

| Model, w8a8 | Mode | Fastest and slowest mean of five | Spread |
|---|---|---|---|
| YOLO26n-depth, 768x576 | not set | 8.56 and 9.49 ms | 10.9% |
| YOLO26m-depth, 768x576 | not set | 14.49 and 15.20 ms | 4.9% |
| Depth Anything V2-S, 518x392 | not set | 41.15 and 41.99 ms | 2.0% |
| YOLO26n-depth, 768x576 | `"1"` | 5.84 and 5.85 ms | 0.2% |
| YOLO26m-depth, 768x576 | `"1"` | 9.82 and 9.85 ms | 0.3% |
| Depth Anything V2-S, 518x392 | `"1"` | 29.00 and 29.69 ms | 2.4% |

Every sweep is in [`bench_sweeps.csv`](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/bench_sweeps.csv). With the mode set, small models settle down. So a 5% gain measured in the default mode may be no gain at all.

Two more from my logs. A quick 10-run check of YOLOv11n w8a8 read 6.92 ms, the day after 50 runs gave 6.00 ([log](https://github.com/SamuelAlexander/dragonwing-yolov11-cpu-to-npu/blob/e6e76b3656edc9877ce79f1a579d13ab71b3ead1/results/bench_log.csv#L6-L7), LiteRT not logged). And the fall app, unchanged, ran 0.4 to 0.6 FPS faster from one day to the next at about 50 FPS ([table](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/results/bench/README.md?plain=1#L55-L63), container), as large as the effect I was trying to measure.

## Is your CPU baseline fair?

"25 times faster on the NPU" is true for YOLOv11n, and so is "4 times". It depends on how many CPU threads you gave it. LiteRT uses a single thread unless you ask for more.

| Model, input, precision | CPU, 1 thread | CPU, 8 threads | Threads give | NPU, mode not set | Source |
|---|---|---|---|---|---|
| YOLOv11n, 640x640, float | 235.98 ms | 39.71 ms | 5.9x | 9.27 ms | [log](https://github.com/SamuelAlexander/dragonwing-yolov11-cpu-to-npu/blob/e6e76b3656edc9877ce79f1a579d13ab71b3ead1/results/bench_log.csv#L2-L4), LiteRT not logged |
| YOLO26n, 640x640, float | 205.55 ms | 35.45 ms | 5.8x | 12.43 ms | [log](https://github.com/SamuelAlexander/dragonwing-yolo26-cpu-to-npu/blob/5e5e97683da734af726fbf133030788f1d35206f/results/bench_log.csv#L2-L4), LiteRT not logged |
| EyeGaze, 160x96, float, medians | 93.09 ms | 15.83 ms | 5.9x | 4.78 ms | [log](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/results/bench_log.csv#L8-L10), LiteRT not logged |
| YOLO26n-depth, 768x576, w8a8 | 276.08 ms | 41.86 ms | 6.6x | 9.32 ms | [log](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/bench_log.csv#L12-L14), LiteRT 2.1.6 |
| Depth Anything V2-S, 518x392, w8a8 | 925.39 ms | 333.17 ms | 2.8x | 41.85 ms | [log](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/bench_log.csv#L3), [log](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/bench_log.csv#L6-L7), LiteRT 2.1.6 |

I use 8 threads as the baseline, with the same precision on both sides. Two traps:

- IMSDK's `"runtime": "cpu"` ran on a single thread, at [0.2 FPS](https://github.com/SamuelAlexander/dragonwing-driver-monitoring/blob/bb1f935bf37dec6284f2afe31848d580581a0b63/results/bench/diff.txt#L3) for a four-model app. That's a check of the answers, not a baseline.
- Eight threads leave nothing for your app. YOLO26n made 28.2 FPS alone on 8 threads and 22.7 FPS inside a video script ([README](https://github.com/SamuelAlexander/dragonwing-yolo26-cpu-to-npu/blob/5e5e97683da734af726fbf133030788f1d35206f/README.md?plain=1#L444-L446), LiteRT not logged). An NPU model leaves the cores free.

The reverse can bite as well. The same mask drawing took 4 ms a frame after an NPU invoke and 89 ms after an 8-thread CPU invoke (measured, not published yet). I suspect LiteRT's threads were still spinning, but I haven't proved it.

## Bigger models, memory, and models that surprise you

**A bigger model costs less on the NPU than on the CPU.** YOLO26m-depth has 4.3 times the [parameters](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/param_counts.log#L4-L5) of YOLO26n-depth. In w8a8 at 768x576 it took 2.7 times as long on 8 CPU threads (112.84 against 41.86 ms) and 1.6 times on the NPU (14.51 against 9.32 ms) ([log](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/bench_log.csv#L12-L17), LiteRT 2.1.6). So if you picked the smallest model because of the CPU, try the next size up.

**Parameters don't predict NPU time.** In the gaze app, a model with 5.42 million parameters took 1.01 ms and a model with 2.58 million took 4.78 ms. The difference shows in the log the delegate prints while it prepares the graph:

```text
====== DDR bandwidth summary ======
spill_bytes=17006592
fill_bytes=17006592
write_total_bytes=19365888
read_total_bytes=221284352
```

That is [V-JEPA at 512x384](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/bench-512x384.txt). The NPU works from a small on-chip memory called VTCM. What doesn't fit is spilled to the board's main memory and filled back, on every inference.

| Model, input, precision | Spill | Fill | NPU, mode not set | Source |
|---|---|---|---|---|
| facemap_3dmm, 128x128, float | 0 | 0 | 1.01 ms | [table](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/README.md?plain=1#L314-L324), LiteRT not logged |
| EyeGaze, 160x96, float | 5.91 MB | 5.91 MB | 4.78 ms | [table](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/README.md?plain=1#L314-L324), LiteRT not logged |
| YOLO26m-depth, 768x576, float | 81.4 MB | 101.0 MB | 50.11 ms | [log](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/ddr_spill.log#L12), LiteRT 2.1.6 |
| YOLO26m-depth, 768x576, w8a8 | 22.7 MB | 22.7 MB | 14.51 ms | [log](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/ddr_spill.log#L13), LiteRT 2.1.6 |
| Depth Anything V3-S, 518x518, float | 50.7 MB | 66.9 MB | 133.36 ms | [log](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/ddr_spill.log#L8), LiteRT 2.1.6 |
| Depth Anything V3-S, 518x518, w8a8 | 250.1 MB | 253.5 MB | 120.66 ms | [log](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/ddr_spill.log#L9), LiteRT 2.1.6 |

The NPU times of the four depth rows are in [this log](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/bench_log.csv#L8-L16).

Look at the last two rows. Quantizing V3 raised its spill five times, and bought only 10% in speed.

Spill is a hint about which graph is awkward. It doesn't tell you what a fix will gain. I cut EyeGaze's spill by a third, from 5.91 to 3.95 MB, by removing an output nobody reads, and won [1.2%](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/README.md?plain=1#L326-L335). Depth Anything V2-S at 518x518 went from 92.0 MB to nothing when quantized and gained only 1.2 times ([README](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/README.md?plain=1#L426)).

**The CPU's ranking isn't the NPU's.** I expected the newer YOLO26n to beat YOLOv11n everywhere:

| 640x640 | YOLOv11n | YOLO26n | Faster |
|---|---|---|---|
| CPU, 1 thread, float | 235.98 ms | 205.55 ms | YOLO26n |
| CPU, 8 threads, float | 39.71 ms | 35.45 ms | YOLO26n |
| CPU, 8 threads, w8a8 | 16.29 ms | 15.12 ms | YOLO26n |
| NPU, float | 9.27 ms | 12.43 ms | YOLOv11n |
| NPU, w8a8 | 6.00 ms | 6.51 ms | YOLOv11n |

Sources: [YOLOv11n](https://github.com/SamuelAlexander/dragonwing-yolov11-cpu-to-npu/blob/e6e76b3656edc9877ce79f1a579d13ab71b3ead1/results/bench_log.csv#L2-L6), 13 Jul 2026, and [YOLO26n](https://github.com/SamuelAlexander/dragonwing-yolo26-cpu-to-npu/blob/5e5e97683da734af726fbf133030788f1d35206f/results/bench_log.csv#L2-L6), 31 Jul 2026, LiteRT not logged, mode not set. On the CPU, YOLO26n wins every row. On the NPU it loses both, by 34% in float. I haven't found the cause. Pick your model on the chip that will run it.

## What must I write beside a number?

Enough for a stranger to get the same number, or to see why theirs differs:

- board, and the runtime: QAIRT version, LiteRT version or container image tag (`latest` moves, so write the digest)
- model, input size, precision
- where it ran: CPU and thread count, or NPU, core and `htp_performance_mode`
- CPU governor
- warm-up runs, timed runs, and mean, p50 and p90
- **what was inside the timer:** the invoke, the invoke with copies, the whole pipeline, or a live camera
- the input: a file at full speed, a file at camera speed, or a camera and its frame rate
- idle temperature before, temperature after
- load time, on its own
- date, and the command

As a sentence, from [my shelf log](https://github.com/SamuelAlexander/dragonwing-shelf-monitor/blob/9ad57f13bc6bdc181afcb0b452113c3dc30e809b/results/bench/README.md?plain=1#L1-L20):

> YOLOX-s, 640x640, w8a8, IQ-9075, NPU, `htp_performance_mode` 1, governor `performance`: 11.96 ms mean, p50 11.96, p90 12.13, input copy and invoke, 50 runs after 5, middle of three rounds (11.95 to 11.97), 48.7 °C idle, 24 Dec 2026.

That sentence still lacks the LiteRT version. That's how easily a line goes missing.

**Watch what "invoke" includes.** My depth and V-JEPA benchmarks time the invoke alone. The YOLO, shelf, smoke, fall and DM-Count benchmarks also time the copy of the input into the model, and the gaze benchmark copies the outputs back as well. So the two YOLO rows in the farm table carry an input copy on the board's side, except the 7.75 ms, which is the invoke alone. For YOLO26n-depth, copying in and out added about 1.5 ms, which is a lot beside 5.84.

## What I don't know yet

- Why YOLO26n is slower than YOLOv11n on the NPU.
- What the faster modes cost in power and heat, and whether hours in burst slow the board down. The IQ-9075 has no power sensor, and I haven't tested long runs in burst.
- How much of the gap to AI Hub remains in burst for the models in the table. Five of its eight rows I ran only unset or in mode `"1"`. A farm job in mode `"1"` is untested too.
- Why the default mode wanders by up to 11% for some models and stays within 1% for others.
- Why V-JEPA takes longer to prepare at 384x288 than at 512x384.
- Why a busy NPU core in the default mode gets through more inferences than the time of a single invoke allows.
- What clock the NPU really runs at inside IMSDK when it logs `0x32ce`. The app got 1.41 times faster, but I didn't read the clock.
- Whether a newer runtime fixes the slow default. A short check with QAIRT 2.49 still showed it (measured, not published yet).
- Whether ten live cameras behave like ten files. I only have files.

---

[Contents](../README.md) | Back: [Will my model run on the NPU](02-will-my-model-run.md) | Next: [It runs, but the answers are wrong](04-right-answers.md)
