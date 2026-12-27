# Will my model run on the NPU? Every model I ran, and how to get yours there

**Board:** Qualcomm Dragonwing IQ-9075 EVK, Ubuntu 24.04  
**Runtime:** LiteRT (`ai-edge-litert`) with the QNN TFLite delegate from QAIRT 2.46, unless a row says otherwise  
**Checked:** 26 and 27 Dec 2026

Probably yes. Every `.tflite` file in the tables that I sent to my board's NPU loaded, from a 27-node crowd counter to a 1.5 GB video transformer. Only one of the graphs with a placement log left a node behind on the CPU: [RTMDet-m, 458 of 459](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/results/bench/pipeline_1080p.log#L13).

Loading isn't the hard part. These three things decide whether you can use it:

1. **Is the answer still right?** Six rows in the tables say no: a float YOLOX, a float head detector, a float face-attribute model, MediaPipe's person detector, a U-Net and an 8-bit depth model. None of them gave an error. Two of them, the YOLOX and the head detector, are [right on a newer QAIRT](04-right-answers.md#why-does-the-float-model-give-garbage-on-the-npu). Compare with the CPU before you look at the speed. The depth model is the odd case: there the NPU is [closer to the float original than the CPU is](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/README.md?plain=1#L387). [It runs, but the answers are wrong](04-right-answers.md) goes through them.
2. **Is the graph too big to prepare?** Two models timed out on AI Hub's farm and needed [another route](#what-if-the-graph-is-too-big).
3. **Is the input layout what your code sends?** The same network can come back channels-first or channels-last, [depending on the route](#input-layout-read-it-dont-assume-it).

## Which route do I take?

```mermaid
flowchart TD
    A{"Is it in AI Hub's model zoo?"} -->|"yes, at my size and precision"| B[Download the ready-made file]
    A -->|"yes, but I need my own checkpoint"| C[Zoo export]
    A -->|no| D{"Is it already a .tflite?"}
    D -->|yes| E[Load it as it is]
    D -->|"no, it's PyTorch or ONNX"| F[Raw AI Hub compile]
    C -->|"8-bit not offered"| F
    B --> G[Load it with the QNN delegate]
    C --> G
    E --> G
    F --> G
    F -->|"farm test times out, or loading takes minutes"| H["precompiled_qnn_onnx and onnxruntime-qnn"]
    G --> I[Compare the output with the CPU]
    H --> I
```

The commands are under [Get your model there](#get-your-model-there).

## Is my model on the list?

How to read the tables:

- **Every linked number opens the log line it comes from.** † means measured, not published yet. ‡ is unpublished too, from a separate run on 3 Nov 2026.
- **Precision:** `w8a8` is 8-bit weights and 8-bit values between the layers, often just called int8. `float` is a 32-bit file, which the NPU [computes in 16 bits](04-right-answers.md#why-does-the-float-model-give-garbage-on-the-npu).
- **Default and mode 1** are times on the NPU, with the delegate's `htp_performance_mode` left out, or set to `"1"`. [How fast is it](03-how-fast.md#which-performance-mode) explains the gap. **CPU** is the same file on 8 threads.
- **Same as the CPU?** compares with the CPU, or with the original model on a computer. The checks differ in size, from five boxes on a picture to 1,000 pictures, so open the link before you rely on a *yes*. *Partly* means most of the output matches and some of it doesn't. For 8-bit models it says nothing about accuracy against float, unless the link does.
- **Run** is the letter in [the list of runs](#the-runs-behind-the-table), with date, versions and conditions.
- A dash means not measured.

How many nodes ran on the NPU, how long the first load took and what the clock covered are in [a table of their own](#nodes-loading-time-and-what-the-clock-covered).

### Object detectors

| Model | Input, W x H | Precision | Default, ms | Mode 1, ms | CPU, ms | Same as the CPU? | Run |
|---|---|---|---|---|---|---|---|
| YOLOv11n detect | 640x640 | float | [9.27](https://github.com/SamuelAlexander/dragonwing-yolov11-cpu-to-npu/blob/e6e76b3656edc9877ce79f1a579d13ab71b3ead1/results/bench_log.csv?plain=1#L4) | 6.05‡ | [39.7](https://github.com/SamuelAlexander/dragonwing-yolov11-cpu-to-npu/blob/e6e76b3656edc9877ce79f1a579d13ab71b3ead1/results/bench_log.csv?plain=1#L2) | [yes](https://github.com/SamuelAlexander/dragonwing-yolov11-cpu-to-npu/blob/e6e76b3656edc9877ce79f1a579d13ab71b3ead1/results/bench_log.csv?plain=1#L4) | A |
| YOLOv11n detect | 640x640 | w8a8 | [6.00](https://github.com/SamuelAlexander/dragonwing-yolov11-cpu-to-npu/blob/e6e76b3656edc9877ce79f1a579d13ab71b3ead1/results/bench_log.csv?plain=1#L6) | 3.83‡ | [16.3](https://github.com/SamuelAlexander/dragonwing-yolov11-cpu-to-npu/blob/e6e76b3656edc9877ce79f1a579d13ab71b3ead1/results/bench_log.csv?plain=1#L5) | [yes](https://github.com/SamuelAlexander/dragonwing-yolov11-cpu-to-npu/blob/e6e76b3656edc9877ce79f1a579d13ab71b3ead1/results/bench_log.csv?plain=1#L6) | A |
| YOLO26n detect | 640x640 | float | [12.4](https://github.com/SamuelAlexander/dragonwing-yolo26-cpu-to-npu/blob/5e5e97683da734af726fbf133030788f1d35206f/results/bench_log.csv?plain=1#L4) | 8.10‡ | [35.5](https://github.com/SamuelAlexander/dragonwing-yolo26-cpu-to-npu/blob/5e5e97683da734af726fbf133030788f1d35206f/results/bench_log.csv?plain=1#L3) | [yes](https://github.com/SamuelAlexander/dragonwing-yolo26-cpu-to-npu/blob/5e5e97683da734af726fbf133030788f1d35206f/results/bench_log.csv?plain=1#L4) | B |
| YOLO26n detect | 640x640 | w8a8 | [6.51](https://github.com/SamuelAlexander/dragonwing-yolo26-cpu-to-npu/blob/5e5e97683da734af726fbf133030788f1d35206f/results/bench_log.csv?plain=1#L5) | 4.50‡ | [15.1](https://github.com/SamuelAlexander/dragonwing-yolo26-cpu-to-npu/blob/5e5e97683da734af726fbf133030788f1d35206f/results/bench_log.csv?plain=1#L6) | [yes](https://github.com/SamuelAlexander/dragonwing-yolo26-cpu-to-npu/blob/5e5e97683da734af726fbf133030788f1d35206f/results/bench_log.csv?plain=1#L5) | B |
| YOLO26n detect | 640x640 | float | [11.4](../results/2026-12-27-board/time_model.raw.log#L137) | [7.75](../results/2026-12-27-board/time_model.raw.log#L169) | [35.0](../results/2026-12-27-board/time_model.raw.log#L610) | [yes](../results/2026-12-27-board/compare.raw.log#L93-L95) | T |
| YOLO26n detect, sigmoid before the join | 640x640 | w8a8 | [6.03](../results/2026-12-27-board/time_model.raw.log#L943) | [3.70](../results/2026-12-27-board/time_model.raw.log#L974) | [13.9](../results/2026-12-27-board/time_model.raw.log#L913) | [partly](../results/2026-12-27-coco/scores.log#L43) | T |
| YOLO26s detect | 640x640 | float | 17.6† | - | 104† | yes† | L |
| YOLO26m detect | 640x640 | float | 35.4† | - | 320† | yes† | L |
| YOLOX, Qualcomm's IMSDK sample | 640x640 | w8a8 | [5.15](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/results/bench/bench_log.csv?plain=1#L5) | [3.23](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/results/bench/bench_log.csv?plain=1#L6) | [34.9](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/results/bench/bench_log.csv?plain=1#L7) | not checked | C |
| RTMDet-m person | 640x640 | w8a8 | [12.2](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/results/bench/bench_log.csv?plain=1#L2) | [7.93](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/results/bench/bench_log.csv?plain=1#L3) | [87.7](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/results/bench/bench_log.csv?plain=1#L4) | not checked | C |
| YOLOX-s smoke and fire | 640x640 | w8a8 | [5.59](https://github.com/SamuelAlexander/dragonwing-smoke-fire/blob/623afdf2a6cb5068922d4e99b27cec9187f0accf/results/bench_log.csv?plain=1#L5) | [3.29](https://github.com/SamuelAlexander/dragonwing-smoke-fire/blob/623afdf2a6cb5068922d4e99b27cec9187f0accf/results/bench_log.csv?plain=1#L6) | [35.3](https://github.com/SamuelAlexander/dragonwing-smoke-fire/blob/623afdf2a6cb5068922d4e99b27cec9187f0accf/results/bench_log.csv?plain=1#L7) | [yes](https://github.com/SamuelAlexander/dragonwing-smoke-fire/blob/623afdf2a6cb5068922d4e99b27cec9187f0accf/results/npu_vs_cpu/summary.json#L8) | D |
| YOLOX-s shelf products | 640x640 | w8a8 | [17.4](https://github.com/SamuelAlexander/dragonwing-shelf-monitor/blob/9ad57f13bc6bdc181afcb0b452113c3dc30e809b/results/bench_log.csv?plain=1#L7) | [12.0](https://github.com/SamuelAlexander/dragonwing-shelf-monitor/blob/9ad57f13bc6bdc181afcb0b452113c3dc30e809b/results/bench_log.csv?plain=1#L3) | [35.5](https://github.com/SamuelAlexander/dragonwing-shelf-monitor/blob/9ad57f13bc6bdc181afcb0b452113c3dc30e809b/results/bench_log.csv?plain=1#L16) | [yes](https://github.com/SamuelAlexander/dragonwing-shelf-monitor/blob/9ad57f13bc6bdc181afcb0b452113c3dc30e809b/results/npu/cloud_diff.json#L9) | E |
| YOLOX-s shelf products | 640x640 | float | - | - | [122](https://github.com/SamuelAlexander/dragonwing-shelf-monitor/blob/9ad57f13bc6bdc181afcb0b452113c3dc30e809b/results/bench_log.csv?plain=1#L5) | - | E |
| YOLOX, AI Hub zoo v0.70.0 (trains) | 640x640 | w8a8 | [5.56](../results/2026-12-27-board/time_model.raw.log#L540) | [3.36](../results/2026-12-27-board/time_model.raw.log#L571) | [34.7](../results/2026-12-27-board/time_model.raw.log#L510) | [yes](../results/2026-12-27-coco/scores.log#L59-L66) | T |
| YOLOX, AI Hub zoo (trains) | 640x640 | float | - | - | - | [no](../results/2026-12-27-board/compare.raw.log#L60-L63) | T |
| YOLOX, AI Hub zoo (trains), QAIRT 2.50 | 640x640 | float | [16.3](../results/2026-12-27-board/container_time.raw.log#L119) | [12.1](../results/2026-12-27-board/container_time.raw.log#L43) | - | [yes](../results/2026-12-27-board/container_compare.raw.log#L5-L7) | U |
| YOLOX-s forklifts and people | 960x544 | w8a8 | - | - | - | [yes](https://github.com/SamuelAlexander/dragonwing-near-miss-twin/blob/809bff587f57b06a15ffed724060e18161e3e159/results/dev/ap_second_board.json#L7) | F |
| YOLOX-s cards and chips | 1920x1088 | w8a8 | [24.4](https://github.com/SamuelAlexander/dragonwing-table-twin/blob/658a21bfd8f3ad4ba95903da27c8ab8736d4bf2b/results/board/npu_modes.log#L4) | [17.0](https://github.com/SamuelAlexander/dragonwing-table-twin/blob/658a21bfd8f3ad4ba95903da27c8ab8736d4bf2b/results/board/npu_modes.log#L5) | - | [yes](https://github.com/SamuelAlexander/dragonwing-table-twin/blob/658a21bfd8f3ad4ba95903da27c8ab8736d4bf2b/results/gates2/gate2_second_detector.json#L8) | G |
| YOLOX-s heads | 640x640 | w8a8 | - | - | - | not checked | F |
| YOLOX-s heads | 640x640 | float | - | - | - | [no](https://github.com/SamuelAlexander/dragonwing-fare-gate/blob/a1779566c87ea5404fbcdf227331df6bd8995dc4/README.md?plain=1#L133) | F |
| YOLOX-s heads, QAIRT 2.50 | 640x640 | float | - | - | - | [yes](../results/2026-12-27-board/container_compare.raw.log#L31) | U |

**Gotcha:** the *yes* for YOLO26n in w8a8 means that the NPU agrees with the CPU. Both are flat: [no score goes over 0.50](04-right-answers.md#why-do-my-scores-stop-at-050). If you need the scores, start with the float file, or [move the sigmoid](04-right-answers.md#why-do-my-scores-stop-at-050). That file is the *partly* row: its scores reach 0.91 again, but on [1,000 varied pictures](#the-detectors-on-1000-varied-pictures) the NPU finds only [83% of the CPU's boxes](../results/2026-12-27-coco/scores.log#L43), and as many of the float file's.

Two rows look as if they can't both be right. The shelf YOLOX-s takes about three times as long on the NPU as the smoke YOLOX-s, at the same size and precision, and the same time on the CPU. They are different exports: the shelf file [takes floats, channels first, and the smoke file takes bytes, channels last](#input-layout-read-it-dont-assume-it). I have no log that shows whether that's the reason.

The float YOLOX is in the table twice, because the runtime decides. It's [the same file](../results/2026-12-27-board/versions.log), wrong on the board's QAIRT 2.46 and right on the container's 2.50. The 8-bit YOLOX is a *yes* by [marks for an 8-bit file](../results/2026-12-27-coco/MARKS.md): on [1,000 varied pictures](#the-detectors-on-1000-varied-pictures) the NPU finds [96% of the CPU's boxes](../results/2026-12-27-coco/scores.log#L36), and COCO's score is the same on both. Its raw scores [fail my mark for float files](../results/2026-12-27-board/compare.raw.log#L27-L30), as you'd expect in 8 bits. The other 8-bit rows had easier checks.

For the forklift model the *yes* is about accuracy: AP50 for people is 0.803 on the board and [0.8007 with the float weights on a computer](https://github.com/SamuelAlexander/dragonwing-near-miss-twin/blob/809bff587f57b06a15ffed724060e18161e3e159/results/dev/ap_second_detector.json#L7).

The cards and chips time is from an untrained build of the same network and size. The trained build has [322 of 322 nodes on the NPU](https://github.com/SamuelAlexander/dragonwing-table-twin/blob/658a21bfd8f3ad4ba95903da27c8ab8736d4bf2b/results/gates2/gate2_second_detector.json#L17), and the match is the trained build's.

### The detectors on 1,000 varied pictures

My first check of the YOLOX was 20 pictures, 19 of them from the same highway clip. That's thin for the file I tell you to start with. So on 27 Dec 2026 I ran it on 1,000 pictures of [COCO val2017](https://cocodataset.org/#download), drawn by a fixed seed from the 5,000 there. People have marked the objects in them, 7,108 in all.

I wrote [the marks](../results/2026-12-27-coco/MARKS.md) down before the run, and the pick [passes them all](../results/2026-12-27-coco/scores.log#L59-L66):

- **It finds what the float file finds.** The NPU has [95% of the boxes](../results/2026-12-27-coco/scores.log#L35) of the float file on the CPU, with the same class. Of the boxes where the float file is surer, from a score of 0.5, it has 99%.
- **It costs 3.3 points of mAP**, [34.3 instead of 37.6](../results/2026-12-27-coco/scores.log#L46). My mark was 3.5, so it's a narrow pass: the 95% interval goes from 2.8 to 3.7. Qualcomm [publishes 38.3 and 35.9](https://github.com/quic/ai-hub-models/blob/v0.70.0/src/qai_hub_models/models/yolox/numerics.yaml), measured on a phone with 300 samples.
- **The NPU itself costs nothing.** The same 8-bit file gets [34.4](../results/2026-12-27-coco/scores.log#L5) on the CPU. QAIRT 2.50 gives [the same boxes](../results/2026-12-27-coco/scores.log#L39) as 2.46.

![Bars of COCO's score on 1,000 pictures: YOLOX in float 37.6 on the CPU, in 8 bits 34.3 on the NPU, the same file fed BGR 38.3, and YOLO26n in float 42.4 on the NPU](../images/detectors.png)

*Watch the two orange bars. It's the same file at the same speed, and only the order of the colors is different. The CPU's 122 ms come from [this test](../results/2026-12-27-coco/runs.log#L20), with the clock not pinned.*

mAP is COCO's score from 0 to 100. It asks whether an object was found, whether the label is right and how exactly the box fits. The two columns "of 100" count boxes from a score of 0.4, as an app does. COCO has many tiny objects, so even the float file finds only 47 of 100.

| File | Ran on | mAP | mAP with a loose fit, IoU 0.5 | mAP, small objects | Of 100 objects, found | Of 100 boxes, right | Mode 1, ms |
|---|---|---|---|---|---|---|---|
| YOLOX, float | CPU | [37.6](../results/2026-12-27-coco/scores.log#L4) | 53.5 | 20.4 | [47.1](../results/2026-12-27-coco/scores.log#L19) | 82.2 | - |
| **YOLOX, w8a8, the pick** | NPU | [34.3](../results/2026-12-27-coco/scores.log#L6) | 52.7 | 15.9 | [46.2](../results/2026-12-27-coco/scores.log#L21) | 81.7 | 3.36 |
| the same file, fed BGR | NPU | [38.3](../results/2026-12-27-coco/scores.log#L12) | 58.4 | 17.1 | [52.6](../results/2026-12-27-coco/scores.log#L27) | 80.3 | 3.36 |
| YOLOX, float | NPU, QAIRT 2.50 | [37.6](../results/2026-12-27-coco/scores.log#L8) | 53.5 | 20.0 | [47.0](../results/2026-12-27-coco/scores.log#L23) | 82.5 | 12.1 |
| YOLO26n, float | NPU | [42.4](../results/2026-12-27-coco/scores.log#L14) | 58.0 | 20.9 | [42.2](../results/2026-12-27-coco/scores.log#L29) | 88.4 | 7.75 |
| YOLO26n, w8a8, sigmoid before the join | NPU | [30.7](../results/2026-12-27-coco/scores.log#L16) | 47.9 | 9.4 | [36.8](../results/2026-12-27-coco/scores.log#L31) | 82.5 | 3.70 |

*The times are from runs T and U. Input: the shape kept, the picture top left, the rest gray, RGB unless the row says BGR.*

What 8 bits take away is the exact edge. A box edge of this file [moves in steps of 4.4 px](04-right-answers.md#boxes-that-move-in-steps), and small objects feel that most: 20.4 mAP in float, 15.9 in 8 bits. With a loose fit the two files are less than a point apart.

**Gotcha: this file does better with BGR, and its label says RGB.** The `metadata.json` in the zip asks for RGB. But YOLOX [reads its pictures with OpenCV](https://github.com/Megvii-BaseDetection/YOLOX/blob/6ddff4824372906469a7fae2dc3206c7aa4bbaee/yolox/data/datasets/coco.py#L148), which means BGR, and Qualcomm's build [passes the colors on as they come](https://github.com/quic/ai-hub-models/blob/v0.70.0/src/qai_hub_models/models/yolox/model.py#L202). Feeding it BGR gave [4.0 points more](../results/2026-12-27-coco/scores.log#L49) (3.2 to 5.1), for free. That's more than the 8 bits take away. I tested this in Python only, not in an IMSDK pipeline, and my train project feeds RGB.

```python
h, w = frame.shape[:2]                              # from cv2, so BGR
r = min(640 / w, 640 / h)
small = cv2.resize(frame, (round(w * r), round(h * r)), interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR)
x = np.full((1, 640, 640, 3), 114, np.uint8)
x[0, :small.shape[0], :small.shape[1]] = small      # top left. Divide the boxes by r afterwards
```

Keep the shape. Squashing the picture to a square cost [2.9 points](../results/2026-12-27-coco/scores.log#L52). Black padding instead of gray made [no difference](../results/2026-12-27-coco/scores.log#L9).

**The YOLO26n files.** In float it's the better detector, and the NPU gives [99% of the CPU's boxes](../results/2026-12-27-coco/scores.log#L40). It takes more than twice as long, and its license is AGPL-3.0. Its scores run lower, so at 0.4 it shows fewer objects than YOLOX and is right more often. Try a lower limit with it. My 8-bit version loses [11.6 points](../results/2026-12-27-coco/scores.log#L54) here. I calibrated it with 26 pictures of a highway, a desk and some faces, so don't take that file for anything else.

These networks learned from COCO, from its training pictures and not from these. So the test says that the file and the NPU keep what the network can do. It doesn't say how good the network is at your scene. The scripts are in [`sources/checks/coco`](../sources/checks/coco), and the pictures are [listed by number](../results/2026-12-27-coco/images.txt). COCO's annotations are CC BY 4.0. The pictures belong to their Flickr authors, each with [their own terms](https://cocodataset.org/#termsofuse), so they aren't in this repo.

### Pose, segmentation and hands

| Model | Input, W x H | Precision | Default, ms | Mode 1, ms | CPU, ms | Same as the CPU? | Run |
|---|---|---|---|---|---|---|---|
| HRNet pose, 17 points, Qualcomm's IMSDK sample | 192x256 | w8a8 | [2.08](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/results/bench/bench_log.csv?plain=1#L8) | [1.34](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/results/bench/bench_log.csv?plain=1#L9) | [21.5](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/results/bench/bench_log.csv?plain=1#L10) | not checked | C |
| YOLO26n pose | 640x640 | float | 16.1† | - | - | not checked | L |
| YOLO26s pose | 640x640 | float | 20.4† | 15.0† | 116† | yes† | M |
| YOLO26n segment | 640x640 | float | 14.2† | - | - | not checked | L |
| YOLO26s segment | 640x640 | float | 22.7† | - | 160† | yes† | L |
| RTMPose-m, 26 points | 192x256 | float | 3.40† | 2.25† | 20.8† | not checked | M |
| RTMW-m, 133 points | 192x256 | float | 7.02† | 4.61† | 46.8† | partly† | M |
| MediaPipe pose landmarks, lite | 256x256 | float | 3.43† | 2.04† | 4.09† | yes† | M |
| MediaPipe pose landmarks, full | 256x256 | float | 4.31† | 2.39† | 5.68† | not checked | M |
| MediaPipe pose, its person detector | 224x224 | float | 11.0† | 7.52† | 7.78† | no† | M |
| MediaPipe hand detector | 256x256 | float | - | 1.26† | 13.8† | yes† | N |
| MediaPipe hand landmarks | 256x256 | float | - | 1.94† | 10.3† | yes† | N |
| Hand-touch U-Net, as first exported | 448x448 | float | - | 23.9† | 231† | no† | N |
| Hand-touch U-Net, group norm rewritten | 448x448 | float | - | 34.2† | 231† | yes† | N |
| Hand-touch classifier, a hand at a time | 448x448 | float | - | 16.9† | 169† | yes† | N |

MediaPipe's person detector stands out. In the default mode it was slower on the NPU than on the CPU, it needed 6 seconds to load, and it was wrong: it found nobody in 300 frames†. The lite landmark model that follows it is fine. So I run the detector on the CPU and the landmarks on the NPU.

### Faces

| Model | Input, W x H | Precision | Default, ms | Mode 1, ms | CPU, ms | Same as the CPU? | Run |
|---|---|---|---|---|---|---|---|
| face_det_lite | 640x480 | float | [7.31](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/results/bench_log.csv?plain=1#L4) | - | [11.7](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/results/bench_log.csv?plain=1#L3) | [yes](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/README.md?plain=1#L446) | I |
| face_det_lite | 640x480 | float | - | [4.24](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/npu-models.json#L113) | - | [yes](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/npu-models.json#L112) | H |
| face_det_lite, IMSDK sample | 640x480 | w8a8 | [1.77](https://github.com/SamuelAlexander/dragonwing-driver-monitoring/blob/bb1f935bf37dec6284f2afe31848d580581a0b63/results/bench/bench_log.csv?plain=1#L3) | [0.60](https://github.com/SamuelAlexander/dragonwing-driver-monitoring/blob/bb1f935bf37dec6284f2afe31848d580581a0b63/results/bench/bench_log.csv?plain=1#L4) | [6.13](https://github.com/SamuelAlexander/dragonwing-driver-monitoring/blob/bb1f935bf37dec6284f2afe31848d580581a0b63/results/bench/bench_log.csv?plain=1#L2) | not checked | O |
| facemap_3dmm | 128x128 | float | [1.01](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/results/bench_log.csv?plain=1#L7) | - | [2.37](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/results/bench_log.csv?plain=1#L6) | [yes](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/README.md?plain=1#L445) | I |
| facemap_3dmm | 128x128 | float | - | [0.50](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/npu-models.json#L71) | - | [yes](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/npu-models.json#L70) | H |
| facemap_3dmm, IMSDK sample | 128x128 | w8a8 | [0.60](https://github.com/SamuelAlexander/dragonwing-driver-monitoring/blob/bb1f935bf37dec6284f2afe31848d580581a0b63/results/bench/bench_log.csv?plain=1#L6) | [0.26](https://github.com/SamuelAlexander/dragonwing-driver-monitoring/blob/bb1f935bf37dec6284f2afe31848d580581a0b63/results/bench/bench_log.csv?plain=1#L7) | [1.06](https://github.com/SamuelAlexander/dragonwing-driver-monitoring/blob/bb1f935bf37dec6284f2afe31848d580581a0b63/results/bench/bench_log.csv?plain=1#L5) | not checked | O |
| EyeGaze | 160x96 | float | [4.78](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/results/bench_log.csv?plain=1#L10) | 2.65‡ | [15.8](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/results/bench_log.csv?plain=1#L9) | [yes](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/README.md?plain=1#L444) | I |
| EyeGaze | 160x96 | float | - | [2.42](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/npu-models.json#L86) | - | [yes](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/npu-models.json#L85) | H |
| 6DRepNet head pose | 224x224 | float | - | [5.28](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/npu-models.json#L26) | - | [yes](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/npu-models.json#L25) | H |
| HRNetFace, 29 points | 256x256 | float | - | [5.80](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/npu-models.json#L41) | - | [yes](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/npu-models.json#L40) | H |
| MediaPipe face landmarks, AI Hub, 468 points | 192x192 | float | - | [0.40](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/npu-models.json#L182) | - | [yes](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/npu-models.json#L181) | H |
| Google face landmarks, 478 points | 256x256 | float | - | [0.75](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/npu-models.json#L155) | - | [yes](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/npu-models.json#L154) | H |
| Google blendshapes, 52 values | 146 points | float | - | [0.67](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/npu-models.json#L203) | - | [yes](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/npu-models.json#L202) | H |
| MediaPipe selfie mask | 256x256 | float | - | [1.06](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/npu-models.json#L218) | - | [yes](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/npu-models.json#L217) | H |
| MobileFaceNet, two faces a run | 112x112 | float | - | [1.60](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/npu-models.json#L140) | - | [yes](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/npu-models.json#L139) | H |
| MobileFaceNet, one face a run | 112x112 | float | 4.72† | 3.25† | - | yes† | P |
| CavaFace | 112x112 | float | 14.7† | 10.5† | - | yes† | P |
| AdaFace IR-101 | 112x112 | float | - | - | - | not checked | P |
| SCRFD faces | 960x544 | float | - | - | - | not checked | P |
| Face Attributes | 128x128 | float | - | [1.39](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/npu-models.json#L56) | - | [no](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/npu-models.json#L55) | H |
| Face Attributes, IMSDK sample | 128x128 | w8a8 | [1.65](https://github.com/SamuelAlexander/dragonwing-driver-monitoring/blob/bb1f935bf37dec6284f2afe31848d580581a0b63/results/bench/bench_log.csv?plain=1#L9) | [0.57](https://github.com/SamuelAlexander/dragonwing-driver-monitoring/blob/bb1f935bf37dec6284f2afe31848d580581a0b63/results/bench/bench_log.csv?plain=1#L10) | [39.4](https://github.com/SamuelAlexander/dragonwing-driver-monitoring/blob/bb1f935bf37dec6284f2afe31848d580581a0b63/results/bench/bench_log.csv?plain=1#L8) | not checked | O |

Models appear more than once because the file changed (float or 8-bit) or the clock covered something else. The 8-bit Face Attributes file of the same release [answers correctly on the NPU](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/models/SOURCES.md?plain=1#L17). I didn't time it alone.

### Depth, crowds and features

| Model | Input, W x H | Precision | Default, ms | Mode 1, ms | CPU, ms | Same as the CPU? | Run |
|---|---|---|---|---|---|---|---|
| Depth Anything V2-S | 518x392 | float | [61.8](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/bench_log.csv?plain=1#L2) | 44.7‡ | - | [yes](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/verify_npu.log#L34) | J |
| Depth Anything V2-S | 518x392 | w8a8 | [41.9](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/bench_log.csv?plain=1#L3) | [29.1](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/bench_log.csv?plain=1#L18) | [333](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/bench_log.csv?plain=1#L6) | [partly](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/quant_fidelity.log#L37) | J |
| Depth Anything V2-S | 518x518 | float | [86.0](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/bench_log.csv?plain=1#L4) | - | - | not checked | J |
| Depth Anything V2-S | 518x518 | w8a8 | [73.7](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/bench_log.csv?plain=1#L5) | - | - | not checked | J |
| Depth Anything V2-S, AI Hub zoo v0.70.0 | 518x518 | float | - | [66.0](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/npu-models.json#L11) | - | [yes](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/npu-models.json#L10) | H |
| Depth Anything V3-S | 518x518 | float | [133](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/bench_log.csv?plain=1#L8) | - | - | not checked | J |
| Depth Anything V3-S | 518x518 | w8a8 | [121](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/bench_log.csv?plain=1#L9) | - | [559](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/bench_log.csv?plain=1#L10) | not checked | J |
| YOLO26n-depth | 768x576 | float | [25.8](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/bench_log.csv?plain=1#L11) | - | - | [yes](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/verify_npu.log#L52) | J |
| YOLO26n-depth | 768x576 | w8a8 | [9.32](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/bench_log.csv?plain=1#L12) | [5.84](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/bench_log.csv?plain=1#L19) | [41.9](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/bench_log.csv?plain=1#L13) | [no](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/verify_npu.log#L16) | J |
| YOLO26m-depth | 768x576 | float | [50.1](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/bench_log.csv?plain=1#L15) | - | - | [yes](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/verify_npu.log#L70) | J |
| YOLO26m-depth | 768x576 | w8a8 | [14.5](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/bench_log.csv?plain=1#L16) | [9.83](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/bench_log.csv?plain=1#L20) | [113](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/bench_log.csv?plain=1#L17) | not checked | J |
| DM-Count crowd density | 960x544 | float | [144](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/results/bench_log.csv?plain=1#L2) | [102](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/results/bench_log.csv?plain=1#L3) | [2,264](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/results/bench_log.csv?plain=1#L8) | [yes](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/results/npu_vs_ref/float_htp.json#L8) | K |
| DM-Count crowd density | 960x544 | w8a8 | [21.3](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/results/bench_log.csv?plain=1#L4) | [15.5](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/results/bench_log.csv?plain=1#L5) | [482](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/results/bench_log.csv?plain=1#L9) | [yes](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/results/npu_vs_ref/w8a8_htp.json#L8) | K |
| DM-Count crowd density | 960x544 | w8a8, 8-bit in and out | [20.0](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/results/bench_log.csv?plain=1#L6) | [14.6](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/results/bench_log.csv?plain=1#L7) | - | [yes](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/results/npu_vs_ref/w8a8_qio_htp.json#L8) | K |
| V-JEPA 2.1 ViT-B, image encoder | 512x384 | float | [87.8](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/bench_log.csv?plain=1#L3) | [62.9](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/bench_log.csv?plain=1#L4) | [765](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/bench_log.csv?plain=1#L2) | [yes](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/bench_log.csv?plain=1#L3) | Q |
| V-JEPA 2.1 ViT-B, image encoder | 384x288 | float | [39.0](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/bench_log.csv?plain=1#L5) | [28.5](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/bench_log.csv?plain=1#L6) | - | [yes](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/bench_log.csv?plain=1#L5) | Q |
| V-JEPA 2 ViT-L, target encoder | 8 x 256x256 | float | - | [271](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/bench-surprise-nf8c3s2.log#L77) | - | [partly](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/board-run-2026-12-10.md?plain=1#L70) | Q |
| V-JEPA 2 ViT-L, context encoder and predictor | 6 x 256x256 | float | - | [238](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/bench-surprise-nf8c3s2.log#L154) | - | [yes](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/board-run-2026-12-10.md?plain=1#L71) | Q |
| DINOv2-S, patch features | 448x448 | float | - | [42.8](https://github.com/SamuelAlexander/dragonwing-tap-the-gap/blob/5c697c85dd7369b7cb84247667535043acffaed4/results/gate1/dinov2_vits14_448x448_float.json#L13) | [313](https://github.com/SamuelAlexander/dragonwing-tap-the-gap/blob/5c697c85dd7369b7cb84247667535043acffaed4/results/gate1/dinov2_vits14_448x448_float.json#L26) | [yes](https://github.com/SamuelAlexander/dragonwing-tap-the-gap/blob/5c697c85dd7369b7cb84247667535043acffaed4/results/gate1/dinov2_vits14_448x448_float.json#L6) | R |
| DINOv2-S, patch features | 672x672 | float | - | [148](https://github.com/SamuelAlexander/dragonwing-tap-the-gap/blob/5c697c85dd7369b7cb84247667535043acffaed4/results/gate1/dinov2_vits14_672x672_float.json#L31) | [1,057](https://github.com/SamuelAlexander/dragonwing-tap-the-gap/blob/5c697c85dd7369b7cb84247667535043acffaed4/results/gate1/dinov2_vits14_672x672_float.json#L44) | [yes](https://github.com/SamuelAlexander/dragonwing-tap-the-gap/blob/5c697c85dd7369b7cb84247667535043acffaed4/results/gate1/dinov2_vits14_672x672_float.json#L6) | R |

The DINOv2 rows are smoke grade: the CPU governor was on `schedutil`.

### Not through the TFLite delegate

| Model | Input, W x H | Precision | Default, ms | Mode 1, ms | CPU, ms | Same as the CPU? | Run |
|---|---|---|---|---|---|---|---|
| Mask2Former | 512x512 | float, QNN context binary | 430† | 275† (`burst`) | - | yes† | S |
| SEA-RAFT (M), lookups as `grid_sample` | 2 x 480x384 | float, QNN context binary | 722† | 450† (`burst`) | - | yes† | S |
| SEA-RAFT (M), lookups as `matmul` | 2 x 480x384 | float, QNN context binary | 220† | 139† (`burst`) | - | yes† | S |
| Muse Glimmer 30B | text and pictures | GGUF, Meta's build | - | - | it ran here, [see chapter 7](07-language-and-vision-models.md) | - | - |

My board ran all three with the CPU fallback switched off, so nothing was left on the CPU†. `onnxruntime-qnn` takes words for the mode, and `burst` is not mode 1. Don't compare that column with the tables above.

### Only on AI Hub's farm

These never ran on my board. Farm times are for comparing builds, not for planning.

| Model | Route | Layers on the NPU | Farm time, ms | Farm load, s | Same as a computer? |
|---|---|---|---|---|---|
| A point-tracker step, 256 points, float | TFLite | 1,119 of 1,119† | 96.5† | 362† | no† |
| The same | QNN DLC | 515 of 515† | 88.2† | 273† | yes† |
| A segmentation U-Net, 512x512, float | TFLite | 97 of 97† | 43.0† | 6.3† | not checked |
| The same | precompiled QNN ONNX | 152 of 152† | 43.4† | 0.3† | not checked |

The tracker is a reminder to compare every build: the TFLite was about 5 pixels off where the DLC of the same network was right†.

### The runs behind the table

"Host" is the board's own Python with the board's delegate. "Container" is Qualcomm's `qimsdk-python` image, which brings its own QAIRT.

| Run | Date | Software | CPU governor | Timed runs |
|---|---|---|---|---|
| A | 2026-07-13 | Host, QAIRT 2.46, LiteRT version not logged | not logged | mean of 50 after 5 |
| B | 2026-07-31 | as A | not logged | mean of 50 after 5 |
| ‡ | 2026-11-03 | Host, QAIRT 2.46, LiteRT 2.1.6 | `performance` | mean of 50 after 10, in + invoke |
| C | 2026-12-09 | Host, QAIRT 2.46, LiteRT 2.1.6 | `performance` | mean of 50 after 5 |
| D | 2026-12-10 | Host, QAIRT 2.46, [LiteRT 2.4.1](https://github.com/SamuelAlexander/dragonwing-smoke-fire/blob/623afdf2a6cb5068922d4e99b27cec9187f0accf/results/board_env.log#L8) | `performance` | mean of 50 after 5 |
| E | 2026-12-24 | Host, QAIRT 2.46, LiteRT version not logged, [kernel 6.8.0-1093-qcom](https://github.com/SamuelAlexander/dragonwing-shelf-monitor/blob/9ad57f13bc6bdc181afcb0b452113c3dc30e809b/results/bench/board_env.log#L2) | `performance` | the middle of three rounds, each the mean of 50 after 5 |
| F | 2026-12-24 to 26 | Container | - | placement only |
| G | 2026-12-24 | Container 2.1.0 (QAIRT 2.50) | `schedutil`, smoke grade | median of 512 frames |
| H | 2026-12-26 | Host, [QAIRT 2.46, LiteRT 2.5.0](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/npu-models.json#L5) | `performance` | mean of 50 after 5 |
| I | August 2026, no date in the log | Host, QAIRT 2.46, LiteRT version not logged | `performance` | median of 50 after 5 |
| J | 2026-12-24 | Host, [QAIRT 2.46, LiteRT 2.1.6](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/board_env.log#L4-L7), as noted on 10 Dec | `performance` | mean of 50 after 5; NPU rows are the middle of five sweeps |
| K | 2026-12-10 | Host, QAIRT 2.46, LiteRT version not logged | `performance` | mean of 50 after 5 |
| L† | 2026-07-22 to 23 | Host, QAIRT 2.46, LiteRT version not logged | `performance` | mean of 30 or 50 |
| M† | 2026-12-25 | Host, QAIRT 2.46, LiteRT version not logged | `performance` | mean of 50 after 5 |
| N† | 2026-12-24 to 25 | Host, QAIRT 2.46, LiteRT version not logged | `performance` for the classifier, not pinned or not logged for the rest | median; the classifier is a mean |
| O | 2026-12-09 | Host, [QAIRT 2.46, LiteRT 2.1.6](https://github.com/SamuelAlexander/dragonwing-driver-monitoring/blob/bb1f935bf37dec6284f2afe31848d580581a0b63/results/bench/README.md?plain=1#L10-L14) | `performance` | mean of 50 after 5 |
| P† | 2026-12-25 to 26 | Container 2.1.0 | `schedutil`, smoke grade | mean of 330 faces, while another model shared the core |
| Q | 2026-12-10 | Host, [QAIRT 2.46, LiteRT 2.1.6](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/board-run-2026-12-10.md?plain=1#L1) | `performance` | mean of 50 after 5; the two ViT-L graphs 20 after 3, on core 1 |
| R | 2026-12-24 | Host, [LiteRT 2.5.0](https://github.com/SamuelAlexander/dragonwing-tap-the-gap/blob/5c697c85dd7369b7cb84247667535043acffaed4/README.md?plain=1#L62), [QAIRT 2.46](https://github.com/SamuelAlexander/dragonwing-tap-the-gap/blob/5c697c85dd7369b7cb84247667535043acffaed4/README.md?plain=1#L100) by its README | `schedutil`, smoke grade | mean of 50 after 5; CPU 10 after 2 |
| T | 2026-12-27 | Host, [QAIRT 2.46, LiteRT 2.1.6](../results/2026-12-27-board/versions.log) | `performance` | the middle of three rounds, each the mean of 50 after 5, with [the script of chapter 3](03-how-fast.md#the-recipe) |
| U | 2026-12-27 | Container 2.1.0, [QAIRT 2.50, LiteRT 2.1.6](../results/2026-12-27-board/container_look.raw.log#L1-L2) from plain Python | `performance` | as T |
| V | 2026-12-27 | As T ([versions](../results/2026-12-27-coco/versions.log)), and as U for the 2.50 rows ([log](../results/2026-12-27-coco/container.log#L1)) | `schedutil` | answers only, in mode 1, on [1,000 pictures](#the-detectors-on-1000-varied-pictures) |
| S† | 2026-12-24 to 25 | Host, `onnxruntime` 1.32.0, `onnxruntime-qnn` 2.9.0 with its own QNN libraries | `performance` for Mask2Former, not logged for SEA-RAFT | mean of 50 after 5; median of 30 after 5 |

The logs of runs A, B and L don't name QAIRT. 2.46 is what the board had, not what the log says.

### Nodes, loading time and what the clock covered

The same builds again, with the details that matter when you compare two numbers.

- **Nodes on the NPU:** `329 of 329` comes from the delegate's own log on the board. `(farm)` comes from a profile on AI Hub's IQ-9075. *All, in a block* is [the check below](#in-plain-python-the-line-may-not-show-up). `? of 361` means I counted the nodes in the file but kept no log of where they ran. The count can come from another run than the time, often in the container, and for YOLO26s segment from another build of the same model. The hand-touch classifier's count comes from [the interpreter check](#in-plain-python-the-line-may-not-show-up).
- **First load** is loading the file and preparing the graph in a new process, without a cache. In runs C, D, K, M, N, Q (ViT-B only), R, T and U it includes the first run of the model. Run H used graphs that were already cached, so it says nothing about the first load.
- **Timed** says what the clock covered: `in` is copying the input, `out` is copying the results back. These rows can't be compared to the last tenth of a millisecond with `invoke` rows.

| Model | Input, W x H | Precision | Nodes on the NPU | First load, s | Timed | Run |
|---|---|---|---|---|---|---|
| YOLOv11n detect | 640x640 | float | ? of 361 | 7.7‡ | in + invoke | A |
| YOLOv11n detect | 640x640 | w8a8 | ? of 384 | 1.2‡ | in + invoke | A |
| YOLO26n detect | 640x640 | float | ? of 398 | 1.8‡ | in + invoke | B |
| YOLO26n detect | 640x640 | w8a8 | ? of 427 | 1.2‡ | in + invoke | B |
| YOLO26n detect | 640x640 | float | [all, in a block](../results/2026-12-27-board/look.raw.log#L424) | [1.8](../results/2026-12-27-board/time_model.raw.log#L136) | invoke | T |
| YOLO26n detect, sigmoid before the join | 640x640 | w8a8 | [all, in a block](../results/2026-12-27-board/look.raw.log#L427) | [1.2](../results/2026-12-27-board/time_model.raw.log#L942) | invoke | T |
| YOLO26s detect | 640x640 | float | ? of 398 | not logged | in + invoke | L |
| YOLO26m detect | 640x640 | float | ? of 432 | not logged | in + invoke | L |
| YOLOX, Qualcomm's IMSDK sample | 640x640 | w8a8 | [329 of 329](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/results/bench/sample_app/run_1.log#L49) | [1.1](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/results/bench/bench_log.csv?plain=1#L5) | in + invoke | C |
| RTMDet-m person | 640x640 | w8a8 | [458 of 459](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/results/bench/pipeline_1080p.log#L13) | [4.1](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/results/bench/bench_log.csv?plain=1#L2) | in + invoke | C |
| YOLOX-s smoke and fire | 640x640 | w8a8 | ? of 317 | [1.2](https://github.com/SamuelAlexander/dragonwing-smoke-fire/blob/623afdf2a6cb5068922d4e99b27cec9187f0accf/results/bench_log.csv?plain=1#L5) | in + invoke | D |
| YOLOX-s shelf products | 640x640 | w8a8 | ? of 328 | [1.1](https://github.com/SamuelAlexander/dragonwing-shelf-monitor/blob/9ad57f13bc6bdc181afcb0b452113c3dc30e809b/results/bench_log.csv?plain=1#L7) | in + invoke | E |
| YOLOX-s shelf products | 640x640 | float | - | - | in + invoke | E |
| YOLOX, AI Hub zoo v0.70.0 (trains) | 640x640 | w8a8 | [317 of 317](https://github.com/SamuelAlexander/dragonwing-train-countdown/blob/3e951bc31cd67b64c705534c741d69ff08fabfa1/results/app/delegate.txt#L2) | [1.1](../results/2026-12-27-board/time_model.raw.log#L539) | invoke | T |
| YOLOX, AI Hub zoo (trains) | 640x640 | float | [all, in a block](../results/2026-12-27-board/look.raw.log#L423) | - | not timed | T |
| YOLOX, AI Hub zoo (trains), QAIRT 2.50 | 640x640 | float | [all, in a block](../results/2026-12-27-board/container_look.raw.log#L81) | [2.3](../results/2026-12-27-board/container_time.raw.log#L42) | invoke | U |
| YOLOX-s forklifts and people | 960x544 | w8a8 | [311 of 311](https://github.com/SamuelAlexander/dragonwing-near-miss-twin/blob/809bff587f57b06a15ffed724060e18161e3e159/results/gate3_final/performance_1/core0.txt#L4) | - | not timed alone | F |
| YOLOX-s cards and chips | 1920x1088 | w8a8 | [312 of 312](https://github.com/SamuelAlexander/dragonwing-table-twin/blob/658a21bfd8f3ad4ba95903da27c8ab8736d4bf2b/results/board/speed.log#L5) | - | IMSDK element, median | G |
| YOLOX-s heads | 640x640 | w8a8 | [293 of 293](https://github.com/SamuelAlexander/dragonwing-fare-gate/blob/a1779566c87ea5404fbcdf227331df6bd8995dc4/results/paint/take1/live/errors.log#L4) | - | not timed alone | F |
| YOLOX-s heads | 640x640 | float | ? of 280 | - | not timed | F |
| YOLOX-s heads, QAIRT 2.50 | 640x640 | float | ? of 280 | - | not timed | U |
| HRNet pose, 17 points, Qualcomm's IMSDK sample | 192x256 | w8a8 | [518 of 518](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/results/bench/pipeline_1080p.log#L12) | [2.1](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/results/bench/bench_log.csv?plain=1#L8) | in + invoke | C |
| YOLO26n pose | 640x640 | float | ? of 431 | not logged | in + invoke | L |
| YOLO26s pose | 640x640 | float | ? of 431 | 3.8† | invoke | M |
| YOLO26n segment | 640x640 | float | ? of 446 | not logged | in + invoke | L |
| YOLO26s segment | 640x640 | float | 446 of 446† | not logged | in + invoke | L |
| RTMPose-m, 26 points | 192x256 | float | ? of 250 | 0.7† | invoke | M |
| RTMW-m, 133 points | 192x256 | float | ? of 400 | 1.5† | invoke | M |
| MediaPipe pose landmarks, lite | 256x256 | float | ? of 305 | 0.6† | invoke | M |
| MediaPipe pose landmarks, full | 256x256 | float | ? of 332 | 0.9† | invoke | M |
| MediaPipe pose, its person detector | 224x224 | float | ? of 291 | 6.3† | invoke | M |
| MediaPipe hand detector | 256x256 | float | 149 of 149 (farm)† | not logged | invoke, median | N |
| MediaPipe hand landmarks | 256x256 | float | 158 of 158 (farm)† | not logged | invoke, median | N |
| Hand-touch U-Net, as first exported | 448x448 | float | 278 of 278 (farm)† | not logged | invoke, median | N |
| Hand-touch U-Net, group norm rewritten | 448x448 | float | ? of 317 | not logged | invoke, median | N |
| Hand-touch classifier, a hand at a time | 448x448 | float | 160 of 160† | 31.2† | invoke | N |
| face_det_lite | 640x480 | float | ? of 86 | not logged | in + invoke + out, median | I |
| face_det_lite | 640x480 | float | ? of 86 | not logged | in + invoke + out | H |
| face_det_lite, IMSDK sample | 640x480 | w8a8 | [90 of 90](https://github.com/SamuelAlexander/dragonwing-driver-monitoring/blob/bb1f935bf37dec6284f2afe31848d580581a0b63/results/setup/readme-walk.log#L21) | not logged | invoke | O |
| facemap_3dmm | 128x128 | float | ? of 38 | not logged | in + invoke + out, median | I |
| facemap_3dmm | 128x128 | float | ? of 38 | not logged | in + invoke + out | H |
| facemap_3dmm, IMSDK sample | 128x128 | w8a8 | [41 of 41](https://github.com/SamuelAlexander/dragonwing-driver-monitoring/blob/bb1f935bf37dec6284f2afe31848d580581a0b63/results/setup/readme-walk.log#L15) | not logged | invoke | O |
| EyeGaze | 160x96 | float | ? of 373 | 1.2‡ | in + invoke + out, median | I |
| EyeGaze | 160x96 | float | ? of 370 | not logged | in + invoke + out | H |
| 6DRepNet head pose | 224x224 | float | ? of 85 | not logged | in + invoke + out | H |
| HRNetFace, 29 points | 256x256 | float | ? of 554 | not logged | in + invoke + out | H |
| MediaPipe face landmarks, AI Hub, 468 points | 192x192 | float | ? of 99 | not logged | in + invoke + out | H |
| Google face landmarks, 478 points | 256x256 | float | ? of 471 | not logged | in + invoke + out | H |
| Google blendshapes, 52 values | 146 points | float | ? of 182 | not logged | in + invoke + out | H |
| MediaPipe selfie mask | 256x256 | float | ? of 114 | not logged | in + invoke + out | H |
| MobileFaceNet, two faces a run | 112x112 | float | ? of 84 | not logged | in + invoke + out | H |
| MobileFaceNet, one face a run | 112x112 | float | 76 of 76† | not logged | IMSDK element, shared core | P |
| CavaFace | 112x112 | float | 605 of 605† | not logged | IMSDK element, shared core | P |
| AdaFace IR-101 | 112x112 | float | 361 of 361† | - | not timed alone | P |
| SCRFD faces | 960x544 | float | 105 of 105† | - | not timed alone | P |
| Face Attributes | 128x128 | float | ? of 160 | not logged | in + invoke + out | H |
| Face Attributes, IMSDK sample | 128x128 | w8a8 | [171 of 171](https://github.com/SamuelAlexander/dragonwing-driver-monitoring/blob/bb1f935bf37dec6284f2afe31848d580581a0b63/results/setup/readme-walk.log#L14) | not logged | invoke | O |
| Depth Anything V2-S | 518x392 | float | ? of 599 | 9.4‡ | invoke | J |
| Depth Anything V2-S | 518x392 | w8a8 | [656 of 656 (farm)](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/aihub_compare.log#L6) | 6.8‡ | invoke | J |
| Depth Anything V2-S | 518x518 | float | [600 of 600 (farm)](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/aihub_compare.log#L7) | not logged | invoke | J |
| Depth Anything V2-S | 518x518 | w8a8 | [655 of 655 (farm)](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/aihub_compare.log#L8) | not logged | invoke | J |
| Depth Anything V2-S, AI Hub zoo v0.70.0 | 518x518 | float | ? of 598 | not logged | in + invoke + out | H |
| Depth Anything V3-S | 518x518 | float | [1,053 of 1,053 (farm)](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/aihub_compare.log#L9) | not logged | invoke | J |
| Depth Anything V3-S | 518x518 | w8a8 | [1,258 of 1,258 (farm)](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/aihub_compare.log#L10) | not logged | invoke | J |
| YOLO26n-depth | 768x576 | float | ? of 351 | not logged | invoke | J |
| YOLO26n-depth | 768x576 | w8a8 | [380 of 380 (farm)](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/aihub_compare.log#L11) | not logged | invoke | J |
| YOLO26m-depth | 768x576 | float | [385 of 385 (farm)](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/aihub_compare.log#L12) | not logged | invoke | J |
| YOLO26m-depth | 768x576 | w8a8 | [415 of 415 (farm)](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/aihub_compare.log#L13) | not logged | invoke | J |
| DM-Count crowd density | 960x544 | float | [28 of 28 (farm)](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/README.md?plain=1#L158) | [1.5](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/results/bench_log.csv?plain=1#L2) | in + invoke | K |
| DM-Count crowd density | 960x544 | w8a8 | [30 of 30 (farm)](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/README.md?plain=1#L158) | [1.6](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/results/bench_log.csv?plain=1#L4) | in + invoke | K |
| DM-Count crowd density | 960x544 | w8a8, 8-bit in and out | [27 of 27](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/results/board-app/stdout.log#L5) | [1.6](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/results/bench_log.csv?plain=1#L6) | in + invoke | K |
| V-JEPA 2.1 ViT-B, image encoder | 512x384 | float | [600 of 600 (farm)](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/export/summary-512x384.json#L9) | [22.9](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/bench_log.csv?plain=1#L3) | invoke | Q |
| V-JEPA 2.1 ViT-B, image encoder | 384x288 | float | [600 of 600 (farm)](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/export/summary-384x288.json#L9) | [36.5](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/bench_log.csv?plain=1#L5) | invoke | Q |
| V-JEPA 2 ViT-L, target encoder | 8 x 256x256 | float | [1,205 of 1,205 (farm)](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/export/surprise-nf8c3s2-target-summary.json#L13) | [59.7](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/bench-surprise-nf8c3s2.log#L77) | invoke | Q |
| V-JEPA 2 ViT-L, context encoder and predictor | 6 x 256x256 | float | [1,798 of 1,798 (farm)](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/export/surprise-nf8c3s2-ctxpred-summary.json#L13) | [71.3](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/bench-surprise-nf8c3s2.log#L154) | invoke | Q |
| DINOv2-S, patch features | 448x448 | float | [534 of 534 (farm)](https://github.com/SamuelAlexander/dragonwing-tap-the-gap/blob/5c697c85dd7369b7cb84247667535043acffaed4/results/export/dinov2_vits14_448x448_float.json#L8) | [28.1](https://github.com/SamuelAlexander/dragonwing-tap-the-gap/blob/5c697c85dd7369b7cb84247667535043acffaed4/results/gate1/dinov2_vits14_448x448_float.json#L10) | invoke | R |
| DINOv2-S, patch features | 672x672 | float | [534 of 534 (farm)](https://github.com/SamuelAlexander/dragonwing-tap-the-gap/blob/5c697c85dd7369b7cb84247667535043acffaed4/results/export/dinov2_vits14_672x672_float.json#L8) | [13.6](https://github.com/SamuelAlexander/dragonwing-tap-the-gap/blob/5c697c85dd7369b7cb84247667535043acffaed4/results/gate1/dinov2_vits14_672x672_float.json#L28) | invoke | R |
| Mask2Former | 512x512 | float, QNN context binary | 1,534 of 1,534 (farm)† | 0.5† | in + run + out | S |
| SEA-RAFT (M), lookups as `grid_sample` | 2 x 480x384 | float, QNN context binary | not logged | 1.7† | in + run + out, median | S |
| SEA-RAFT (M), lookups as `matmul` | 2 x 480x384 | float, QNN context binary | 715 of 715 (farm)† | 0.7† | in + run + out, median | S |

A float face_det_lite with the same 86 nodes also ran in an IMSDK pipeline, 86 of 86 on the NPU†. I can't prove it was the same file, so the table keeps its question mark.

The DINOv2 first loads ran with a cache folder set, so I can't promise they were cold. The farm counts for the first two DM-Count rows come from an earlier, channels-first build.

## My model isn't on the list

Look for its relatives. Plain convolution networks, detectors with their box math included, HRNets, vision transformers and their depth heads all went over whole. As an example, these are [all the operations in the DINOv2 graph](https://github.com/SamuelAlexander/dragonwing-tap-the-gap/blob/5c697c85dd7369b7cb84247667535043acffaed4/results/gate1/dinov2_vits14_672x672_float.json#L10). On AI Hub's farm [every node ran on the NPU](https://github.com/SamuelAlexander/dragonwing-tap-the-gap/blob/5c697c85dd7369b7cb84247667535043acffaed4/results/export/dinov2_vits14_672x672_float.json#L8):

`ADD`, `BATCH_MATMUL`, `CONCATENATION`, `CONV_2D`, `FULLY_CONNECTED`, `GELU`, `MEAN`, `MUL`, `RESHAPE`, `RSQRT`, `SOFTMAX`, `SQUARED_DIFFERENCE`, `STRIDED_SLICE`, `SUB`, `TRANSPOSE`

And these are the shapes that needed work:

| What the model does | What happened | What I did |
|---|---|---|
| `GatherNd` on 8-bit data (RTMDet-m) | the NPU refuses the data types, so the node stays on the CPU | nothing, it's a single node |
| 3D patch embedding and rotary position encoding (V-JEPA) | I [rewrote both](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/README.md?plain=1#L160) before compiling and never tried the original | plain 2D operations for a fixed input size |
| `grid_sample` on a small map per pixel (SEA-RAFT) | the graph gets too big to prepare on the normal route† | the same sums as batched `matmul` |
| Group norm over large values (a U-Net) | 16-bit floats overflow, no error, wrong answer† | [rescale inside the norm](04-right-answers.md#when-it-really-is-overflow) |

## Get your model there

### Download the ready-made file

The shortest route, and it needs no account. AI Hub publishes compiled files for each release. This is the YOLOX I use for the train project, from [its guide](https://github.com/SamuelAlexander/dragonwing-train-countdown/blob/3e951bc31cd67b64c705534c741d69ff08fabfa1/README.md?plain=1#L143):

```bash
mkdir -p models/yolox_w8a8
curl -fLO https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/yolox/releases/v0.70.0/yolox-tflite-w8a8.zip
unzip -j yolox-tflite-w8a8.zip -d models/yolox_w8a8
```

It takes a 640x640 picture as bytes. How to prepare it, and why BGR beats the RGB on its label, is [with the test on 1,000 pictures](#the-detectors-on-1000-varied-pictures).

The float files follow the same pattern, `<model>-tflite-float.zip`. The [exploded-face project](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/models/SOURCES.md?plain=1#L3) takes twelve model files this way.

### Load a .tflite you already have

A `.tflite` made for the CPU doesn't need AI Hub at all. Google's face landmark and blendshape models come straight out of [`face_landmarker.task`](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/models/SOURCES.md?plain=1#L22) and run on the NPU unchanged. Compare the answers first: MediaPipe's person detector loaded the same way and was wrong.

### Sign in to AI Hub first

The next two routes run in Qualcomm's cloud, so they need a free account and its API token. Do this once, on your computer and not on the board. The [YOLO26 guide](https://github.com/SamuelAlexander/dragonwing-yolo26-cpu-to-npu/blob/5e5e97683da734af726fbf133030788f1d35206f/README.md?plain=1#L102-L121) has the whole set-up, with the Python environment and where to find the token:

```bash
qai-hub configure --api_token YOUR_TOKEN
qai-hub list-devices | grep -i 9075      # should list the Dragonwing IQ-9075 EVK
```

Which Python and which versions: [Set up Python without losing a day](#set-up-python-without-losing-a-day).

### Zoo export

For a zoo model with your own checkpoint or size. This is the command from the [YOLO26 guide](https://github.com/SamuelAlexander/dragonwing-yolo26-cpu-to-npu/blob/5e5e97683da734af726fbf133030788f1d35206f/README.md?plain=1#L129), run on `qai-hub-models` 0.59.0:

```bash
qai-hub-models export yolo26_det --device "Dragonwing IQ-9075 EVK" \
    --runtime tflite --precision float --ckpt-name yolo26n.pt \
    --skip-profiling --skip-inferencing --output-dir models/
```

The file lands in `models/yolo26_det-tflite-float/yolo26_det.tflite`, not directly in `models/`.

The zoo only offers some precisions per model. `--precision w8a8` for YOLO26 detection [fails](https://github.com/SamuelAlexander/dragonwing-yolo26-cpu-to-npu/blob/5e5e97683da734af726fbf133030788f1d35206f/README.md?plain=1#L407): the zoo makes it in w8a16 only, without a `.tflite`. That's a limit of the export, not of the NPU. The raw route below gives you a w8a8 file.

### Raw AI Hub compile

For your own network, or a precision the zoo doesn't offer. Three jobs in the cloud: PyTorch to ONNX, quantize, ONNX to TFLite. This is the core of [`aihub_compile.py`](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/scripts/aihub_compile.py) from the crowd project, shortened. I also ran the version printed here: [this script](../sources/checks/04/export_yolo26n.py) reads it out of this page, changes the size and the output names, and [exported YOLO26n](04-right-answers.md#why-do-my-scores-stop-at-050) with it on 27 Dec 2026 (`qai-hub` 0.53.0).

```python
import qai_hub as hub
import torch

device = hub.Device("Dragonwing IQ-9075 EVK")
spec = {"image": ((1, 3, 544, 960), "float32")}
traced = torch.jit.trace(model, torch.rand(1, 3, 544, 960), check_trace=False)

onnx = hub.submit_compile_job(traced, device=device, input_specs=spec,
                              options="--target_runtime onnx --output_names density")
quantized = hub.submit_quantize_job(onnx.get_target_model(),
                                    calibration_data={"image": frames},   # a list of 1x3xHxW arrays
                                    weights_dtype=hub.QuantizeDtype.INT8,
                                    activations_dtype=hub.QuantizeDtype.INT8)
tflite = hub.submit_compile_job(quantized.get_target_model(), device=device,
                                options="--target_runtime tflite --force_channel_last_input image")
tflite.get_target_model().download("model_w8a8.tflite")
```

For float, skip the middle job. For calibration I used [33 frames](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/results/aihub/README.md?plain=1#L16) here, [24](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/scripts/aihub_quantize.py#L72) for the depth models and [26](https://github.com/SamuelAlexander/dragonwing-yolo26-cpu-to-npu/blob/5e5e97683da734af726fbf133030788f1d35206f/README.md?plain=1#L366) for YOLO26n. Take them from your own scenes, never from your test set.

Two traps. `weights_dtype` wants `hub.QuantizeDtype`, [not the string `"int8"`](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/README.md?plain=1#L408). And w8a16 [doesn't compile to TFLite](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/yolo26_w8a16.log#L5) for YOLO26-depth: the target can't take 16-bit activations.

A TFLite is compiled per model, not per board. The same network compiled for the IQ-9075 and for the RB3 Gen 2 came back as [the same bytes](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/README.md?plain=1#L397). The delegate prepares the graph on the board, with the board's own QAIRT.

### Input layout: read it, don't assume it

| File | Route | Input that came back |
|---|---|---|
| YOLOv11n and YOLO26n, float | zoo export | `1x640x640x3`, float |
| YOLOv11n and YOLO26n, w8a8 | raw compile, no layout flag | `1x3x640x640`, float |
| Shelf YOLOX-s, w8a8 | raw compile, no layout flag | `1x3x640x640`, float |
| DM-Count, w8a8 | raw compile, `--force_channel_last_input image --quantize_io` | `1x544x960x3`, int8 |
| Smoke, forklift and card YOLOX-s, w8a8 | the same with `--quantize_io_type uint8` | `1x640x640x3`, `1x544x960x3` and `1x1088x1920x3`, uint8 |

So "w8a8" doesn't mean the file takes bytes. Without `--quantize_io` the inside is 8-bit and the door is still float. [AI Hub's option list](https://workbench.aihub.qualcomm.com/docs/hub/api.html) (read 26 Dec 2026) says the same: inputs and outputs are not quantized by default.

- **`--force_channel_last_input <input name>`** if IMSDK or an OpenCV frame feeds the model. Both are channels-last. A single-channel output needs no flag: the bytes are the same either way.
- **`--quantize_io`** if you want to hand over the frame's bytes. In DM-Count the input scale came out as [1/255 with zero point -128](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/results/aihub/w8a8_qio_io.json#L13), so a pixel only shifts by 128. Add `--quantize_io_type uint8` and it doesn't even shift.
- Both belong on the TFLite compile job, not on the quantize job.

In your own code, ask the file:

```python
shape = net.get_input_details()[0]["shape"]
channels_first = shape[1] == 3
```

## Set up Python without losing a day

**On your computer, for AI Hub:**

- **An arm64 Python on an Apple Silicon Mac.** Check with `python3 -c "import platform; print(platform.machine())"`. `ai-edge-litert` has [Mac wheels for arm64 only](https://pypi.org/project/ai-edge-litert/#files) (read 26 Dec 2026). Under an Intel Python, pip walks back through old releases of `qai-hub-models` until it finds something ancient. The export then ends in `QAIRT version 2.38 is not supported by AI Hub`, which says nothing about the real cause. That's from my notes of July 2026, I kept no log. A terminal running under Rosetta does this too.
- **Python 3.10 to 3.13.** `qai-hub-models` 0.70.0 [asks for `>=3.10, <3.14`](https://pypi.org/project/qai-hub-models/).
- **Pin `qai-hub-models==0.59.0` if you follow my guides.** Newer releases ignore the name in square brackets, so `ultralytics` is missing and the YOLO export [can't load the model](https://github.com/SamuelAlexander/dragonwing-yolo26-cpu-to-npu/blob/5e5e97683da734af726fbf133030788f1d35206f/README.md?plain=1#L110) (0.70.0, checked 26 Dec 2026). They want [`qai-hub-models install <model>`](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/README.md?plain=1#L185) instead. The old `python -m qai_hub_models.models.<model>.export` [is gone since 0.64.0](https://github.com/SamuelAlexander/dragonwing-yolov11-cpu-to-npu/blob/e6e76b3656edc9877ce79f1a579d13ab71b3ead1/README.md?plain=1#L133).
- **A second environment for Ultralytics.** `qai-hub-models` 0.59.0 pins `ultralytics==8.4.45`, which [doesn't carry the YOLO26-depth weights](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/README.md?plain=1#L173).

**On the board:** a virtual environment with `ai-edge-litert` and `numpy`. LiteRT 2.1.6, 2.4.1 and 2.5.0 all worked with the QAIRT 2.46 delegate. Write down the version you time with. I didn't always, as the run list shows.

## When the AI Hub command stops

Most of these look like failures and aren't. The full messages are in [Error messages, word for word](08-error-index.md).

| What you see | What it means | Do this |
|---|---|---|
| `Something went wrong (an exception was thrown)` | the tool hides the real error | [set `QAIHM_CLI_VERBOSE_EXCEPTIONS=1`](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/README.md?plain=1#L149) |
| `QAIRT version ... is not supported` after "Scheduled compile job" | the compile is fine, a later step isn't | [fetch the file by job ID](https://github.com/SamuelAlexander/dragonwing-yolov11-cpu-to-npu/blob/e6e76b3656edc9877ce79f1a579d13ab71b3ead1/README.md?plain=1#L153) |
| It hangs at `PROVISIONING_DEVICE` | the profile job waits for a real board, the compile is done | [stop it](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/README.md?plain=1#L490), or use `--skip-profiling --skip-inferencing` from the start |
| `Model file has not yet been uploaded` | you asked seconds too early | [retry for up to two minutes](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/scripts/aihub_compile.py#L117) |
| A quantize job that doesn't move | mine sat for almost two hours | [submit it again](https://github.com/SamuelAlexander/dragonwing-shelf-monitor/blob/9ad57f13bc6bdc181afcb0b452113c3dc30e809b/README.md?plain=1#L201) |
| `Model cannot be published: no release assets available` | a file is missing from the wheel, for [48 of 216 models](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/zoo_assets_check.log#L2) in 0.59.0 | [create an empty one](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/README.md?plain=1#L402) |
| `OSError: [Errno 22]` in a script | it asks whether it may clone a repository, and nobody answers | [`always_answer_prompts(True)`](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/README.md?plain=1#L155) |

Any finished job gives you its file later, from any computer signed in to your account:

```python
import qai_hub as hub
hub.get_job("jXXXXXXXX").get_target_model().download("model.tflite")
```

## How do I load it?

The same `.tflite` runs on the CPU or the NPU. You choose when you load it, not when you compile it. This is the loader I use, close to [the version in the tap-the-gap project](https://github.com/SamuelAlexander/dragonwing-tap-the-gap/blob/5c697c85dd7369b7cb84247667535043acffaed4/scripts/ghost/features.py#L19):

```python
import os
from pathlib import Path

from ai_edge_litert.interpreter import Interpreter, load_delegate


def load(path, npu=True, core="0", mode="1", cache="graph-cache", threads=8):
    delegates = []
    if npu:
        os.makedirs(cache, exist_ok=True)        # a missing folder is ignored without a word
        st = os.stat(path)
        delegates = [load_delegate("/usr/lib/libQnnTFLiteDelegate.so", options={
            "backend_type": "htp",               # the NPU
            "htp_device_id": core,               # "0" or "1": the board has two
            "htp_performance_mode": mode,        # a number in quotes, never a word
            "cache_dir": cache,
            "model_token": f"{Path(path).stem}-{st.st_size}-{int(st.st_mtime)}",
        })]
    net = Interpreter(model_path=str(path), num_threads=threads, experimental_delegates=delegates)
    net.allocate_tensors()
    return net
```

`load(path, npu=False)` gives you the CPU run to compare with.

**Every option is a string, and most must hold a number.** The delegate parses them with `stoi`. Give it a word and the process dies with an error Python can't catch:

```
terminate called after throwing an instance of 'std::invalid_argument'
  what():  stoi
exit status: 134
```

That was [`{"log_level": "error"}`](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/delegate_stoi.log#L1) on 10 Dec 2026.

| Option | Value | Meaning |
|---|---|---|
| `backend_type` | `"htp"` or `"gpu"` | a word is right here |
| `htp_performance_mode` | `"1"`, `"2"` and others | clock speed, [all values](03-how-fast.md#which-performance-mode) |
| `htp_device_id` | `"0"` or `"1"` | which NPU core |
| `log_level` | `"1"` | [errors only](https://github.com/SamuelAlexander/dragonwing-yolov11-cpu-to-npu/blob/e6e76b3656edc9877ce79f1a579d13ab71b3ead1/scripts/delegate_probe.py#L17) |
| `htp_precision` | `"1"` | [16-bit float](https://github.com/SamuelAlexander/dragonwing-yolov11-cpu-to-npu/blob/e6e76b3656edc9877ce79f1a579d13ab71b3ead1/scripts/delegate_probe.py#L17) |
| `cache_dir`, `model_token` | a folder that exists, a name | [keeps the prepared graph](03-how-fast.md#keep-the-prepared-graph) |

The size and date in `model_token` matter. Without them a changed model can pick up the old graph.

The first load prints a wall of `Starting stage:` lines. That's the graph preparation, not an error.

## Did every node go to the NPU?

In an IMSDK container the delegate tells you while it loads:

```
VERBOSE: Replacing 317 out of 317 node(s) with delegate (TfLiteQnnDelegate) node, yielding 1 partitions for the whole graph.
```

Both numbers equal and `1 partitions`: the [whole network](https://github.com/SamuelAlexander/dragonwing-train-countdown/blob/3e951bc31cd67b64c705534c741d69ff08fabfa1/results/app/delegate.txt#L2) is on the NPU.

This is a partial fallback, [RTMDet-m in the fall-detection app](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/results/bench/pipeline_1080p.log#L13):

```
VERBOSE: Replacing 458 out of 459 node(s) with delegate (TfLiteQnnDelegate) node, yielding 3 partitions for the whole graph.
```

Three partitions: NPU, CPU, NPU. The node in the middle makes the data cross over twice. The reason stands [in the log of a first load](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/results/board/m5/fall_app.log#L12), in a wall of `<E>` lines. Once the graph is cached they are gone:

```
[1]  <E> Unsupported input/output datatypes requested for the HTP Op 'GatherNd' in the node 'node_id_0_op_type_GatherNd_op_count_0'. There is a mismatch for the combination of inputs and outputs.
```

Nothing stops. The app runs, and that node runs on the CPU. I left it that way. If you see many partitions, find the operation by its name in those lines and replace it before you compile.

### In plain Python the line may not show up

None of the logs I kept from plain Python on the board contain the `Replacing` line, the new ones of 27 Dec included. So ask the interpreter:

```python
def whole_graph(net):
    ops = net._get_ops_details()
    blocks = [o for o in ops if o["op_name"] == "DELEGATE"]
    if len(blocks) != 1:
        return False
    first = {d["index"] for d in net.get_input_details()}
    last = {d["index"] for d in net.get_output_details()}
    return first <= set(blocks[0]["inputs"]) and last <= set(blocks[0]["outputs"])
```

`True` means a single block takes the model's input and gives its output. I ran the single-output form of this check on the board on 25 Dec 2026†. This version handles several outputs. I ran it as printed on the board on 27 Dec 2026: [`True` for six detector files](../results/2026-12-27-board/look.raw.log#L421-L427) with three outputs each.

> **Gotcha:** don't count the operations that are left. The list still holds every original node next to the `DELEGATE` block. [DINOv2 shows 534 of them](https://github.com/SamuelAlexander/dragonwing-tap-the-gap/blob/5c697c85dd7369b7cb84247667535043acffaed4/results/gate1/dinov2_vits14_672x672_float.json#L10), as if nothing had moved. On AI Hub's farm all 534 ran on the NPU.

### Before you have a board

An AI Hub profile job lists every layer with the unit it ran on. That's how I got the `(farm)` counts, and [`aihub_quantize.py`](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/scripts/aihub_quantize.py#L151) prints them. Read the list, don't just look for a green job. AI Hub's documentation says ["TfLite and ONNX Runtime always include CPU fallback"](https://workbench.aihub.qualcomm.com/docs/hub/api.html) (read 26 Dec 2026).

## What if the graph is too big?

The delegate prepares the whole graph on the board, at load time. For most models that takes seconds. For a few it takes so long that you never see a result.

**The file size doesn't tell you.** The two V-JEPA ViT-L graphs are [1.4 and 1.5 GB](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/README.md?plain=1#L184) and load in about a minute each. The Mask2Former is 128 MB compiled†, and its TFLite version ran into the farm's time limit:

```
The process ended because it exceeded the maximum execution time. Consult the runtime log for more details.
```

My guess is that the wiring counts more than the weights: a mask for every attention layer in the Mask2Former, a lookup for every pixel in SEA-RAFT. Three things helped:

**1. Compile ahead of time.** Ask AI Hub for `--target_runtime precompiled_qnn_onnx`. The cloud does the preparation, and you get a small `model.onnx` with a big `model.bin`. The Mask2Former then loaded in half a second†. It runs with [`onnxruntime-qnn`](https://pypi.org/project/onnxruntime-qnn/) instead of LiteRT. I used 2.9.0 with `onnxruntime` 1.32.0 in a virtual environment. The wheel brings its own QNN libraries, so the board's QAIRT stays as it is.

```python
import onnxruntime as ort
import onnxruntime_qnn as q

ort.register_execution_provider_library("QNNExecutionProvider", q.get_library_path())
npu = [d for d in ort.get_ep_devices()
       if d.ep_name == "QNNExecutionProvider" and d.device.type == ort.OrtHardwareDeviceType.NPU][:1]

options = ort.SessionOptions()
options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")   # all on the NPU, or an error
options.add_provider_for_devices(npu, {"backend_path": q.get_qnn_htp_path(),
                                       "htp_performance_mode": "burst"})   # here it is a word
net = ort.InferenceSession("model.onnx", options)
```

I like the fallback switch. With it, a model that loads is a model that runs on the NPU, and you don't have to read logs.

**2. Write the big operation differently.** SEA-RAFT looks up matches with `grid_sample`. As exported, the TFLite and the DLC build both hit the farm's time limit†. The same sums as batched `matmul` gave the same flow in a third of the time†: compare the two SEA-RAFT rows in the table. The rewrite alone wasn't enough, though. Its DLC build timed out as well, so both rows use the precompiled route.

**3. Split it.** V-JEPA's surprise score needs an encoder over eight frames, and another encoder plus a predictor over six. I compiled [two graphs](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/README.md?plain=1#L172) and compare their outputs in Python.

If the graph does load and only the start is slow, you don't need any of this. [Keep the prepared graph](03-how-fast.md#keep-the-prepared-graph) in a cache.

## Stop the process cleanly

The delegate frees its memory on the NPU only when the process closes it. `kill -9`, `os._exit` and a crash skip that step, and the graph stays mapped after the process is gone.

I found out with the V-JEPA app. It ended with `os._exit(0)`, and after a series of runs new graphs failed with `Error 6001` and `Error 1003`. The kernel's list held [206 buffers, 10.9 GB](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/board-run-2026-12-10.md?plain=1#L141). Only a reboot freed them. After the fix the count stayed at [15 through every run](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/board-run-2026-12-10.md?plain=1#L146), including a Ctrl+C and a plain `kill`.

Look at yours with:

```bash
sudo cat /sys/kernel/debug/dma_buf/bufinfo
```

The total stands at the end. About 15 objects after a clean start is normal on my board.

The fix, in order:

1. Turn SIGINT and SIGTERM into a stop flag. [The code](01-first-day.md#how-do-i-leave-a-job-running-and-stop-it) is in chapter 1.
2. Join the threads that hold an interpreter.
3. `del` the interpreters.
4. Leave normally.

If the process crashes while it closes, join the threads first. Don't skip the closing.

## What I don't know yet

- **Where the `? of N` rows ran.** I kept no placement log for them. Their speed suggests the NPU, but that's a guess, not a count.
- **Why some models answer wrongly.** The float YOLOX and the float head detector are wrong on QAIRT 2.46 and right on 2.50. The float Face Attributes is wrong on both. MediaPipe's person detector I only tried on 2.46. What I ruled out so far is in [chapter 4](04-right-answers.md#why-does-the-float-model-give-garbage-on-the-npu).
- **Whether BGR also helps YOLOX in an IMSDK pipeline,** and with its [blind spots](05b-imsdk-in-depth.md#what-does-stock-yolox-miss). I only tried it in Python, on COCO.
- **What a leftover node costs.** I never timed RTMDet-m without its `GatherNd`.
- **Where the limit for "too big" is.** I have two models that didn't make it and no rule that would have predicted them.
- **Whether a precompiled file moves** to another chip or a newer QAIRT. I ran each only on the IQ-9075, with the libraries from its own wheel.
- **How the two routes compare on the board.** A U-Net took the same time both ways, but on the farm.
- **w8a16 on this board.** None of these logs has a model in it.
- **Newer software.** All host runs through the TFLite delegate used QAIRT 2.46, and the container runs used image 2.1.0. The two don't always [give the same answers](04-right-answers.md#why-does-the-float-model-give-garbage-on-the-npu). QAIRT 2.49 got [two YOLO models and no more](01-first-day.md#should-i-take-246-or-249). Nothing here ran on image 2.2.0.
- **The newest exporter.** I haven't run a full export on `qai-hub-models` 0.70.0, only its ready-made files. AI Hub's client also warns that traced TorchScript [will be dropped](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/README.md?plain=1#L156) in favor of `torch.export`. I haven't made that switch.

---

[Contents](../README.md) | Back: [First day with the board](01-first-day.md) | Next: [How fast is it, and how to measure without fooling yourself](03-how-fast.md)
