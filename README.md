# Will my model run on the Dragonwing IQ-9075? A field guide

Will it run, how fast, and why does it fail? Answers I measured on my own board, each with its log.

**Author:** Samuel Alexander  
**Board:** Qualcomm Dragonwing IQ-9075 EVK, Ubuntu 24.04  
**Software:** QAIRT 2.46, LiteRT 2.1.6 to 2.5.0, IMSDK 2.1.0 container (QAIRT 2.50)  
**Checked:** 26 and 27 Dec 2026

![Four panes from the board: a camera view of a market street, then the depth maps of three models for the same frame, each labeled with its time on the NPU](https://raw.githubusercontent.com/SamuelAlexander/dragonwing-monocular-depth/0c387ed4706008a8557a308d398989df17b465bc/images/hero.gif)

*The same picture through three depth models on the NPU, in the default mode. The fastest isn't the best. Watch what the 8-bit files do to the night market.*

For months my NPU numbers were slower than they had to be, because of [a setting I didn't know existed](docs/03-how-fast.md). A model ran without a single error and found [no train in a picture of a train](docs/04-right-answers.md). And a graphics package [locked me out of my own desktop](docs/01-first-day.md#which-packages-break-the-desktop).

I've built about 20 projects on this board: detectors, pose, depth, crowds, faces, a video transformer, a 30B language model. The same questions came back in each of them, so I collected the answers here.

This is for you if you have the board, or are thinking about getting it, and want your own model on it. You should know some Python and be at home in a terminal. The chapters explain the NPU's words as they come up. These five you meet right away:

- **LiteRT** runs `.tflite` files. It used to be called TensorFlow Lite.
- **QAIRT** is Qualcomm's AI runtime on the board. The **delegate** is its plug-in that hands a `.tflite` file to the NPU.
- **AI Hub** is Qualcomm's cloud service. It turns a PyTorch model into a `.tflite`, and can test it on a hosted board, which I call the farm.
- **IMSDK** is Qualcomm's set of plug-ins for video pipelines. I run it in a container.
- **w8a8** is what you may know as int8: 8-bit weights, and 8-bit values between the layers.

## Will my model run?

Probably yes. Every `.tflite` in [my tables](docs/02-will-my-model-run.md#is-my-model-on-the-list) that I sent to the board's NPU loaded. The harder question is whether the answers are still right.

![A decision path of five questions. Is there a .tflite file? If not, compile it on AI Hub. Does it load on the NPU? If not, compile it ahead of time. Is every node on the NPU? If not, replace the operation. Same answer as the CPU? If not, don't ship it. Fast enough? If not, look around the model](images/will-it-run.png)

*Go down the left side. The red box is the step people skip: a wrong model gives no error.*

| Your question | Where |
|---|---|
| Which model do I start with? | [Start with this file](#start-with-this-file) |
| How do I get a `.tflite`? | [Get your model there](docs/02-will-my-model-run.md#get-your-model-there) |
| Loading takes forever, or AI Hub's test times out | [What if the graph is too big?](docs/02-will-my-model-run.md#what-if-the-graph-is-too-big) |
| Is all of it on the NPU? | [Did every node go to the NPU?](docs/02-will-my-model-run.md#did-every-node-go-to-the-npu) |
| How do I measure the speed? | [The recipe](docs/03-how-fast.md#the-recipe) |
| Are the answers right? | [How do I prove that the NPU answers like the CPU?](docs/04-right-answers.md#how-do-i-prove-that-the-npu-answers-like-the-cpu) |
| Why does my 8-bit model give zeros? | [Why is the output all zeros?](docs/04-right-answers.md#why-is-the-output-all-zeros) |
| Why is it slower than AI Hub said? | [Why is my number slower than AI Hub's?](docs/03-how-fast.md#why-is-my-number-slower-than-ai-hubs) |
| Do I need a container, and which? | Not to run a model from Python. For IMSDK's video pipelines, [the 2.1.0 image](docs/05-imsdk-pipelines.md#container-or-ubuntu-packages-and-which-version) |
| Will a 7B language model run? | [The short answers of chapter 7](docs/07-language-and-vision-models.md#the-short-answers) |
| I have an error message | [Error messages, word for word](docs/08-error-index.md) |

## Start with this file

I picked these from my own runs. A pick has a time measured on the board, and I compared its answers with the CPU or the original model. Some of those checks were small, and the table says which. They tell you that the NPU computes the model right, or how far it's off. They don't tell you that the model is good at your scene, so try it on your own pictures.

| Task | Start with | Time on the NPU | Why | Known weakness | License of the model |
|---|---|---|---|---|---|
| Detection | [YOLOX, AI Hub release v0.70.0](docs/02-will-my-model-run.md#download-the-ready-made-file), 640x640, w8a8 | [3.36 ms](results/2026-12-27-board/time_model.raw.log#L571) (run T) | A ready-made file, no account needed. On [1,000 varied pictures](docs/02-will-my-model-run.md#the-detectors-on-1000-varied-pictures) the NPU found [95% of the boxes](results/2026-12-27-coco/scores.log#L35) the float file finds, with the same class | In 8 bits, its boxes fit less exactly, small ones most of all: COCO's score falls [from 37.6 to 34.3](results/2026-12-27-coco/scores.log#L46). Feed it [BGR, not the RGB on its label](docs/02-will-my-model-run.md#the-detectors-on-1000-varied-pictures): that gave [4.0 points more](results/2026-12-27-coco/scores.log#L49). Stock YOLOX [misses](docs/05b-imsdk-in-depth.md#what-does-stock-yolox-miss) people lying down, bags on the floor and small people. The float file is [wrong on QAIRT 2.46](docs/04-right-answers.md#why-does-the-float-model-give-garbage-on-the-npu) and right on 2.50 | [Apache-2.0](https://github.com/SamuelAlexander/dragonwing-train-countdown/blob/3e951bc31cd67b64c705534c741d69ff08fabfa1/README.md?plain=1#L285) |
| Pose, a single person | [MediaPipe pose landmarks, lite](docs/02-will-my-model-run.md#pose-segmentation-and-hands), 256x256, float | 2.04 ms† (run M) | 33 body points, a median of 0.26 px away from the CPU's in 120 frames† | It needs a crop of the person, and MediaPipe's own person detector finds nobody on the NPU. Run that part on the CPU: 7.78 ms† | [Apache-2.0](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20BlazePose%20GHUM%203D.pdf) |
| Pose, several people | [YOLO26s pose](docs/02-will-my-model-run.md#pose-segmentation-and-hands), 640x640, float | 15.0 ms† (run M) | Finds the people and their 17 points in a single run. Same 4 people as the CPU† | I checked it on a single picture. The license | [AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE) |
| Segmentation, objects | [YOLO26s segment](docs/02-will-my-model-run.md#pose-segmentation-and-hands), 640x640, float | 22.7 ms†, default mode (run L) | The same five masks as the CPU†, which takes 160 ms† on 8 threads | I checked it on a single picture, and never timed it in mode 1. The license | [AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE) |
| Segmentation, a person against the background | [MediaPipe selfie mask](docs/02-will-my-model-run.md#faces), 256x256, float | [1.06 ms](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/npu-models.json#L218) (run H) | Small and fast. [0.0006 away from the CPU](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/npu-models.json#L223-L229) on average, on a scale of 0 to 1, in 5 frames. The worst pixel was 0.24 off | You get a single mask for everybody in the picture. Google says it isn't for people [more than 4 m away](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20MediaPipe%20Selfie%20Segmentation.pdf) (read, not measured) | [Apache-2.0](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/models/SOURCES.md?plain=1#L20) |
| Depth | [Depth Anything V2-S](docs/02-will-my-model-run.md#depth-crowds-and-features), 518x392, float | 44.7 ms‡, or [61.8 ms](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/bench_log.csv?plain=1#L2) in the default mode (run J) | The best of my depth models against [measured depth in 24 indoor pictures](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/accuracy.log#L29-L44), and [the same as the CPU](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/verify_npu.log#L28) | It says what is nearer, not how many meters. Don't take its 8-bit file: [it falls apart at night](docs/04-right-answers.md#what-goes-into-the-calibration-set) | [Apache-2.0](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/README.md?plain=1#L502) |
| Faces | [face_det_lite](docs/02-will-my-model-run.md#faces), 640x480, float | [4.24 ms](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/npu-models.json#L113) (run H) | Its box lands [0.4 px](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/README.md?plain=1#L446) from the CPU's | It wants a gray 4:3 picture. Pad yours, don't squash it: that took the score [from 0.681 to 0.925](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/README.md?plain=1#L226-L229) | [BSD-3-Clause](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/models/SOURCES.md?plain=1#L10) |
| Counting a dense crowd | [DM-Count](docs/02-will-my-model-run.md#depth-crowds-and-features), 960x544, w8a8, 8-bit in and out | [14.6 ms](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/results/bench_log.csv?plain=1#L7) (run K) | Its count stays within [0.58% of the original model's](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/results/npu_vs_ref/w8a8_qio_htp.json#L5-L6) on average, 3.09% at worst, in 50 frames | It wants a high camera. [Close up at eye level](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/README.md?plain=1#L356) it goes wrong | Code MIT. The weights come from a research dataset, so [treat them as non-commercial](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/README.md?plain=1#L118) |
| Counting a few people | YOLOX from the first row, with [a tracker](docs/05-imsdk-pipelines.md#pipeline-1-a-file-in-boxes-and-tracks-in-python-an-mp4-out) | as above | You get a box per person, so you can count at a door or in a zone | In a crowd the [track IDs jump](docs/05b-imsdk-in-depth.md#can-i-trust-the-track-ids), and IMSDK returns [50 boxes at most](docs/05-imsdk-pipelines.md#why-do-i-only-get-5-boxes). My people app ran the YOLOX of Qualcomm's samples, another build, which I didn't compare with the CPU | Apache-2.0 |
| Counting heads | Nothing qualifies | - | My 8-bit head detector runs, but I have no comparison with the CPU. Its float file is [wrong on QAIRT 2.46 and right on 2.50](docs/04-right-answers.md#why-does-the-float-model-give-garbage-on-the-npu), where I haven't timed it | - | - |
| Language | Nothing qualifies | - | I haven't run a language model on the NPU. [Muse Glimmer 30B](docs/07-language-and-vision-models.md) writes [2.84 tokens/s](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/README.md?plain=1#L253-L256) on the CPU, and I never scored its answers | - | [Apache-2.0](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/README.md?plain=1#L428) |
| Vision-language | Nothing qualifies | - | The same model took [212 s](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/results/inspect_low_bentpin.log#L28) for a photo, on the CPU. On another photo it found the real fault and [made up a part](docs/07-language-and-vision-models.md#how-far-can-you-trust-what-it-sees) | - | Apache-2.0 |

Times are for the model alone on a single NPU core in mode 1, unless the row says otherwise. They come from the board's own QAIRT 2.46, and the [run letter](docs/02-will-my-model-run.md#the-runs-behind-the-table) has the rest. † and ‡ mean measured, not published yet. I read the linked license pages on 26 Dec 2026.

**The license can change the pick.** AGPL-3.0 asks you to open the source of what you build around the model. Ultralytics [sells another license](https://www.ultralytics.com/license) for closed products.

- **AGPL-3.0 is fine for you?** [YOLOv11n](https://github.com/SamuelAlexander/dragonwing-yolov11-cpu-to-npu/blob/e6e76b3656edc9877ce79f1a579d13ab71b3ead1/results/bench_log.csv?plain=1#L6) in w8a8 is a quick detector too: 3.83 ms‡, or 6.00 ms in the default mode. It finds the same five objects as the CPU in my test picture. The better detector is YOLO26n in float: [42.4](results/2026-12-27-coco/scores.log#L14) on COCO's scale against YOLOX's 34.3, on the same 1,000 pictures, and [99% of the CPU's boxes](results/2026-12-27-coco/scores.log#L40). It takes [7.75 ms](results/2026-12-27-board/time_model.raw.log#L169).
- **You need depth in meters?** [YOLO26m-depth](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/bench_log.csv?plain=1#L15) in float gives them, at 50.1 ms in the default mode. Also AGPL-3.0.
- **You need object masks in a closed product?** I have nothing for you. Mask2Former passed my check at 275 ms† in burst, but Meta's weights are [CC BY-NC 4.0](https://github.com/facebookresearch/Mask2Former/blob/main/MODEL_ZOO.md#license), so non-commercial.
- **You need to count a crowd in a product?** Train DM-Count on pictures you may use.

## The chapters

| Chapter | What it answers |
|---|---|
| 1. [First day with the board](docs/01-first-day.md) | What to install, what to leave alone, and a first model on the NPU |
| 2. [Will my model run on the NPU?](docs/02-will-my-model-run.md) | Every model I ran, the routes from PyTorch to the board, and how to load a file |
| 3. [How fast is it?](docs/03-how-fast.md) | Performance modes, two NPU cores, many streams, and a fair way to measure |
| 4. [It runs, but the answers are wrong](docs/04-right-answers.md) | Comparing with the CPU, 8 bits, scores stuck at 0.50, zeros |
| 5. [IMSDK pipelines that work](docs/05-imsdk-pipelines.md) | Five pipelines to copy: file, webcam, two models, raw tensors, MQTT |
| 5b. [IMSDK in depth](docs/05b-imsdk-in-depth.md) | For later: clips the decoder refuses, missing boxes, track IDs, how many streams fit |
| 6. [From boxes to decisions](docs/06-live-cameras-and-robots.md) | Live cameras, chained models, alerts that don't flicker, distance, robots |
| 7. [Language and vision-language models](docs/07-language-and-vision-models.md) | What fits in memory, how fast it talks, and what waits |
| 8. [Error messages, word for word](docs/08-error-index.md) | The message, its cause and its fix |

New to the board? Start with chapter 1. Already running something? Go to the chapter that has your problem. Each of them stands alone.

## The best build of every model I ran

![A race over three seconds: the NPU gets through 274 shelf photos, the CPU through 84 with the same 8-bit model and 24 with the float model](https://raw.githubusercontent.com/SamuelAlexander/dragonwing-shelf-monitor/9ad57f13bc6bdc181afcb0b452113c3dc30e809b/images/npu-cpu.gif)

*Why you want it on the NPU: a YOLOX-s at 640x640, model alone, [drawn from the measured times](https://github.com/SamuelAlexander/dragonwing-shelf-monitor/blob/9ad57f13bc6bdc181afcb0b452113c3dc30e809b/results/bench/README.md?plain=1#L18-L20). The NPU ran in burst here, mode 2.*

I ran 76 builds: a model, at a size, in a precision. This table has the best build of each model, which means the best answers first and the speed second. A build that needs the container's QAIRT 2.50 only gets in if the board's own 2.46 has nothing as good. [Chapter 2](docs/02-will-my-model-run.md#is-my-model-on-the-list) has all 76, with the CPU time, the load time and the nodes on the NPU.

- **Default and mode 1** are milliseconds for the model alone on a single NPU core, not for a whole app. They are the delegate's `htp_performance_mode`: not set, or set to `"1"`. Use mode 1 for your own work, it's [1.4 to 1.8 times faster](docs/03-how-fast.md#which-performance-mode) for most models here.
- **Answers** compares the NPU with the CPU, or with the original model. *Same* means it passed my check, not that the model is accurate. *Partly* means that some of the output is off. If nobody compared two builds, the float build is listed.
- **A linked number** opens its log line. † and ‡ mean measured, not published yet.
- **Run** is a letter in [the list of runs](docs/02-will-my-model-run.md#the-runs-behind-the-table), with the date, QAIRT and LiteRT version, CPU governor and number of runs.
- **Not every clock covers the same.** Some runs time the model alone, others the copying of its input and output too. [This table](docs/02-will-my-model-run.md#nodes-loading-time-and-what-the-clock-covered) says which, so don't rank two models by a few tenths.
- A dash means not measured.

| Task | Model | Input, W x H | Precision | Default, ms | Mode 1, ms | Answers | Run |
|---|---|---|---|---|---|---|---|
| Detection | YOLOv11n detect | 640x640 | w8a8 | [6.00](https://github.com/SamuelAlexander/dragonwing-yolov11-cpu-to-npu/blob/e6e76b3656edc9877ce79f1a579d13ab71b3ead1/results/bench_log.csv?plain=1#L6) | 3.83‡ | [same](https://github.com/SamuelAlexander/dragonwing-yolov11-cpu-to-npu/blob/e6e76b3656edc9877ce79f1a579d13ab71b3ead1/results/bench_log.csv?plain=1#L6) | A |
| Detection | YOLO26n detect | 640x640 | float | [11.4](results/2026-12-27-board/time_model.raw.log#L137) | [7.75](results/2026-12-27-board/time_model.raw.log#L169) | [same](results/2026-12-27-board/compare.raw.log#L93-L95) | T |
| Detection | YOLO26s detect | 640x640 | float | 17.6† | - | same† | L |
| Detection | YOLO26m detect | 640x640 | float | 35.4† | - | same† | L |
| Detection | YOLOX, AI Hub zoo v0.70.0 (trains) | 640x640 | w8a8 | [5.56](results/2026-12-27-board/time_model.raw.log#L540) | [3.36](results/2026-12-27-board/time_model.raw.log#L571) | [same](results/2026-12-27-coco/scores.log#L59-L66) | T |
| Detection | RTMDet-m person | 640x640 | w8a8 | [12.2](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/results/bench/bench_log.csv?plain=1#L2) | [7.93](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/results/bench/bench_log.csv?plain=1#L3) | not checked | C |
| Detection | YOLOX-s smoke and fire | 640x640 | w8a8 | [5.59](https://github.com/SamuelAlexander/dragonwing-smoke-fire/blob/623afdf2a6cb5068922d4e99b27cec9187f0accf/results/bench_log.csv?plain=1#L5) | [3.29](https://github.com/SamuelAlexander/dragonwing-smoke-fire/blob/623afdf2a6cb5068922d4e99b27cec9187f0accf/results/bench_log.csv?plain=1#L6) | [same](https://github.com/SamuelAlexander/dragonwing-smoke-fire/blob/623afdf2a6cb5068922d4e99b27cec9187f0accf/results/npu_vs_cpu/summary.json#L8) | D |
| Detection | YOLOX-s shelf products | 640x640 | w8a8 | [17.4](https://github.com/SamuelAlexander/dragonwing-shelf-monitor/blob/9ad57f13bc6bdc181afcb0b452113c3dc30e809b/results/bench_log.csv?plain=1#L7) | [12.0](https://github.com/SamuelAlexander/dragonwing-shelf-monitor/blob/9ad57f13bc6bdc181afcb0b452113c3dc30e809b/results/bench_log.csv?plain=1#L3) | [same](https://github.com/SamuelAlexander/dragonwing-shelf-monitor/blob/9ad57f13bc6bdc181afcb0b452113c3dc30e809b/results/npu/cloud_diff.json#L9) | E |
| Detection | YOLOX-s forklifts and people | 960x544 | w8a8 | - | - | [same](https://github.com/SamuelAlexander/dragonwing-near-miss-twin/blob/809bff587f57b06a15ffed724060e18161e3e159/results/dev/ap_second_board.json#L7) | F |
| Detection | YOLOX-s cards and chips | 1920x1088 | w8a8 | [24.4](https://github.com/SamuelAlexander/dragonwing-table-twin/blob/658a21bfd8f3ad4ba95903da27c8ab8736d4bf2b/results/board/npu_modes.log#L4) | [17.0](https://github.com/SamuelAlexander/dragonwing-table-twin/blob/658a21bfd8f3ad4ba95903da27c8ab8736d4bf2b/results/board/npu_modes.log#L5) | [same](https://github.com/SamuelAlexander/dragonwing-table-twin/blob/658a21bfd8f3ad4ba95903da27c8ab8736d4bf2b/results/gates2/gate2_second_detector.json#L8) | G |
| Detection | YOLOX-s heads, QAIRT 2.50 | 640x640 | float | - | - | [same](results/2026-12-27-board/container_compare.raw.log#L31) | U |
| Pose | HRNet pose, 17 points, Qualcomm's IMSDK sample | 192x256 | w8a8 | [2.08](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/results/bench/bench_log.csv?plain=1#L8) | [1.34](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/results/bench/bench_log.csv?plain=1#L9) | not checked | C |
| Pose | YOLO26n pose | 640x640 | float | 16.1† | - | not checked | L |
| Pose | YOLO26s pose | 640x640 | float | 20.4† | 15.0† | same† | M |
| Pose | RTMPose-m, 26 points | 192x256 | float | 3.40† | 2.25† | not checked | M |
| Pose | RTMW-m, 133 points | 192x256 | float | 7.02† | 4.61† | partly† | M |
| Pose | MediaPipe pose landmarks, lite | 256x256 | float | 3.43† | 2.04† | same† | M |
| Pose | MediaPipe pose, its person detector | 224x224 | float | 11.0† | 7.52† | **wrong**† | M |
| Hands | MediaPipe hand detector | 256x256 | float | - | 1.26† | same† | N |
| Hands | MediaPipe hand landmarks | 256x256 | float | - | 1.94† | same† | N |
| Hands | Hand-touch U-Net, group norm rewritten | 448x448 | float | - | 34.2† | same† | N |
| Hands | Hand-touch classifier, a hand at a time | 448x448 | float | - | 16.9† | same† | N |
| Segmentation | YOLO26n segment | 640x640 | float | 14.2† | - | not checked | L |
| Segmentation | YOLO26s segment | 640x640 | float | 22.7† | - | same† | L |
| Segmentation | Mask2Former | 512x512 | float, QNN context binary | 430† | 275† (`burst`) | same† | S |
| Faces | face_det_lite | 640x480 | float | [7.31](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/results/bench_log.csv?plain=1#L4) | [4.24](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/npu-models.json#L113) | [same](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/README.md?plain=1#L446) | I, H |
| Faces | facemap_3dmm | 128x128 | float | [1.01](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/results/bench_log.csv?plain=1#L7) | [0.50](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/npu-models.json#L71) | [same](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/README.md?plain=1#L445) | I, H |
| Faces | EyeGaze | 160x96 | float | [4.78](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/results/bench_log.csv?plain=1#L10) | [2.42](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/npu-models.json#L86) | [same](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/README.md?plain=1#L444) | I, H |
| Faces | 6DRepNet head pose | 224x224 | float | - | [5.28](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/npu-models.json#L26) | [same](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/npu-models.json#L25) | H |
| Faces | HRNetFace, 29 points | 256x256 | float | - | [5.80](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/npu-models.json#L41) | [same](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/npu-models.json#L40) | H |
| Faces | MediaPipe face landmarks, AI Hub, 468 points | 192x192 | float | - | [0.40](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/npu-models.json#L182) | [same](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/npu-models.json#L181) | H |
| Faces | Google face landmarks, 478 points | 256x256 | float | - | [0.75](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/npu-models.json#L155) | [same](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/npu-models.json#L154) | H |
| Faces | Google blendshapes, 52 values | 146 points | float | - | [0.67](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/npu-models.json#L203) | [same](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/npu-models.json#L202) | H |
| Faces | MediaPipe selfie mask | 256x256 | float | - | [1.06](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/npu-models.json#L218) | [same](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/npu-models.json#L217) | H |
| Faces | MobileFaceNet, two faces a run | 112x112 | float | - | [1.60](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/npu-models.json#L140) | [same](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/npu-models.json#L139) | H |
| Faces | CavaFace | 112x112 | float | 14.7† | 10.5† | same† | P |
| Faces | Face Attributes, IMSDK sample | 128x128 | w8a8 | [1.65](https://github.com/SamuelAlexander/dragonwing-driver-monitoring/blob/bb1f935bf37dec6284f2afe31848d580581a0b63/results/bench/bench_log.csv?plain=1#L9) | [0.57](https://github.com/SamuelAlexander/dragonwing-driver-monitoring/blob/bb1f935bf37dec6284f2afe31848d580581a0b63/results/bench/bench_log.csv?plain=1#L10) | not checked | O |
| Depth | Depth Anything V2-S | 518x392 | float | [61.8](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/bench_log.csv?plain=1#L2) | 44.7‡ | [same](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/verify_npu.log#L34) | J |
| Depth | Depth Anything V3-S | 518x518 | float | [133](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/bench_log.csv?plain=1#L8) | - | not checked | J |
| Depth | YOLO26n-depth | 768x576 | float | [25.8](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/bench_log.csv?plain=1#L11) | - | [same](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/verify_npu.log#L52) | J |
| Depth | YOLO26m-depth | 768x576 | float | [50.1](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/bench_log.csv?plain=1#L15) | - | [same](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/verify_npu.log#L70) | J |
| Crowd density | DM-Count crowd density | 960x544 | w8a8, 8-bit in and out | [20.0](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/results/bench_log.csv?plain=1#L6) | [14.6](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/results/bench_log.csv?plain=1#L7) | [same](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/results/npu_vs_ref/w8a8_qio_htp.json#L8) | K |
| Image features | DINOv2-S, patch features | 448x448 | float | - | [42.8](https://github.com/SamuelAlexander/dragonwing-tap-the-gap/blob/5c697c85dd7369b7cb84247667535043acffaed4/results/gate1/dinov2_vits14_448x448_float.json#L13) | [same](https://github.com/SamuelAlexander/dragonwing-tap-the-gap/blob/5c697c85dd7369b7cb84247667535043acffaed4/results/gate1/dinov2_vits14_448x448_float.json#L6) | R |
| Video features | V-JEPA 2.1 ViT-B, image encoder | 384x288 | float | [39.0](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/bench_log.csv?plain=1#L5) | [28.5](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/bench_log.csv?plain=1#L6) | [same](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/bench_log.csv?plain=1#L5) | Q |
| Video features | V-JEPA 2 ViT-L, target encoder | 8 x 256x256 | float | - | [271](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/bench-surprise-nf8c3s2.log#L77) | [partly](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/board-run-2026-12-10.md?plain=1#L70) | Q |
| Video features | V-JEPA 2 ViT-L, context encoder and predictor | 6 x 256x256 | float | - | [238](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/bench-surprise-nf8c3s2.log#L154) | [same](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/board-run-2026-12-10.md?plain=1#L71) | Q |
| Optical flow | SEA-RAFT (M), lookups as `matmul` | 2 x 480x384 | float, QNN context binary | 220† | 139† (`burst`) | same† | S |
| Language and vision | Muse Glimmer 30B | text and pictures | Q4_K, 16.76 GB | - | - | on the CPU, [2.84 tokens/s](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/README.md?plain=1#L253-L256), [chapter 7](docs/07-language-and-vision-models.md) | - |

Two models are only in chapter 2, because I have neither a time nor a check for them: AdaFace and SCRFD. Two more networks never ran on my board, only on [AI Hub's farm](docs/02-will-my-model-run.md#only-on-ai-hubs-farm).

## How far to trust it

- **Every number is linked, or says that its log isn't public.** The link goes to a log at a fixed commit in a public repository, or to the guide that shows the output. The [`sources`](sources) folder has a list for each chapter: statement, number, link and date. Chapter 5b shares the list of chapter 5. The raw logs of the runs I did for this guide are in [`results`](results) and [`sources/checks`](sources/checks).
- **"Measured, not published yet"** means I ran it on this board and the log isn't public. You have only my word for it.
- **"Read, not measured"** means it comes from somebody's page, with the date I read it.
- **It's the same board every time.** I can't tell you how much two boards differ.
- **It isn't an official Qualcomm document.** The mistakes in it are mine.

### Which versions

| Part | What I ran | What was newer on 26 Dec 2026, and isn't covered |
|---|---|---|
| QAIRT on the board | 2.46.0 | [2.49](docs/01-first-day.md#should-i-take-246-or-249), tried only from its unpacked files |
| IMSDK container | 2.1.0, with QAIRT 2.50 | [2.2.0](docs/05-imsdk-pipelines.md#pin-the-digest) |
| LiteRT | 2.1.6, 2.4.1 and 2.5.0, [by run](docs/02-will-my-model-run.md#the-runs-behind-the-table) | |
| `qai-hub-models` | 0.58.0 and 0.59.0 for exports | 0.70.0, tried only for its ready-made files |
| llama.cpp | build `dd1ea52` of August 2026 | today's builds |

## What's missing

Each chapter ends with what I don't know. These are the gaps you'll notice first:

- **Power and heat.** The board has no power sensor that Linux can read, and I haven't measured at the plug.
- **Cameras on the board's own connectors, RTSP and H.265.** I used USB webcams and H.264 files.
- **Many live cameras at once.** The ten-stream result is from files.
- **Language models on the NPU, and any speech model.** My language model ran on the CPU.
- **w8a16.** I couldn't get it into a `.tflite` for this board.
- **A robot.** I haven't driven an arm or a vehicle from this board.
- **Why some float models answer wrongly on the NPU.** I know which ones. For two it was the runtime version, for a third the 16-bit floats, and for the others I don't have the cause.
- **Some short scripts printed in the chapters.** The two for measuring and comparing, and the check for leftover nodes, ran on the board exactly as printed on [27 Dec 2026](results/2026-12-27-board/). The AI Hub export ran with another size and other output names. The others are cut down from longer scripts that ran, and the text beside each says what I tested.

## Found a mistake?

[Open an issue](https://github.com/SamuelAlexander/dragonwing-field-guide/issues) with the chapter, the sentence, and what you saw instead. If it's a number, please add what makes it comparable: board, QAIRT and LiteRT version or container tag, model, input size, precision, performance mode, CPU governor, and the log. [This list](docs/03-how-fast.md#what-must-i-write-beside-a-number) has all of it. A log that proves me wrong is the most useful thing you can send.

If you change a row in chapter 2, run `python3 scripts/model_table.py`. It picks the best builds again and rebuilds the big table on this page. `./verify` then checks that table, the printed scripts and every link inside the repo.

## Credits

The pictures in the chapters come from my project guides, and each guide names its footage. These sources ask to be named:

- **The warehouse** in chapters 4 and 6: [PhysicalAI-SmartSpaces](https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces) by NVIDIA, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), cropped and drawn on.
- **The person who falls** in the diagram of chapter 5: CAUCAFall by J. C. Eraso and others, Universidad del Cauca, on [Mendeley Data](https://data.mendeley.com/datasets/7w7fccy7ky/5), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), cropped and drawn on.
- **COCO's annotations**, for the test on 1,000 pictures: the [COCO Consortium](https://cocodataset.org/#termsofuse), CC BY 4.0.
- **Montserrat**, the font in the drawings: [SIL Open Font License](images/fonts/OFL.txt).

## License

The text and the scripts are under [Apache-2.0](LICENSE). The pictures and the font keep their own licenses.
