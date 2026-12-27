# From boxes to decisions: live cameras, chained models and robots

My attention monitor watched somebody sleep at a desk, and raised the alarm for 5 frames.

That was a test clip, and the models saw it well enough. My rule started its timer again after every lucky frame. I changed the rule, left the models alone, and the same clip gave [93 frames of alarm](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/README.md?plain=1#L395).

Most of this chapter is like that. The boxes arrive in time, and then something between the box and the decision goes wrong.

## The short answers

| Question | Answer |
|---|---|
| How do I run several models on a live camera without falling behind? | Take the newest frame and drop the rest. Give the slow model its own NPU core and let it answer late. Draw in another thread. [More](#how-do-i-run-several-models-without-falling-behind) |
| Which model may run less often? | A model whose answer nobody crops from. If other models cut their input from its box, test it on footage that moves like yours. [More](#which-model-may-run-less-often) |
| Why does my alert flicker? | You compare a noisy number with a single line, frame by frame. Smooth the number, use two lines, and count seconds. [More](#why-does-my-alert-flicker) |
| Can I get distance or 3D from a camera? | Which pixel is nearer: yes. Meters: only roughly from a depth network, and much better from a known floor or known rails. Tracking the camera from it: no. [More](#can-i-get-distance-or-3d-from-a-camera) |
| How do I draw at 30 FPS? | Draw less, on the GPU, away from the model loop. If the page runs in Firefox on the board, start it outside its snap. [More](#how-do-i-draw-at-30-fps) |
| Is this fast enough to steer a robot? | The seeing part, for many jobs: 25 ms from frame to results with nine models, two of which don't run on every frame. I haven't driven an arm or a vehicle from this board, so I can't promise the rest. [More](#is-this-fast-enough-to-steer-a-robot) |

### How to read the numbers here

Everything ran on the Dragonwing IQ-9075 EVK with Ubuntu 24.04. Sizes are width x height. A number in the text belongs to an app in this table, so its conditions are here. Each number links to its log.

| App | Models, input, precision | Runtime | What it looked at |
|---|---|---|---|
| Gaze | face_det_lite 640x480, facemap_3dmm 128x128, EyeGaze 160x96 twice, all float | QAIRT 2.46, LiteRT version not logged, default mode, CPU pinned for the still picture and not logged for the clips | recorded files, the desk clip at 1080p |
| Exploded face | nine models: [six float files and an 8-bit one from AI Hub](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/models/SOURCES.md?plain=1#L3-L22), two from Google. The slowest is Depth Anything V2-S, float, 518x518 | [QAIRT 2.46.0, LiteRT 2.5.0, mode `"1"`](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/npu-models.json#L3-L6), CPU pinned | a recorded clip in place of the camera, 720x720. No monitor |
| V-JEPA panels | ViT-B 512x384 and ViT-L 256x256 on 8 frames, float | [QAIRT 2.46, LiteRT 2.1.6](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/README.md?plain=1#L124), mode `"1"`, CPU pinned | a file, and a Logitech MX Brio webcam. No monitor |
| Near-miss floor | YOLOX-s, [960x544](https://github.com/SamuelAlexander/dragonwing-near-miss-twin/blob/809bff587f57b06a15ffed724060e18161e3e159/scripts/export_aihub.py#L29), w8a8 | IMSDK 2.1 container, mode `"1"` | four 1080p files at 30 FPS, rendered scenes. Drawn off screen |
| Missing part | DINOv2-S, 448x448, float | [QAIRT 2.46](https://github.com/SamuelAlexander/dragonwing-tap-the-gap/blob/5c697c85dd7369b7cb84247667535043acffaed4/README.md?plain=1#L100), LiteRT 2.5.0, [mode `"1"`, CPU not pinned](https://github.com/SamuelAlexander/dragonwing-tap-the-gap/blob/5c697c85dd7369b7cb84247667535043acffaed4/results/claims.tsv#L13) | AI-generated clips |
| Train countdown | YOLOX 640x640, w8a8, three looks per frame | IMSDK 2.1 container, mode `"1"` | files, and an MX Brio indoors |
| Fare gate | YOLOX-s for heads, 640x640, w8a8 | IMSDK 2.1 container, default mode | rendered files, and real overhead recordings |
| People, luggage | YOLOX 640x640, w8a8 | IMSDK 2.1 container, default mode | files, and an MX Brio |
| Crowd | DM-Count 960x544, w8a8 | IMSDK 2.1 container, default mode, CPU pinned for the file and not for the camera | a file, and an MX Brio |
| Falls | RTMDet-m 640x640 and HRNet 192x256, w8a8 | IMSDK 2.1 container, default mode, CPU pinned | files |
| Smoke and fire | YOLOX-s 640x640, w8a8 | IMSDK 2.1 container, default mode | files |
| Depth networks | Depth Anything V2-S 518x392, YOLO26n-depth and YOLO26m-depth 768x576, float and w8a8 | [QAIRT 2.46, LiteRT 2.1.6](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/README.md?plain=1#L157-L158), default mode | a clip of an empty room, 24 indoor pictures with measured depth, a street clip |

The IMSDK 2.1 container brings [QAIRT 2.50](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/README.md?plain=1#L326).

Three labels to know. **Measured, not published yet** means it's my own run on this board and the log isn't public. **Read, not measured** means it comes from somebody's page. **Rendered** and **AI-generated** mean the people and things in the footage aren't real.

Clocks, performance modes and the two NPU cores are explained in [How fast is it](03-how-fast.md). Camera nodes and MJPG are in [First day with the board](01-first-day.md).

## How do I run several models without falling behind?

A queue that grows is the usual reason a live demo runs two seconds late. The models can be fast enough on average and the picture still gets older every minute.

These are the four habits that worked for me.

```mermaid
flowchart TD
    C[camera, 30 pictures a second] --> S[slot for a single picture:<br/>a new picture replaces the old]
    S --> F[fast models, every frame<br/>NPU core 0]
    S --> D[slow model, whenever it is free<br/>NPU core 1]
    D -->|last answer, a few frames old| O[move it along<br/>with optical flow]
    F --> R[result of this frame]
    O --> R
    R --> T[rule: smooth, two lines, a clock]
    R --> P[draw in its own thread,<br/>newest result only]
```

**1. The newest frame wins.** For a camera, keep a slot for a single picture and overwrite it. For a file, keep every frame, or your test results depend on speed. The core of [my camera loop](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/scripts/live.py#L181-L231):

```python
with self.new:                       # camera thread: overwrite, never queue
    self.f, self.i, self.t = f, self.i + 1, t
    self.new.notify_all()
```

```python
with self.new:                       # model thread: wait for a picture it hasn't seen
    while self.i == last:
        self.new.wait()
    f, i, t = self.f, self.i, self.t
```

In a GStreamer pipeline the same idea is [a leaky queue](https://github.com/SamuelAlexander/dragonwing-train-countdown/blob/3e951bc31cd67b64c705534c741d69ff08fabfa1/app/source.py#L51) right after the camera: `queue leaky=downstream max-size-buffers=1`.

**2. The slow model gets its own core and answers late.** Depth Anything takes [65 ms](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/live-npu.json#L19) in my face app, twice the time a 30 FPS camera leaves. It sits alone on core 1 and gives [10 depth maps a second](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/live-npu.json#L16). The other eight models run on core 0, most of them on every frame, and the app still hands out [30 results a second](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/live-npu.json#L7). That's the clip's own rate, with a recorded clip in place of the camera.

The V-JEPA app goes further. A surprise window takes [499 ms](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/board-rerun-2026-12-24/camera.json#L15) on core 1, and the encoder on core 0 hardly notices: [61 ms a frame without it, 62 with it](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/board-rerun-2026-12-24/README.md?plain=1#L10-L13).

**3. Move the late answer along.** Depth from 100 ms ago lies beside a head that has moved. [Optical flow](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/scripts/live.py#L51-L56) between the two pictures tells you where every pixel went, so you can shift the old map before you use it. I tested this with depth that was 1.5 seconds old, on a recorded clip of a face:

| How the old depth map was used | Share of the person lost, median | 90% of frames within |
|---|---|---|
| As it was | [3.6%](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/old-depth.txt#L6-L7) | 9.2% |
| Moved with the face only | [5.0%](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/old-depth.txt#L8) | 31.1% |
| Moved with optical flow | [0.7%](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/old-depth.txt#L9) | 2.3% |

Moving it with the face was worse than doing nothing, because hands and shoulders don't follow the face. The log doesn't name the machine it ran on, so take the shares from it and not a time.

**4. Read and encode while you draw.** The V-JEPA app needs 129 ms to encode and draw a frame. The two overlap in two threads, so a new picture comes out [every 82 ms](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/board-rerun-2026-12-24/camera.json#L10-L13).

| V-JEPA panels, CPU pinned, writing a video, no monitor | FPS |
|---|---|
| Three panels, 1080p file | [14.4](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/board-rerun-2026-12-24/README.md?plain=1#L10) |
| Three panels, MX Brio webcam | [13.2](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/board-rerun-2026-12-24/README.md?plain=1#L11) |
| Four panels, 1080p file | [12.5 to 12.7](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/board-rerun-2026-12-24/README.md?plain=1#L12-L13) |
| Four panels, MX Brio webcam | [12.2](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/board-rerun-2026-12-24/README.md?plain=1#L14) |

These are the numbers after I made the drawing lighter. The clips on that project's page still show about 10 FPS in their status bar.

## Which model may run less often?

Ask what happens to its answer.

| The model gives you | Run it less often? | Why |
|---|---|---|
| A label or a map for looking at (depth, segmentation, a score) | Yes, and carry the answer along | It gets a little old. Nothing else breaks |
| A box that other models crop from | Only if the subject moves slowly | An old box cuts a wrong picture for every model after it |
| Positions for a tracker or a timer | No | The tracker needs every frame to know who is who |

My gaze app is the middle row. A face detector finds the head, and landmarks and gaze are cut from its box. I ran the detector less often and compared the gaze with the every-frame answer, on two files:

![Bar chart of the gaze error added by running the face detector less often. Every 3rd frame adds 1.93 degrees for a person at a desk and 8.03 for a handheld close-up. Every 10th frame adds 3.76 and 12.9](https://raw.githubusercontent.com/SamuelAlexander/dragonwing-gaze-attention/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/images/chart-scheduling.png)

*Same code, same board. At a desk, every 3rd frame is a fair trade. On a moving face it ruins the answer.*

| Face detector runs | Speedup, desk | Gaze error added, desk | Gaze error added, moving close-up |
|---|---|---|---|
| Every 2nd frame | [1.27x](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/results/sched_cost.csv#L8) | 1.31 deg | [5.24 deg](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/results/sched_cost_closeup.csv#L8) |
| Every 3rd frame | [1.40x](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/results/sched_cost.csv#L9) | 1.93 deg | [8.03 deg](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/results/sched_cost_closeup.csv#L9) |
| Every 10th frame | [1.62x](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/results/sched_cost.csv#L11) | 3.76 deg | [12.90 deg](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/results/sched_cost_closeup.csv#L11) |

I first measured this only on the moving close-up and [decided the detector had to run on every frame](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/README.md?plain=1#L361). For a person at a desk that was wrong. **Measure on footage that moves like your scene.**

There's a way round it. In the face app the detector runs [on every third frame](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/scripts/live.py#L24), and in between [the landmarks themselves move the box](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/scripts/live.py#L103). I haven't measured what that costs in accuracy.

For the top row: running segmentation on every 5th frame took another app of mine from 8.9 to 19.3 FPS on a recorded clip, and it still found every class (measured, not published yet). Tracking ran on every frame.

Sometimes the rule needs far fewer frames than the camera sends. The train countdown looks at 15 frames a second and makes [three forecasts a second](https://github.com/SamuelAlexander/dragonwing-train-countdown/blob/3e951bc31cd67b64c705534c741d69ff08fabfa1/README.md?plain=1#L246). The fare gate is happy with [12 frames a second](https://github.com/SamuelAlexander/dragonwing-fare-gate/blob/a1779566c87ea5404fbcdf227331df6bd8995dc4/README.md?plain=1#L125), and on a looped file the board managed 212.

## Small errors grow in a chain

I checked the gaze models against the CPU with identical input. Each of them passed:

| Model | CPU against NPU |
|---|---|
| Face box | [0.4 px](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/README.md?plain=1#L444-L446) |
| Head pose | 0.011 deg |
| Gaze | 0.028 deg |

Then I ran the whole chain on a picture. The two gaze directions ended up [about 5 degrees apart](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/README.md?plain=1#L448).

Nothing was broken. The 0.4 pixel gave a slightly different face crop. That moved the landmarks, the landmarks moved the eye crop, and the gaze model reads where the iris sits in that crop.

**Gotcha: that's a single picture, and an old build.** I measured the 5 degrees in August, when the app still mixed head pose into the gaze. I took that out in November and have no record of measuring it again. Read it as "degrees, not hundredths".

What saved the app was the smoothing before the rule. Over the 133-second clip, the CPU raised the alarm on [1581 frames and the NPU on 1550](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/README.md?plain=1#L450). They caught the same lapses and differ by about a second at the edges.

So check three things, in this order: each model alone, the chain, and the decision. The first is in [It runs, but the answers are wrong](04-right-answers.md). Only the last tells you if your app works.

## Why does my alert flicker?

Because a noisy number crosses a line many times. There are four fixes, and most of my apps needed at least three of them.

**Smooth the number, not the alert.** My gaze model is off by [14.67 degrees](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/README.md?plain=1#L428) on average, so a single frame means little. The app averages the direction first, with [35% of the new value](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/scripts/attention.py#L298-L299) and 65% of the old, and compares after that. Smoothing costs delay. A [One Euro filter](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/smoothing-sample-gaze.json#L190-L194), which smooths less when things move fast, took the frame-to-frame shake of a gaze ray from 2.0 to 0.84 degrees and lagged a quarter of a frame behind a fast move (from a recorded clip, worked out off the board).

**Use two lines.** Leaving is easy, coming back is harder. The gaze app raises suspicion [at 20 degrees and forgives at 15](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/README.md?plain=1#L108). This also helps with detections: a bag needs [25% confidence to appear and 12% to stay](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/README.md?plain=1#L131).

**Ask for several good frames before you clear.** That's what fixed the sleeper at the desk. A single frame back inside the cone used to reset the timer. Now it takes [three in a row](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/scripts/attention.py#L289-L292).

**Count seconds on the right clock.** For a camera that's the wall clock. For a file it's [the time inside the file](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/README.md?plain=1#L397). With the wall clock a file gives a different answer on a faster machine, and you'll think the model changed.

![A timeline of 40 seconds. A flash of flame at 8 seconds makes the rule suspicious and ends dismissed. Ten seconds of fire from 21 seconds fill the 3-second window and raise the alert, which clears at 41 seconds](https://raw.githubusercontent.com/SamuelAlexander/dragonwing-smoke-fire/623afdf2a6cb5068922d4e99b27cec9187f0accf/images/timeline-flicker.png)

*The smoke app on a test clip I put together, with the board's detections. A second of flame isn't enough. The alert needs fire in [70% of the frames over 3 seconds](https://github.com/SamuelAlexander/dragonwing-smoke-fire/blob/623afdf2a6cb5068922d4e99b27cec9187f0accf/README.md?plain=1#L43), with smoke beside it as here. Fire alone has to last 8.*

These are the settings I ended up with. I tuned them on my own footage, so use them as a start:

| App | Raise when | Clear when |
|---|---|---|
| Attention | off target for [0.3 s, then 2 s more](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/scripts/attention.py#L298-L299) | 3 frames back inside a tighter cone |
| People in a zone | [median over 0.5 s](https://github.com/SamuelAlexander/dragonwing-people-analytics/blob/cf93055785104d68ccd1fe421b4f47e8d721cdd3/README.md?plain=1#L111) | a stay [survives 1.5 s](https://github.com/SamuelAlexander/dragonwing-people-analytics/blob/cf93055785104d68ccd1fe421b4f47e8d721cdd3/README.md?plain=1#L88) without a detection |
| Person over a line | feet past it for [0.1 s](https://github.com/SamuelAlexander/dragonwing-people-analytics/blob/cf93055785104d68ccd1fe421b4f47e8d721cdd3/README.md?plain=1#L112) | counted once |
| Crowd too dense | [over the limit for 3 s](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/configs/mot20-02.yaml#L10-L23), smoothed over 1 s | [under 85% of the limit](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/README.md?plain=1#L94) and no longer rising fast |
| Fall | down fast, and [down for 2.5 s](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/README.md?plain=1#L114) | [upright for 2 s](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/README.md?plain=1#L116) |
| Fire with smoke | 70% of the frames in 3 s | [10 s with nothing](https://github.com/SamuelAlexander/dragonwing-smoke-fire/blob/623afdf2a6cb5068922d4e99b27cec9187f0accf/scripts/fire_rules.py#L41) |
| Truck meets person | [risk of 70% for 0.2 s](https://github.com/SamuelAlexander/dragonwing-near-miss-twin/blob/809bff587f57b06a15ffed724060e18161e3e159/README.md?plain=1#L62) | [risk under 42%](https://github.com/SamuelAlexander/dragonwing-near-miss-twin/blob/809bff587f57b06a15ffed724060e18161e3e159/app/live.py#L29) for 1 s |
| Missing part | [about a second](https://github.com/SamuelAlexander/dragonwing-tap-the-gap/blob/5c697c85dd7369b7cb84247667535043acffaed4/README.md?plain=1#L46) | [three looks in a row](https://github.com/SamuelAlexander/dragonwing-tap-the-gap/blob/5c697c85dd7369b7cb84247667535043acffaed4/README.md?plain=1#L52) show the part |

The 0.1 seconds for the line cut false crossings [from 11 to 2](https://github.com/SamuelAlexander/dragonwing-people-analytics/blob/cf93055785104d68ccd1fe421b4f47e8d721cdd3/README.md?plain=1#L112) on a public benchmark, and lost a true crossing.

**Gotcha: seconds, not frames.** The fare gate counts [in frames at 12 a second](https://github.com/SamuelAlexander/dragonwing-fare-gate/blob/a1779566c87ea5404fbcdf227331df6bd8995dc4/README.md?plain=1#L173), and the missing-part app [in frames at 24](https://github.com/SamuelAlexander/dragonwing-tap-the-gap/blob/5c697c85dd7369b7cb84247667535043acffaed4/README.md?plain=1#L138). Feed them a 30 FPS camera and every wait gets shorter. I'd write them in seconds today.

**Gotcha: a track ID is not a person.** Any timer tied to an ID starts again when the tracker changes it. In a waiting room, [18 IDs entered the zone 42 times](https://github.com/SamuelAlexander/dragonwing-people-analytics/blob/cf93055785104d68ccd1fe421b4f47e8d721cdd3/README.md?plain=1#L416) for the 3 or 4 people who sat there.

![Two close-ups of a waiting area less than half a second apart. The timer of the same seated person reads 0:16 and then 0:00](https://raw.githubusercontent.com/SamuelAlexander/dragonwing-people-analytics/cf93055785104d68ccd1fe421b4f47e8d721cdd3/images/timer-reset.jpg)

*Same person, same seat, new ID. The head count was right and the timer was useless.*

Count the people in the zone, which needs no ID. Or tie the timer to the place: the luggage app follows [where the bag rests](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/README.md?plain=1#L131), and the fall app [watches the bed](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/README.md?plain=1#L125).

## Calibrate for every person

About a third of my gaze error was a fixed offset that belongs to the person. Subtracting it took the average on a public dataset [from 14.67 to 10.20 degrees](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/README.md?plain=1#L428-L429). But the offset ran [from 3.38 to 18.31 degrees](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/results/mpiigaze_eval_calibration.csv#L1-L16) between people, and what the correction gained ran from 3% to 63%. A correction made for somebody else won't do.

It takes three seconds: look at the target, press a key. Two things I learned:

- **Wait for a key, don't count down.** With a countdown you race the clock, and you may calibrate on the wrong spot without noticing.
- **Print how much the person moved.** A steady look gives [about 1.4 degrees](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/README.md?plain=1#L371) of spread. Above 15, do it again.

Ten degrees still tells you only whether somebody looks at the screen, and not at which button.

## Set up the camera before the rule

Several of my rules failed for reasons that had nothing to do with the model.

**Is the camera really fixed?** A public crowd clip looked still to me. It tilts [by 213 pixels](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/README.md?plain=1#L253), 20% of the picture height, in its first seconds. My zones sat on the wrong floor, and two "filling fast" alerts were the camera moving. [This script](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/scripts/camera_motion.py#L2) matches a frame per second against a reference and prints the shift. Run it before you draw anything.

**What point does the zone test?** A person detector gives you feet, at the bottom of the box. A head detector or a density map gives you heads. A zone drawn on the floor is wrong for heads, because they appear [well above the feet](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/README.md?plain=1#L254) in the picture. So draw it where that point appears.

**Who else is in the zone?** With the staff behind a café counter inside the zone, my count was on average [3.9 people](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/README.md?plain=1#L255) too high. After I moved the edge it was 0.6.

**Can the camera see the feet?** The bottom of the box is only the feet if nothing hides them.

- With a counting line across a shop's threshold, the door frame hid the feet: [2 in and 0 out](https://github.com/SamuelAlexander/dragonwing-people-analytics/blob/cf93055785104d68ccd1fe421b4f47e8d721cdd3/README.md?plain=1#L422) where 4 came in and 1 left. On the pavement the count was exact.
- Hide 0.2 m of somebody's legs behind a rack beam, and a camera 3 m up puts them [2 m too far away](https://github.com/SamuelAlexander/dragonwing-near-miss-twin/blob/809bff587f57b06a15ffed724060e18161e3e159/README.md?plain=1#L52) at a distance of 28 m. That follows from the geometry; I worked it out.
- Desks and seats do the same. Start the zone [below whatever hides the legs](https://github.com/SamuelAlexander/dragonwing-people-analytics/blob/cf93055785104d68ccd1fe421b4f47e8d721cdd3/README.md?plain=1#L207).

**Does the angle fit the model?** My fare gate finds heads from behind and above. On 100 real recordings from straight above it [failed](https://github.com/SamuelAlexander/dragonwing-fare-gate/blob/a1779566c87ea5404fbcdf227331df6bd8995dc4/README.md?plain=1#L199): 300 of 989 close pairs right. Falls that point at the camera [look like somebody standing](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/README.md?plain=1#L372).

## How often is the decision right?

Fast is no use if the rule is wrong, so here is what these rules did, mostly on footage they weren't tuned on.

| Rule | Footage | Result | Where it fails |
|---|---|---|---|
| Train countdown, number within 2 s of the truth | 4 real trains, camera above the track, 5 s before arrival | [2 of 4](https://github.com/SamuelAlexander/dragonwing-train-countdown/blob/3e951bc31cd67b64c705534c741d69ff08fabfa1/README.md?plain=1#L39) | No number yet for the other two. In an earlier test with mixed angles, 10 s ahead, it was [1 of 10](https://github.com/SamuelAlexander/dragonwing-train-countdown/blob/3e951bc31cd67b64c705534c741d69ff08fabfa1/README.md?plain=1#L49) |
| Train countdown, train that speeds up | Rendered | [2.9 s too high](https://github.com/SamuelAlexander/dragonwing-train-countdown/blob/3e951bc31cd67b64c705534c741d69ff08fabfa1/README.md?plain=1#L79) | It assumes a steady speed, and it errs on the dangerous side |
| Fare gate, two people on a ticket, 0.5 m apart | Rendered people | [52 of 54 caught](https://github.com/SamuelAlexander/dragonwing-fare-gate/blob/a1779566c87ea5404fbcdf227331df6bd8995dc4/README.md?plain=1#L187), 0 false in [50 normal passes](https://github.com/SamuelAlexander/dragonwing-fare-gate/blob/a1779566c87ea5404fbcdf227331df6bd8995dc4/README.md?plain=1#L189) | Closer than [0.4 m](https://github.com/SamuelAlexander/dragonwing-fare-gate/blob/a1779566c87ea5404fbcdf227331df6bd8995dc4/README.md?plain=1#L209), and [long loose hair](https://github.com/SamuelAlexander/dragonwing-fare-gate/blob/a1779566c87ea5404fbcdf227331df6bd8995dc4/README.md?plain=1#L228): 14 of 17 |
| Fare gate, straight from above | Real people | [300 of 989](https://github.com/SamuelAlexander/dragonwing-fare-gate/blob/a1779566c87ea5404fbcdf227331df6bd8995dc4/README.md?plain=1#L199) close pairs | The head model doesn't know that view |
| Forklift near miss | Rendered, three cameras, 15 minutes | [15 of 20 caught, 8 false](https://github.com/SamuelAlexander/dragonwing-near-miss-twin/blob/809bff587f57b06a15ffed724060e18161e3e159/README.md?plain=1#L212). Not a pass by my own mark: that's 32 false alarms an hour, and I wanted under 30 | Passes at 1.18 to 1.45 m, just inside my 1.5 m limit. A hall without racks, so it says nothing about blind corners. [Three of the 15 warnings](https://github.com/SamuelAlexander/dragonwing-near-miss-twin/blob/809bff587f57b06a15ffed724060e18161e3e159/README.md?plain=1#L219) came a second or less ahead, too late to stop a truck |
| Smoke and fire | 16 clips without fire or smoke | [2 false](https://github.com/SamuelAlexander/dragonwing-smoke-fire/blob/623afdf2a6cb5068922d4e99b27cec9187f0accf/README.md?plain=1#L292), down from [5](https://github.com/SamuelAlexander/dragonwing-smoke-fire/blob/623afdf2a6cb5068922d4e99b27cec9187f0accf/README.md?plain=1#L288) | Steam. The longer wait also lost [1 of 13 real fire and smoke clips](https://github.com/SamuelAlexander/dragonwing-smoke-fire/blob/623afdf2a6cb5068922d4e99b27cec9187f0accf/README.md?plain=1#L292). I picked the final times on the same clips |
| Fall | 25 falls of 5 people | [22 caught](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/README.md?plain=1#L3) | [Kneeling](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/README.md?plain=1#L338) gave the 2 false alerts |

None of these is a safety device.

## Can I get distance or 3D from a camera?

### From a depth network

It ranks pixels well: this is nearer than that. For a cutout, a visual effect or "something came close", that's enough. These things will catch you:

- **Two families, opposite directions.** In Depth Anything V2 a bigger number is nearer. In V3 [a bigger number is farther](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/README.md?plain=1#L132). Get it wrong and the room is inside out, and it looks almost plausible.
- **Meters are rough.** YOLO26n-depth gives meters. Against real measurements indoors, its w8a8 version put [61% of the pixels](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/README.md?plain=1#L143) within 25% of the truth. The average error is 23.5%, about 50 cm at 2 m.
- **8-bit files have a ceiling, and they flicker.** On a street scene that same model said 13.09 m for almost the whole picture. With a fixed camera and an empty room, the maps still change from frame to frame, up to 3.7 times as much in 8 bits as in float. The tables are in [Ceilings and flicker in depth maps](04-right-answers.md#ceilings-and-flicker-in-depth-maps).

How long each model takes is in [Will my model run on the NPU?](02-will-my-model-run.md)

**This is why it can't track your camera.** Each frame is guessed on its own. In my test with a phone clip, two depth maps 1/15 of a second apart disagreed by 9 to 24%. The tracker turned that into a step of 15.7 cm that never happened. The same tracker recovered a known position to under 0.3 mm when both depth maps agreed (measured on a computer and not on the board, not published yet). Tuning the tracker won't help. Use a depth sensor.

### From something you know

If you know the geometry, plain boxes are better than a depth network.

- **A floor.** A calibrated camera turns the bottom of a box into a spot on the floor. With three cameras in a rendered hall, the median error for people was [0.25](https://github.com/SamuelAlexander/dragonwing-near-miss-twin/blob/809bff587f57b06a15ffed724060e18161e3e159/results/final/alerts.json#L208), [0.40](https://github.com/SamuelAlexander/dragonwing-near-miss-twin/blob/809bff587f57b06a15ffed724060e18161e3e159/results/final/alerts.json#L152) and [0.43 m](https://github.com/SamuelAlexander/dragonwing-near-miss-twin/blob/809bff587f57b06a15ffed724060e18161e3e159/results/final/alerts.json#L180) in three scenes. My app ignores boxes [beyond 30 m](https://github.com/SamuelAlexander/dragonwing-near-miss-twin/blob/809bff587f57b06a15ffed724060e18161e3e159/README.md?plain=1#L286).
- **Rails.** Their gauge is known, so they are a ruler lying in the picture. On rendered clips with exactly marked rails the distance was [at most 1.12% off](https://github.com/SamuelAlexander/dragonwing-train-countdown/blob/3e951bc31cd67b64c705534c741d69ff08fabfa1/README.md?plain=1#L192). Rails you click by hand will do worse.

**Gotcha: 8 bits and far away.** If the box arithmetic runs in 8 bits, an edge can only land on [steps of 7.5 pixels](https://github.com/SamuelAlexander/dragonwing-near-miss-twin/blob/809bff587f57b06a15ffed724060e18161e3e159/README.md?plain=1#L150) at 1080p. For a person far down an aisle, a single step is [almost a meter](https://github.com/SamuelAlexander/dragonwing-near-miss-twin/blob/809bff587f57b06a15ffed724060e18161e3e159/README.md?plain=1#L154) on the floor. Leave the last bit of arithmetic to the CPU.

## Several cameras, the same floor

![A rendered warehouse. Camera 3 draws a box around a worker, and the bottom of the box marks where the feet touch the floor. On a plain floor, cameras 1 and 3 each draw an ellipse for where the worker may be, and the overlap is a small circle](https://raw.githubusercontent.com/SamuelAlexander/dragonwing-near-miss-twin/809bff587f57b06a15ffed724060e18161e3e159/images/floor.gif)

*Each camera knows the direction well and the distance badly. Two of them from different sides fix that. The scene is rendered, the boxes are the board's. Scene: [PhysicalAI-SmartSpaces](https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces) by NVIDIA, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), cropped and drawn on.*

This is what made four cameras work as a single floor:

- **Give every guess an uncertainty.** A box from a camera is [a long thin ellipse](https://github.com/SamuelAlexander/dragonwing-near-miss-twin/blob/809bff587f57b06a15ffed724060e18161e3e159/README.md?plain=1#L54) on the floor. Where two cross, you know the spot.
- **A person takes at most one box from each camera** [in each step](https://github.com/SamuelAlexander/dragonwing-near-miss-twin/blob/809bff587f57b06a15ffed724060e18161e3e159/src/twin/tracker.py#L3-L4). Otherwise three cameras make three people.
- **Keep both readings, feet seen and feet hidden,** and let the track choose the one that fits where the person just was.
- **Don't wait forever for a late camera.** A step waits [0.12 s at most](https://github.com/SamuelAlexander/dragonwing-near-miss-twin/blob/809bff587f57b06a15ffed724060e18161e3e159/app/live.py#L22), then goes on without it and counts the miss.
- **Two detector processes, one per NPU core,** two cameras each. All four files kept 30 FPS, with [no picture dropped in six runs](https://github.com/SamuelAlexander/dragonwing-near-miss-twin/blob/809bff587f57b06a15ffed724060e18161e3e159/README.md?plain=1#L263) of 40 seconds.

Every camera has to be calibrated, and the map has to follow when somebody moves a rack. I ran this with files that share a frame number. Real cameras drift against each other, and I haven't tried that.

## How do I draw at 30 FPS?

Check it first: run your app with drawing off. My crowd app does [47.8 FPS](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/README.md?plain=1#L340) without a picture, and 7.0 with a Python overlay written to a 1080p video. From the webcam at 720p it [kept up with the camera](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/results/board-webcam/README.md?plain=1#L12-L22) without drawing, and fell behind at 14.5 FPS with it. More of these are in [How fast is it](03-how-fast.md#your-drawing-code-is-a-suspect).

Then, roughly in the order of effort:

1. **Touch only the pixels you change.** The luggage app draws on a transparent layer and [clears only what it drew last time](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/README.md?plain=1#L135). That's about 4 ms on a 1080p frame, and the GPU does the blending.
2. **Draw smaller.** The fall app's view was drawn at 1080p first and held the app [to 20.6 FPS](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/results/bench/README.md?plain=1#L97-L98). At 960x540 it runs at [50.4](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/results/bench/README.md?plain=1#L37).
3. **Draw things that don't change only once.** Shading the bed zone once per color, and not on every frame, took the fall app's drawing [from 25.81 to 2.67 ms](03-how-fast.md#your-drawing-code-is-a-suspect), and the pixels are the same.
4. **Cut masks to their box.** `overlay[mask] = color` walks the whole picture for every object. With 19 objects at 1080p, mask drawing and counting took 111 ms. Limited to each object's box, still in NumPy, it took 10.4 ms. A compiled loop in Mojo took 2.4 ms (measured, not published yet).
5. **Use the GPU for 3D.** The near-miss floor and its four camera pictures take [20.7 ms](https://github.com/SamuelAlexander/dragonwing-near-miss-twin/blob/809bff587f57b06a15ffed724060e18161e3e159/results/gate3_final/speed.json#L25-L26) with OpenGL at 1920x1080, off screen, on the board as it boots.
6. **Write the video in another thread,** or not at all.

### Drawing in a web page on the board

**Gotcha: Firefox in its snap draws on the CPU.** Everything works, just slowly. The same binary started outside the snap finds the GPU:

```bash
mkdir -p ~/ff-profile
/snap/firefox/current/usr/lib/firefox/firefox --no-remote --profile ~/ff-profile
```

On a three.js page that made 320 pictures a second out of 33 (measured, not published yet, on a virtual screen). My face app has [a script](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/scripts/board_page.py#L5) that starts it this way.

**Gotcha: large messages wait for the page.** I first sent each result through a WebSocket, picture and all. In Firefox both the WebSocket and `createImageBitmap` [go through the page's own thread](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/web/js/feed.js#L1), even from a worker, so they waited for the drawing. With a `fetch` per result in a worker, `ImageDecoder` for the JPEG and flat arrays, the page went from 28 to about 60 pictures a second (measured, not published yet).

A `fetch` has another advantage. The page asks for the next result when it's ready, so [nothing queues up](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/scripts/live.py#L269-L270).

A WebSocket is fine for small messages. In another app I send 33 body points first and the picture after them. The points are 10 ms old when they arrive. When they waited for the picture, it was 24 ms (measured, not published yet).

## From frame to result to picture

This is what I have in milliseconds. Look at where each clock starts and stops.

| App | From | To | Median | Slow end | Camera, monitor |
|---|---|---|---|---|---|
| Exploded face, nine models (depth and the face detector skip frames) | JPEG of the frame is there | results ready | [24.9 ms](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/live-npu.json#L12-L14) | 29.0 ms (95%) | clip as camera, no monitor |
| The same, drawn by the board | JPEG of the frame is there | drawing finished on the GPU | [158 ms](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/live-npu-page.json#L16-L19) | 199.7 ms (95%) | clip as camera, virtual screen |
| Train countdown, three looks per frame | picture taken by the webcam | result in Python | [24 ms](https://github.com/SamuelAlexander/dragonwing-train-countdown/blob/3e951bc31cd67b64c705534c741d69ff08fabfa1/results/app/camera.txt#L14) | 234 ms (worst of 261) | MX Brio at 1080p, 14.6 FPS ([I asked for 15](https://github.com/SamuelAlexander/dragonwing-train-countdown/blob/3e951bc31cd67b64c705534c741d69ff08fabfa1/README.md?plain=1#L246)), CPU not pinned, page not open. No train in view |
| Near-miss floor, four cameras | boxes of the last camera | finished picture | [28.5 ms](https://github.com/SamuelAlexander/dragonwing-near-miss-twin/blob/809bff587f57b06a15ffed724060e18161e3e159/results/gate3_final/speed.json#L31-L38), CPU pinned [22.0](https://github.com/SamuelAlexander/dragonwing-near-miss-twin/blob/809bff587f57b06a15ffed724060e18161e3e159/results/gate3_final/speed.json#L82-L88) | 33.3 and 28.2 ms (90%) | rendered files, off screen |
| Missing part, two places | picture in memory | answer | [138 ms](https://github.com/SamuelAlexander/dragonwing-tap-the-gap/blob/5c697c85dd7369b7cb84247667535043acffaed4/results/gap/ai/log.json#L39-L42) (mean) | 140.9 ms (90%) | AI-generated file, CPU not pinned |
| Gaze, four inferences | picture in memory | gaze | [25.0 ms](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/results/bench_log.csv#L16) | 26.3 ms (worst of 25) | a still picture, CPU pinned |

**The models are the small part.** In the exploded face, the results are ready after 25 ms and the picture after 158. The time in between, from [the page's own log](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/live-npu-page.json#L51-L61): the result reaches the page at 95 ms, its JPEG is decoded at 102, the page has it at 122, and the GPU is done at 158. That was a slow pass, where the page waits for the GPU after every step. In normal running it draws [57 pictures a second](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/live-npu-page.json#L10).

**A small median can hide a bad moment.** The train app's 24 ms has a worst case of 234. If something moves because of your result, plan for the second number.

**FPS and delay are different things.** The V-JEPA app shows a new picture every 82 ms, but each of them took 129.

About the gaze app's 38 FPS: that's [the headline](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/README.md?plain=1#L3) for 1080p video, and I measured it without writing a video file (that note isn't public). The still picture above gives 40.0. The log of the detector test has [34.2](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/results/sched_cost.csv#L7) for the same work on a long clip. An older run in that file, on the first 1200 frames, has [26.5](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/results/sched_cost.csv#L2), and I didn't note why it was slower. I'd plan with the lowest.

I've never measured from a real event to light on a monitor. The camera's own delay and the monitor's come on top of every row here.

## Is this fast enough to steer a robot?

**I haven't driven a robot arm or a vehicle from this board.** What I have is perception that is fast enough to feed a controller.

| Chain | Time | Conditions |
|---|---|---|
| Hand gestures: palm, 21 hand points, gesture | 3.05 ms | w8a8, NPU, no camera. My notes don't give the mode or the clock. Measured, not published yet |
| Body tracking: two pose models on two cores, picture to 33 points | 7.8 ms, 99% within 9.4 ms | 1280x720 clip from memory, mode `"1"`, CPU pinned, 200 frames. RTMW-m is float, and my notes don't give the precision of the other model (MediaPipe pose lite). Measured, not published yet |
| Nine face models | [24.9 ms](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/live-npu.json#L12-L14) | clip as camera, 720x720 |
| Four cameras, boxes to a floor with predictions | [5.0 ms](https://github.com/SamuelAlexander/dragonwing-near-miss-twin/blob/809bff587f57b06a15ffed724060e18161e3e159/results/gate3_final/speed.json#L19-L20), CPU pinned [2.9](https://github.com/SamuelAlexander/dragonwing-near-miss-twin/blob/809bff587f57b06a15ffed724060e18161e3e159/results/gate3_final/speed.json#L70) | after the detector, rendered files |

The hand chain was made for a project that runs on another board today, so don't count it as a robot on the IQ-9075.

To judge your own case, turn the delay into distance. Something that moves at 1 m/s gets 25 mm further in 25 ms, and 234 mm in 234 ms. Add the camera, the controller and the motor, and use the worst case.

Then look at the noise, which was the bigger problem in my apps. A gaze that is 10 degrees off or a depth map that flickers won't steer anything well, however fast it arrives.

And keep the motion safe without the model. An emergency stop, limits and a watchdog belong in the controller, for the moment when no result comes.

### What others have done on this board

I've read these two tutorials on Qualcomm's site and not repeated them. Both are listed in [their tutorial index](https://dragonwingdocs.qualcomm.com/tutorial), opened on 26 Dec 2026.

- **[Pi0.5 on the IQ-9075 NPU](https://dragonwingdocs.qualcomm.com/tutorials/pi05-vla-on-dragonwing-npu)** (29 Jul 2026). A model that takes camera pictures and an instruction and returns arm motion. Read, not measured: 1111 to 1152 ms for a plan of 50 steps, which is 5 s of motion at 10 steps a second. It succeeded in 86 of 100 tries, spread over ten tasks, in a simulator that ran on the same board. No real arm. A second per plan is fine when a plan covers five, and too slow to react to a hand that gets in the way.
- **[TurtleBot3 on Dragonwing](https://dragonwingdocs.qualcomm.com/tutorials/turtlebot3-on-dragonwing)** (26 Jun 2026). A small wheeled robot with a Dragonwing board on top. The page covers the IQ-8 and the IQ-9 board. It maps a room and drives to a goal with ROS 2. Read, not measured: it finds its way with a laser scanner, not with a camera model on the NPU, and the page gives no timings.

So people have driven a robot with a Dragonwing board. It wasn't me, and it wasn't with these camera models.

## What I don't know yet

- The delay from a real event to light on a monitor, for any app here.
- How the exploded face, the near-miss floor, the fare gate, the missing-part, fall and smoke apps behave with a live camera. I have only run them from files.
- Whether several real cameras stay close enough in time for a shared floor.
- How far apart CPU and NPU end up in the gaze chain today. The 5 degrees are from an older build.
- What moving the face box with the landmarks costs, compared with running the detector on every frame.
- Whether the rules hold on real people for the fare gate from behind, and on real trucks at a blind corner.
- What the fast chains do over hours, with a warm board and other work beside them.
- Everything about closing the loop: a real arm or a vehicle, its controller, and the worst case over a long run.
- Mapping a room in 3D from a live camera. I've only tried it on recorded clips, and that isn't published yet.

---

[Contents](../README.md) | Back: [IMSDK in depth](05b-imsdk-in-depth.md) | Next: [Language and vision-language models](07-language-and-vision-models.md)
