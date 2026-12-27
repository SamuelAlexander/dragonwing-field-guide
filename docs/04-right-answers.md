# It runs, but the answers are wrong: quantizing, overflow and zeros

The float train detector loaded and ran. On the CPU it found the train, with 9 scores over 0.3.

On the NPU the same file had [339 scores over 0.3 and no train](https://github.com/SamuelAlexander/dragonwing-train-countdown/blob/3e951bc31cd67b64c705534c741d69ff08fabfa1/results/npu_probe.txt#L1-L2).

A wrong model doesn't warn you. So before I trust an NPU, I make it take the same test as the CPU.

## The short answers

| Question | Answer |
|---|---|
| How do I prove that the NPU answers like the CPU? | Same file, same input, compare the values. Write the pass marks down first. [Script](#how-do-i-prove-that-the-npu-answers-like-the-cpu) |
| Why does the float model give garbage on the NPU and good boxes on the CPU? | Check the QAIRT version first. Two of my wrong files are right on QAIRT 2.50, the same files, without a change. Others stay wrong, and for a single model I traced it to the NPU's 16-bit floats. The 8-bit file is the other way out. [More](#why-does-the-float-model-give-garbage-on-the-npu) |
| Why do my scores stop at 0.50? | The class scores were joined before the sigmoid, and the 8-bit scale of that join ends at 0. Sigmoid of 0 is 0.50. [More](#why-do-my-scores-stop-at-050) |
| Why is the output all zeros? | Look for bytes cast to float inside the graph. The NPU turns every byte except 0 into 1, so a picture comes out black. Or a join got a tiny scale. [More](#why-is-the-output-all-zeros) |
| How do I quantize without losing accuracy? | Calibrate with pictures prepared exactly like the real input, keep box arithmetic out of 8 bits, and score the 8-bit file on the NPU. [More](#how-do-i-quantize-to-8-bits-without-losing-accuracy) |
| Is it my preprocessing? | Often. If the CPU is wrong too, it isn't the NPU. [Checklist](#is-it-my-preprocessing) |

### How to read the numbers here

Every number links to the public file it came from. "Measured, not published yet" means I ran it and the log isn't public. "Read, not measured" means it comes from a document. Unless a line says otherwise: Dragonwing IQ-9075 EVK, Ubuntu 24.04, QAIRT 2.46, a `.tflite` file through the QNN TFLite delegate. Sizes are width x height. LiteRT versions are in [How fast is it](03-how-fast.md#how-to-read-the-numbers-here). "w8a8" means 8-bit weights and 8-bit values between the layers, "w8a16" means 16 bits between the layers. "IMSDK 2.1" means the app ran in Qualcomm's container, which [brings QAIRT 2.50](https://github.com/SamuelAlexander/dragonwing-smoke-fire/blob/623afdf2a6cb5068922d4e99b27cec9187f0accf/results/board_env.log#L21).

For this chapter I also looked inside the model files on a computer. Those runs are marked **file check**. They took place on 26 and 27 Dec 2026, on a CPU, and [the script and its logs](../sources/checks/04/) are in this repo.

## Find the step that breaks it

Don't compare the original model with the finished app. Too much changes in between. Change a single thing at a time, with the same pictures all the way down.

```mermaid
flowchart TD
    A["Original model, computer"] --> B["Float .tflite, CPU"]
    B --> C["Float .tflite, NPU"]
    B --> D["8-bit .tflite, CPU"]
    D --> E["8-bit .tflite, NPU"]
    E --> F["The whole app"]
```

| The answers change between | Look at |
|---|---|
| the original and the float file, both on the CPU | the export and [your preprocessing](#is-it-my-preprocessing) |
| the float file on the CPU and on the NPU | [the QAIRT version, then the 16-bit floats](#why-does-the-float-model-give-garbage-on-the-npu) |
| the float file and the 8-bit file, both on the CPU | [the quantizing](#how-do-i-quantize-to-8-bits-without-losing-accuracy) |
| the 8-bit file on the CPU and on the NPU | often normal: [score it on the NPU](#score-the-8-bit-file-on-the-npu) |
| the model alone and the app | [IMSDK's post-processor](05-imsdk-pipelines.md), or [small errors growing down a chain](06-live-cameras-and-robots.md) |

## How do I prove that the NPU answers like the CPU?

Save the exact tensor your app feeds the model, 20 to 50 times, from real pictures. Then run this on the board:

```python
"""Does the NPU answer like the CPU? python3 compare.py MODEL.tflite INPUT.npy [INPUT.npy ...]
Each .npy is the exact input tensor your app feeds the model. On a computer without the NPU, add --cpu-only to test the script."""
import sys
import numpy as np
from ai_edge_litert.interpreter import Interpreter, load_delegate

NEAR, SHARE, CORR, SURE = 0.05, 0.01, 0.999, 0.4      # pass marks: write yours down BEFORE you run it
model, *files = [a for a in sys.argv[1:] if a != "--cpu-only"]
npu = [] if "--cpu-only" in sys.argv else [load_delegate("libQnnTFLiteDelegate.so", options={"backend_type": "htp"})]

def run(delegates):
    net = Interpreter(model, experimental_delegates=delegates, num_threads=8)
    net.allocate_tensors()
    outs = net.get_output_details()
    answers = [[] for _ in outs]
    for name in files:
        net.set_tensor(net.get_input_details()[0]["index"], np.load(name))
        net.invoke()
        for d, seen in zip(outs, answers):
            v, (scale, zero) = net.get_tensor(d["index"]).astype(np.float64), d["quantization"]
            seen.append((v - zero) * scale if scale else v)
    return outs, [np.stack(a) for a in answers] if files else []

(outs, cpu), (_, other) = run([]), run(npu)
is_class = [np.issubdtype(d["dtype"], np.integer) and not d["quantization"][0] for d in outs]
bad = 0
for d, a, b, whole in zip(outs, cpu, other, is_class):
    if whole:      # class numbers: they mean nothing where the score is low
        scores = next((s for s, w in zip(cpu, is_class) if not w and s.shape == a.shape), None)
        sure = np.ones(a.shape, bool) if scores is None else scores > SURE
        wrong = int((a != b)[sure].sum())
        ok = sure.any() and wrong <= SHARE * sure.sum()
        said = f"{wrong} of {sure.sum()} class numbers differ" + ("" if scores is None else f", where the score is over {SURE}")
    else:
        far = np.abs(a - b) > NEAR * (np.ptp(a) or 1.0)
        corr = np.corrcoef(a.ravel(), b.ravel())[0, 1] if np.ptp(a) and np.ptp(b) else float(np.allclose(a, b))
        ok = np.isfinite(b).all() and far.mean() <= SHARE and corr >= CORR
        said = (f"CPU {a.min():.3f} to {a.max():.3f}  NPU {b.min():.3f} to {b.max():.3f}  off by over {NEAR:.0%}: {far.mean():.2%}  "
                f"correlation {corr:.5f}  worst input {files[np.abs(a - b).reshape(len(a), -1).mean(1).argmax()]}")
    print(f"{'pass' if ok else 'FAIL'}  {d['name']}  {said}")
    bad += not ok
sys.exit(f"{bad} of {len(cpu)} outputs failed" if bad or not cpu else 0)
```

I ran this exact file on the board on 27 Dec 2026, with the delegate's default mode and [LiteRT 2.1.6](../results/2026-12-27-board/versions.log). The detectors got 20 pictures: a street photo and 19 frames of a highway clip.

| File | Verdict on QAIRT 2.46 |
|---|---|
| YOLO26n, float | [passes](../results/2026-12-27-board/compare.raw.log#L93-L95) |
| YOLOX from AI Hub, float | [fails everywhere](../results/2026-12-27-board/compare.raw.log#L60-L63). [Here is why](#why-does-the-float-model-give-garbage-on-the-npu) |
| YOLOX from AI Hub, w8a8 | [boxes and classes pass, scores don't](../results/2026-12-27-board/compare.raw.log#L27-L30): correlation 0.992 |

The last row is what 8 bits do. The CPU and the NPU round differently, so 0.999 is a mark for float files. For an 8-bit detector, count boxes, and take enough pictures. Of the 37 boxes that the float file sees here, the 8-bit file found [35 on the CPU and 32 on the NPU](../results/2026-12-27-board/scores.log#L26-L29) with the same class. That made the NPU look worse than it is. On [1,000 varied pictures](02-will-my-model-run.md#the-detectors-on-1000-varied-pictures) it's [95.5%](../results/2026-12-27-coco/scores.log#L34) and [95.2%](../results/2026-12-27-coco/scores.log#L35) of 4,230 boxes.

**My first version of the script failed a good model.** It judged every picture alone, and it compared the class number of all 8,400 candidates. YOLO26n in float then [failed 26 of 60 lines](../results/2026-12-27-board/compare_first_version.log#L212), though it finds the same 37 boxes as the CPU. A class number means nothing where the score is zero. So now all pictures count together, and class numbers count only where the score is over 0.4.

**A planted fault taught me the rest.** I replaced all outputs with zeros. The score output was then [off in only 0.43% of its values](../sources/checks/04/compare.log), because nearly all scores are close to zero anyway. A mark of "1% may be off" would have let a dead model pass. The correlation caught it.

> **Gotcha:** the CPU can be the side that's wrong. With LiteRT 2.1.1 on my Mac, the same 8-bit file and the same picture gave [a top score that changed from run to run, between 0.58 and 0.79](../results/2026-12-27-board/mac_litert_versions.log). LiteRT 2.1.6, 2.4.1 and 2.5.0 said 0.91, and so did the board. Run the CPU side twice, and with the LiteRT version you use on the board.

**Pick marks that fit the output, before you see the result.** These are mine:

| Output | Pass mark | Script |
|---|---|---|
| Crowd count | every frame's count within 5%, every map's correlation above 0.95 | [`npu_vs_ref.py`](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/scripts/npu_vs_ref.py#L14-L15) |
| Depth map | correlation above 0.999, mean difference under 1% of the range | [`verify_npu.py`](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/scripts/verify_npu.py#L100-L106) |
| Boxes, 8-bit against float | 98% matched, same class, IoU 0.5 | [`MARKS.md`](https://github.com/SamuelAlexander/dragonwing-table-twin/blob/658a21bfd8f3ad4ba95903da27c8ab8736d4bf2b/results/MARKS.md?plain=1#L14) |

Compare against the float file or the original model. An 8-bit file checked only against itself can be wrong in both places.

### Float models on the NPU: what I got

These matched:

| Model, float | Input | Compared with | Difference | Date |
|---|---|---|---|---|
| YOLOv11n | 640x640 | CPU, same file | same five objects, [scores within 0.01](https://github.com/SamuelAlexander/dragonwing-yolov11-cpu-to-npu/blob/e6e76b3656edc9877ce79f1a579d13ab71b3ead1/results/bench_log.csv#L2-L4) | 13 Jul 2026 |
| YOLO26n | 640x640 | CPU, same file | same five objects, [scores within 0.01](https://github.com/SamuelAlexander/dragonwing-yolo26-cpu-to-npu/blob/5e5e97683da734af726fbf133030788f1d35206f/results/bench_log.csv#L3-L4) | 31 Jul 2026 |
| Depth Anything V2-S | 518x392 | CPU, same file | [correlation 0.99998](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/verify_npu.log#L28) at worst, 5 frames | 24 Dec 2026 |
| YOLO26n-depth and YOLO26m-depth | 768x576 | CPU, same file | [0.99996](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/verify_npu.log#L46) and [0.99998](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/verify_npu.log#L64) at worst, 5 frames | 24 Dec 2026 |
| DINOv2-S | 448x448 | CPU, same file | [cosine 0.9995 median, 0.9930 lowest](https://github.com/SamuelAlexander/dragonwing-tap-the-gap/blob/5c697c85dd7369b7cb84247667535043acffaed4/results/gate1/dinov2_vits14_448x448_float.json#L5-L9), 20 pictures | 24 Dec 2026 |
| V-JEPA 2.1 ViT-B | 512x384 | PyTorch | [cosine 0.9997 mean, 0.9962 lowest](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/board-run-2026-12-10.md?plain=1#L15-L16) | 10 Dec 2026 |
| DM-Count | 960x544 | PyTorch | [count off by 0.03% on average](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/results/npu_vs_ref/float_htp.json#L5-L6), 0.12% at worst, 50 frames | 10 Dec 2026 |
| EyeGaze | 160x96 | CPU, same file | [0.028 degrees](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/README.md?plain=1#L444) | by 3 Aug 2026 |
| facemap_3dmm | 128x128 | CPU, same file | head pose [0.011 degrees](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/README.md?plain=1#L445) | by 3 Aug 2026 |
| 6DRepNet | 224x224 | CPU, same file | [0.0009 at most](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/npu-models.json#L25-L38), values span 1.48 | 26 Dec 2026 |
| HRNetFace | 256x256 | CPU, same file | [0.0019 at most](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/npu-models.json#L40-L53), values span 0.96 | 26 Dec 2026 |

These didn't:

| Model, float | Input | What the NPU said | What the CPU said | Way out | Date |
|---|---|---|---|---|---|
| YOLOX from AI Hub | 640x640 | [339 scores over 0.3, no train](https://github.com/SamuelAlexander/dragonwing-train-countdown/blob/3e951bc31cd67b64c705534c741d69ff08fabfa1/results/npu_probe.txt#L2) | [9 scores, the train](https://github.com/SamuelAlexander/dragonwing-train-countdown/blob/3e951bc31cd67b64c705534c741d69ff08fabfa1/results/npu_probe.txt#L1) | [QAIRT 2.50](#why-does-the-float-model-give-garbage-on-the-npu), or [the 8-bit file: same box, same score](https://github.com/SamuelAlexander/dragonwing-train-countdown/blob/3e951bc31cd67b64c705534c741d69ff08fabfa1/results/npu_probe.txt#L3-L4) | 24 Dec 2026 |
| YOLOX-s head detector | 640x640 | [boxes all over the picture](https://github.com/SamuelAlexander/dragonwing-fare-gate/blob/a1779566c87ea5404fbcdf227331df6bd8995dc4/README.md?plain=1#L133) | the heads | [QAIRT 2.50](#why-does-the-float-model-give-garbage-on-the-npu), or the 8-bit file | 24 Dec 2026 |
| Face Attributes from AI Hub, v0.70.0 | 128x128 | [off by up to 1.0, on a scale of 0 to 1](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/npu-models.json#L55-L68) | sensible | [the 8-bit file](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/README.md?plain=1#L156) | 26 Dec 2026 |
| A touch model with group normalization | 448x448 | 0.31 where nothing is touched | 0.15 | [rewrite the normalization](#when-it-really-is-overflow) (measured, not published yet) | 24 Dec 2026 |
| MediaPipe's pose person detector | 224x224 | nobody, in 300 frames | the person | leave it on the CPU (measured, not published yet) | 25 Dec 2026 |
| A point tracker, 256 points | 512x384 | as TFLite 5.18 px off (median, on a picture 1280 px wide), as a QNN DLC 0.21 px | the reference, on a computer | use the DLC (AI Hub's hosted IQ-9075, not my board; measured, not published yet) | 24 Dec 2026 |

The YOLOX, DINOv2, 6DRepNet, HRNetFace, Face Attributes and touch rows ran in performance mode `"1"`. V-JEPA ran in both modes, and the similarity was the same. For MediaPipe's detector I didn't note the mode, and the tracker ran with AI Hub's settings. The others ran in the default mode. 6DRepNet, HRNetFace and Face Attributes ran on [LiteRT 2.5.0, with 5 inputs each](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/npu-models.json#L2-L6). The YOLOX, head detector and touch logs don't name the runtime. My board has QAIRT 2.46 installed. On 27 Dec I ran the YOLOX, head and Face Attributes files again on 2.46, and all three [failed again](../results/2026-12-27-board/compare.raw.log#L60-L155).

And there is a middle. The larger V-JEPA 2 ViT-L encoder kept a mean cosine of 0.992, but [its weakest tile fell to 0.785](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/board-run-2026-12-10.md?plain=1#L70). AI Hub's hosted board [gave almost the same](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/board-run-2026-12-10.md?plain=1#L133), so it isn't my board. The map it feeds still correlated 0.990 with PyTorch's, and I kept it.

**My rule:** float is worth trying first, never worth trusting unchecked. A working sibling proves nothing. MediaPipe's pose landmarks were fine on the NPU, its person detector wasn't (measured, not published yet).

## Why does the float model give garbage on the NPU?

**Look at your QAIRT version first.** On 27 Dec 2026 I ran the same files twice on the same board: with its own QAIRT 2.46, and inside the IMSDK 2.1.0 container, which brings 2.50. Same Python, same LiteRT 2.1.6, same pictures. The YOLO graphs sat on the NPU [as a single block](../results/2026-12-27-board/look.raw.log#L421-L427).

| Float file | Pictures | QAIRT 2.46, on the board | QAIRT 2.50, in the container |
|---|---|---|---|
| YOLOX from AI Hub | 20 | wrong: [none of the CPU's 37 boxes, 5,847 others](../results/2026-12-27-board/scores.log#L24) | right: [36 of 37](../results/2026-12-27-board/scores.log#L55), the last box with another class. It [passes the script](../results/2026-12-27-board/container_compare.raw.log#L5-L7) |
| YOLOX-s head detector | 5 | wrong: [correlation -0.16](../results/2026-12-27-board/compare.raw.log#L124) | right: [correlation 0.9996](../results/2026-12-27-board/container_compare.raw.log#L31) |
| Face Attributes from AI Hub | 5 portraits | wrong: [48% of the values are off](../results/2026-12-27-board/compare.raw.log#L154) | still wrong: [56% are off](../results/2026-12-27-board/container_compare.raw.log#L38) |
| YOLO26n, to compare | 20 | [right](../results/2026-12-27-board/compare.raw.log#L93-L95) | [right](../results/2026-12-27-board/container_compare.raw.log#L24-L26) |

So YOLOX and the head detector trip over something in QAIRT 2.46 that's gone in 2.50. I can't say which version ended it: I haven't tried 2.49, the version apt gives you now. The YOLOX is the file that failed in the train project, byte for byte (SHA-256 [`82137e5c...`](../results/2026-12-27-board/versions.log)). On 2.50 it takes [12.1 ms](../results/2026-12-27-board/container_time.raw.log#L43) in mode `"1"`, against [4.3 ms](../results/2026-12-27-board/container_time.raw.log#L103) for the 8-bit file in the same container.

**Then the 16 bits.** The file says 32-bit float. The NPU computes in 16. ONNX Runtime's documentation says so for [any float math on this kind of NPU since QAIRT 2.35](https://github.com/onnxruntime/onnxruntime-qnn/blob/2e07d012aff9b9bec5eccfd720c2d1f3c0593ad0/docs/execution_providers/QNN-ExecutionProvider.md?plain=1#L247), and no setting there turns it off (read, not measured, 19 Dec 2026).

A 16-bit float ends at 65,504. Anything larger becomes infinite. It is also coarser than 32 bits, so small differences vanish.

**What to do, in this order:**

1. Run the same file on a newer QAIRT. The [IMSDK container](05-imsdk-pipelines.md#container-or-ubuntu-packages-and-which-version) is the way to try that without touching the board's own version. [My script](../sources/checks/04/container_run.sh) runs plain Python in it.
2. Run the 8-bit file. For YOLOX, the head detector and Face Attributes, that was enough on 2.46 too.
3. Try the same model as a QNN DLC. It rescued the point tracker, on AI Hub's hosted board.
4. Leave that model on the CPU, if it is small or runs rarely.
5. Find the layer, as below.

**What it wasn't.** My [head detector guide](https://github.com/SamuelAlexander/dragonwing-fare-gate/blob/a1779566c87ea5404fbcdf227331df6bd8995dc4/README.md?plain=1#L133) calls a 16-bit overflow "the likely cause", and that was a guess. For this chapter I looked for the overflow, and didn't find it.

| Float file (file check, 3 pictures each) | On the NPU, QAIRT 2.46 | [Largest value between any two layers](../sources/checks/04/largest.log) |
|---|---|---|
| YOLOX, from AI Hub | wrong | 836 |
| YOLOX-s head detector | wrong | 255 |
| Face Attributes | wrong | 10 |
| YOLOv11n | right | 671 |
| YOLO26n | right | 815 |
| facemap_3dmm | right | 50 |

All of them stay far below 65,504, and the wrong ones look no different from the right ones. So a plain overflow between two layers doesn't fit. The check has limits: it can't see inside a layer, or what the delegate makes of several layers it merges. That two of the three are right on QAIRT 2.50 points the same way. For Face Attributes I still have no cause.

There are other ways to be wrong in 16 bits. In [a public issue](https://github.com/onnxruntime/onnxruntime-qnn/issues/974) Qualcomm's NPU of the same generation (v73) lost accuracy on a convolution followed by a tanh. In the small test, making the convolution's result an extra output of the graph brought it back. In the full model it didn't (read, not measured, 12 to 16 Oct 2026).

### When it really is overflow

In the touch model I could trace it (measured, not published yet). Clear touches read 0.95 to 1.00 on both sides. Weaker ones came out up to 0.16 too high on the NPU. Where nothing was touched, it said 0.31 instead of 0.15.

To find the place, I made the input and output of every normalization an extra output of the graph, and compared NPU and CPU for each. The values going into the group normalizations reached 19,038. That fits in 16 bits. But a normalization squares its input, and from 256 on the square is over 65,504. I never saw the infinite value itself. The proof is that the cure below works.

The cure is to divide first and square afterwards:

```python
def safe_group_norm(x, gn):
    n, c, h, w = x.shape
    y = x.reshape(n, gn.num_groups, -1)
    y = y - y.mean(2, keepdim=True)
    top = y.abs().amax(2, keepdim=True) + gn.eps ** 0.5      # divide first: no square can pass 1
    y, e = y / top, gn.eps ** 0.5 / top
    y = y / torch.sqrt((y * y).mean(2, keepdim=True) + e * e)
    return y.reshape(n, c, h, w) * gn.weight.view(1, -1, 1, 1) + gn.bias.view(1, -1, 1, 1)
```

It gives [the same answer as PyTorch's own](../sources/checks/04/group_norm.log) to within 0.000002 (file check). On the board, the version that takes its averages an axis at a time brought the worst error in the touch score down to 0.008. It cost speed: 34 ms per hand instead of 24, in performance mode `"1"` with the governor not pinned (measured, not published yet).

**Gotcha:** my first repair multiplied the small values by 16 before squaring. Every hand then read as a touch, at 0.99 or more.

### Overflow while saving

Saving weights in 16 bits can break a network before it ever sees a board. In the same touch model, a running variance in the first layer was over 65,504. Saved in 16 bits it became infinite, and its channel went silent. No error (measured, not published yet). Going back to 32 bits with `net.float()` can't repair that, the number is gone.

Save in 32 bits. After loading any 16-bit file, ask it:

```python
state = torch.load("model.pt", map_location="cpu")
print([k for k, v in state.items() if v.is_floating_point() and not torch.isfinite(v).all()])   # must print []
```

## Why do my scores stop at 0.50?

Because of a join. My YOLO26n in w8a8 finds the same five objects as the float file, and every score reads [exactly 0.50](https://github.com/SamuelAlexander/dragonwing-yolo26-cpu-to-npu/blob/5e5e97683da734af726fbf133030788f1d35206f/results/bench_log.csv#L5-L6), on the NPU and on the CPU.

| Object in the test photo | [Float file](https://github.com/SamuelAlexander/dragonwing-yolo26-cpu-to-npu/blob/5e5e97683da734af726fbf133030788f1d35206f/results/bench_log.csv?plain=1#L4) on the NPU | [w8a8 file](https://github.com/SamuelAlexander/dragonwing-yolo26-cpu-to-npu/blob/5e5e97683da734af726fbf133030788f1d35206f/results/bench_log.csv?plain=1#L5) on the NPU |
|---|---|---|
| person | 0.89 | 0.50 |
| bus | 0.89 | 0.50 |
| person | 0.87 | 0.50 |
| person | 0.87 | 0.50 |
| person | 0.66 | 0.50 |

*YOLO26n, 640x640, 31 Jul 2026. The objects are all there. The scores are flat, so you can't tell which person is the doubtful detection.*

A label can flip too. In a highway clip the float file called a van [`bus` at 0.66](https://github.com/SamuelAlexander/dragonwing-yolo26-cpu-to-npu/blob/5e5e97683da734af726fbf133030788f1d35206f/README.md?plain=1#L428), and the 8-bit file calls it `truck` at 0.50.

When a graph joins several tensors (a concat), an 8-bit file gives them all a single scale. That's a rule of the format: ["Input and outputs must all have same scale/zero_point"](https://developers.google.com/edge/litert/conversion/tensorflow/quantization/quantization_spec) (page of 28 May 2026, read 26 Dec 2026). If the scale is too short, everything above its end is cut off.

YOLO26 and YOLOv11 join three grids of raw class scores, and the sigmoid comes after the join. So I read the scale of that join out of each file:

| w8a8 file (file check) | What is joined | [The join can hold](../sources/checks/04/scales.log) | Highest score possible |
|---|---|---|---|
| YOLO26n, 640x640 | raw class scores | -76.5 to **0.0** | sigmoid of 0.0 = **0.50** |
| YOLOv11n, 640x640 | raw class scores | -48.1 to 2.37 | sigmoid of 2.37 = 0.91 |
| Stock YOLOX, 640x640 | after the sigmoid | 0 to 0.999 | 0.97, set by the output |
| My YOLOX for fire, 640x640 | after the sigmoid | 0 to 0.997 | 0.93, set by the output |
| My YOLOX for a warehouse, 960x544 | after the sigmoid | 0 to 1.000 | 0.99, set by the output |
| My YOLOX for cards, 1920x1088 | after the sigmoid | 0 to 0.999 | not read out |

That settles the 0.50. YOLOv11n has a ceiling too. At 0.91 nobody noticed, me included.

It gets worse below the ceiling. YOLO26n's join moves in steps of 0.30, so on the test picture only [16 different scores](../sources/checks/04/scales.log) come out. Classes that were close are now equal, and a label can flip. A filter for "over 0.5" removes every box.

**Fixes that worked for me:**

- **Sigmoid first, join afterwards.** All parts then run from 0 to 1, so a shared scale cuts nothing off. [In code](https://github.com/SamuelAlexander/dragonwing-table-twin/blob/658a21bfd8f3ad4ba95903da27c8ab8736d4bf2b/scripts/export_aihub.py#L76-L77).
- **Don't join at all.** Give each grid its own output and join them on the CPU. My shelf detector does that, after two bad exports: with finished scores joined, every score came out [at or below 0.00094](https://github.com/SamuelAlexander/dragonwing-shelf-monitor/blob/9ad57f13bc6bdc181afcb0b452113c3dc30e809b/scripts/export_aihub.py#L48-L52). With raw scores joined, they stopped at 0.50.

In the shelf export the quantizer had taken the scale from the last tensor in the join instead of from all of them. Then I tried the first fix on YOLO26n itself. I exported it twice on 27 Dec 2026, from the same weights and with the same 26 calibration pictures ([script](../sources/checks/04/export_yolo26n.py)). The only difference is where the sigmoid sits. Both ran on the board, on the same 20 pictures:

| YOLO26n, 640x640, on the NPU | Highest score | Different scores | Of the float file's 37 boxes | Scores off by, on average | Mode `"1"` |
|---|---|---|---|---|---|
| float | [0.89](../results/2026-12-27-board/scores.log#L6) | 1,809 | 37 | 0.006 | 7.75 ms |
| w8a8, join first | [**0.50**](../results/2026-12-27-board/scores.log#L14) | 19 | 33, and 4 with another class | 0.200 | 3.68 ms |
| w8a8, sigmoid first | [**0.91**](../results/2026-12-27-board/scores.log#L18) | 62 | 34, and 3 with another class | 0.074 | 3.70 ms |

The fix costs no time. In the street photo the five scores now read [0.91, 0.91, 0.88, 0.88 and 0.58](../results/2026-12-27-board/scores.log#L19), so the doubtful person stands out again. The CPU says the same about both files: [0.50](../results/2026-12-27-board/scores.log#L12) and [0.91](../results/2026-12-27-board/scores.log#L16) at most. And the [join now holds 0 to 0.996](../results/2026-12-27-board/scales.log#L27) instead of [stopping at 0](../results/2026-12-27-board/scales.log#L7).

It doesn't make the 8-bit file as good as the float file. The scores move in 62 steps, and some vehicles still get another label, a bus read as a truck for example. And that small test flattered it: 19 of the 20 pictures come from a clip whose earlier frames were in the calibration set. On [1,000 varied pictures](02-will-my-model-run.md#the-detectors-on-1000-varied-pictures) COCO's score falls from 42.3 in float to [30.7](../results/2026-12-27-coco/scores.log#L16). Sigmoid first lifts the ceiling. For the rest, calibrate with pictures of your own scenes. I haven't tried the second fix, no join at all, on YOLO26n.

## Why is the output all zeros?

Print the lowest and highest raw value before any threshold. "No boxes" and "zeros" are different problems. If the output's type is `int8` or `uint8`, turn it into real numbers first, `(value - zero) * scale`, as [the script above](#how-do-i-prove-that-the-npu-answers-like-the-cpu) does.

Then run the same file on the CPU. If the CPU is right and only the NPU says 0, start with the first cause below.

**Bytes cast to float inside the graph.** On the NPU, a `uint8` tensor without a scale doesn't become its value. Every byte except 0 becomes 1. The CPU gets it right, and there is no error. I built [tiny graphs](../sources/checks/04/export_cast.py) with AI Hub to see it, and ran them on the board on 27 Dec 2026:

| Tiny graph | CPU | NPU |
|---|---|---|
| bytes, cast to float | [0 to 255](../results/2026-12-27-board/look.raw.log#L404) | [0 stays 0, the other 255 values all become 1](../results/2026-12-27-board/look.raw.log#L410) |
| a picture as bytes, cast, times 1/255, an 8-bit convolution | [up to 1.57](../results/2026-12-27-board/zeros.raw.log#L57) | [0 or 0.008, nothing else](../results/2026-12-27-board/look.raw.log#L411) |
| scores, `ArgMax`, cast to bytes, cast to float | [classes 1 to 79](../results/2026-12-27-board/look.raw.log#L406) | [class 1 everywhere](../results/2026-12-27-board/look.raw.log#L412) |

QAIRT 2.46 and [2.50](../results/2026-12-27-board/container_look.raw.log#L67-L78) do the same, with the mode unset and in mode `"1"`. So the model sees a black picture and finds nothing, which looks like zeros in your app. That's how I met it, in my card detector. The comment in [its export script](https://github.com/SamuelAlexander/dragonwing-table-twin/blob/658a21bfd8f3ad4ba95903da27c8ab8736d4bf2b/scripts/export_aihub.py#L154) says that the NPU "casts bytes to 0". The small test says 1.

All three ways around it gave the CPU's answer on the NPU:

- let the converter take the bytes: [`--quantize_io --quantize_io_type uint8`](https://github.com/SamuelAlexander/dragonwing-table-twin/blob/658a21bfd8f3ad4ba95903da27c8ab8736d4bf2b/scripts/export_aihub.py#L257), without a cast of your own ([passes](../results/2026-12-27-board/zeros.raw.log#L87))
- cast the class number from the integer that `ArgMax` returns, not from bytes ([passes](../results/2026-12-27-board/zeros.raw.log#L146))
- or keep the class number as bytes and convert it on the CPU, as [my warehouse export](https://github.com/SamuelAlexander/dragonwing-near-miss-twin/blob/809bff587f57b06a15ffed724060e18161e3e159/scripts/export_aihub.py#L75) does ([passes](../results/2026-12-27-board/zeros.raw.log#L175))

To find it in your file, look for a `CAST` that takes `uint8` and gives `float32`.

**A join with a tiny scale.** The 0.00094 above looked like zeros too. Read the scales with [`ranges.py`](../sources/checks/04/ranges.py), on any computer:

```bash
python ranges.py scales model_w8a8.tflite picture.jpg
```

**A float model that is wrong on the NPU.** MediaPipe's person detector found nobody, 300 frames in a row. That looks like zeros in the app, but my note says its scores were wrong, not that they were zero (measured, not published yet).

## How do I quantize to 8 bits without losing accuracy?

The commands are in [Will my model run](02-will-my-model-run.md). This is what decides the accuracy:

1. **Pass the float check on the CPU first.** Otherwise you quantize a mistake.
2. **Calibrate with prepared pictures.** Same size, same color order, same padding as on the board.
3. **Keep different ranges out of the same join.** See [the 0.50 story](#why-do-my-scores-stop-at-050).
4. **Do the box arithmetic outside 8 bits.** See [below](#boxes-that-move-in-steps).
5. **Read the ceilings** of the finished file, before a user finds them.
6. **Score it on the NPU, at the decision your app makes.**

What 8 bits cost me:

| Model, w8a8 on the NPU | Compared with | What changed | What it cost |
|---|---|---|---|
| YOLOX from AI Hub, 640x640 | float on the CPU, 1,000 COCO pictures | mAP [37.6 to 34.3](../results/2026-12-27-coco/scores.log#L46), and [95% of the boxes](../results/2026-12-27-coco/scores.log#L35) | some, mostly exact edges |
| YOLO26n, 640x640, sigmoid first, 26 calibration pictures | the same | mAP [42.3 to 30.7](../results/2026-12-27-coco/scores.log#L54) | a lot |
| YOLOv11n, 640x640 | float on the CPU | same five objects, [scores 0.69 to 0.88 instead of 0.71 to 0.91](https://github.com/SamuelAlexander/dragonwing-yolov11-cpu-to-npu/blob/e6e76b3656edc9877ce79f1a579d13ab71b3ead1/results/bench_log.csv#L6) | little |
| DM-Count, 960x544 | PyTorch, 50 frames | count off by [0.58% on average, 3.09% at worst](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/results/npu_vs_ref/w8a8_htp.json#L5-L6) | little |
| YOLOX-s for cards, 1920x1088, IMSDK 2.1 | float, 150 drawn tables | [99.9% of boxes matched](https://github.com/SamuelAlexander/dragonwing-table-twin/blob/658a21bfd8f3ad4ba95903da27c8ab8736d4bf2b/results/gates2/gate2_second_detector.json#L8) | little |
| YOLOX-s for shelves, 640x640, IMSDK 2.1 | float, 20 photos | [98.8% matched](https://github.com/SamuelAlexander/dragonwing-shelf-monitor/blob/9ad57f13bc6bdc181afcb0b452113c3dc30e809b/results/npu/cloud_diff.json#L9), and [11% of its boxes are extra](https://github.com/SamuelAlexander/dragonwing-shelf-monitor/blob/9ad57f13bc6bdc181afcb0b452113c3dc30e809b/results/bench/README.md?plain=1#L39) | extra boxes |
| YOLOX-s for a warehouse, 960x544, IMSDK 2.1 | the trained model | AP50 the same for people, [0.77 to 0.76 for forklifts](https://github.com/SamuelAlexander/dragonwing-near-miss-twin/blob/809bff587f57b06a15ffed724060e18161e3e159/README.md?plain=1#L160) | see below |
| Depth Anything V2-S, 518x392 | ground truth, 24 frames | rank correlation [0.929 to 0.902](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/accuracy.log#L34-L36) | some |
| Depth Anything V3-S, 518x518 | ground truth, 24 frames | rank correlation [0.903 to 0.756](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/accuracy.log#L32-L33) | a lot |

The 8-bit depth files were calibrated on those same 24 pictures, so their rows are a little flattering.

**Look at the warehouse row again.** Average precision barely moved. But on my tuning scene, forklifts within 25 m went without a track [25% of the time](https://github.com/SamuelAlexander/dragonwing-near-miss-twin/blob/809bff587f57b06a15ffed724060e18161e3e159/results/gate2_second.json#L23) with the trained model and [36%](https://github.com/SamuelAlexander/dragonwing-near-miss-twin/blob/809bff587f57b06a15ffed724060e18161e3e159/results/gate2_second_board.json#L23) with the 8-bit file. The usual score said "fine", the floor plan didn't.

### What goes into the calibration set

The calibration pictures tell the quantizer how large the values get. You don't need many:

| Model | Pictures | Where from |
|---|---|---|
| YOLOv11n | [26](https://github.com/SamuelAlexander/dragonwing-yolov11-cpu-to-npu/blob/e6e76b3656edc9877ce79f1a579d13ab71b3ead1/README.md?plain=1#L387-L400) | the test photo and frames of a few clips |
| YOLO26n, the first export | [26](https://github.com/SamuelAlexander/dragonwing-yolo26-cpu-to-npu/blob/5e5e97683da734af726fbf133030788f1d35206f/README.md?plain=1#L366) | the test photo and frames of a highway clip |
| YOLO26n, the later export with the sigmoid first | [26](../sources/checks/04/export_yolo26n.py) | frames of a highway, a desk and some faces |
| Depth models | [24](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/README.md?plain=1#L287) | indoor photos |
| DM-Count | [33](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/README.md?plain=1#L124) | 24 frames of MOT16, 9 of stock clips, none from the test set |
| Shelves | [32](https://github.com/SamuelAlexander/dragonwing-shelf-monitor/blob/9ad57f13bc6bdc181afcb0b452113c3dc30e809b/scripts/export_aihub.py#L119-L122) | the validation set, never the test set |
| Cards | [60](https://github.com/SamuelAlexander/dragonwing-table-twin/blob/658a21bfd8f3ad4ba95903da27c8ab8736d4bf2b/scripts/export_aihub.py#L189) | training decks |
| Warehouse | [186](https://github.com/SamuelAlexander/dragonwing-near-miss-twin/blob/809bff587f57b06a15ffed724060e18161e3e159/README.md?plain=1#L148) | training pictures |

**No test pictures.** Calibration is a bit of training. My first warehouse export used pictures from the hall I test in. The network had never learned from them, but [I threw the export away](https://github.com/SamuelAlexander/dragonwing-near-miss-twin/blob/809bff587f57b06a15ffed724060e18161e3e159/README.md?plain=1#L156) and made it again.

**More variety is a trade.** My 8-bit Depth Anything V2 fell apart at night. So I swapped half of the indoor pictures for 8 night frames and 4 market frames:

| Scene, drift from the float model on the NPU | [Indoor pictures only](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/calib_experiment.log#L10-L14) | Mixed | |
|---|---|---|---|
| Market, day | 0.054 | 0.030 | better |
| Office | 0.076 | 0.041 | better |
| Night market | 0.190 | 0.233 | **worse** |

The night got worse, with its own frames in the set. I think the bright lamps stretch the scale and leave fewer steps for the dark. I haven't tested that.

![A night market from behind three people, then five depth maps. Depth Anything V2-S in float shows three clean figures. In 8 bits the figures dissolve into a grainy glow. YOLO26m-depth in 8 bits still shows them](https://raw.githubusercontent.com/SamuelAlexander/dragonwing-monocular-depth/0c387ed4706008a8557a308d398989df17b465bc/images/scene-night.jpg)

*Top row: the camera, Depth Anything V2-S in float, the same model in w8a8 with indoor calibration. Bottom right: YOLO26m-depth, also w8a8, still holds. The damage depends on the model, not only on the scene.*

### Boxes that move in steps

An 8-bit output has 256 positions. If the graph finishes the boxes, those 256 have to cover the whole picture and a margin.

| w8a8 file | A box edge moves in steps of | On a 1920 px wide frame |
|---|---|---|
| YOLOv11n, 640x640 | [2.82 px](../sources/checks/04/scales.log) (file check) | 8.5 px |
| YOLO26n, 640x640 | [3.31 px](../sources/checks/04/scales.log) (file check) | 9.9 px |
| Stock YOLOX, 640x640 | [4.42 px](../sources/checks/04/scales.log) (file check) | 13.2 px |
| YOLOX-s for cards, first export, 1920x1088 | [8.4 px](https://github.com/SamuelAlexander/dragonwing-table-twin/blob/658a21bfd8f3ad4ba95903da27c8ab8736d4bf2b/scripts/export_aihub.py#L101) | 8.4 px |

For a person nearby that's nothing. For a card corner 16 px wide it's half the corner, and only [96.3% of the boxes](https://github.com/SamuelAlexander/dragonwing-table-twin/blob/658a21bfd8f3ad4ba95903da27c8ab8736d4bf2b/results/gates/gate2_run1_all8bit.json#L8) matched. For a floor plan it's a jump:

![A rendered warehouse worker far down an aisle. Six lines across the legs mark where the bottom of an 8-bit box can end, and each carries its distance on the floor, from 23.6 m to 28.7 m](https://raw.githubusercontent.com/SamuelAlexander/dragonwing-near-miss-twin/809bff587f57b06a15ffed724060e18161e3e159/images/steps.jpg)

*A synthetic scene. Each line is a place where the bottom of an 8-bit box can end. Moving by a single line puts this person about a meter farther away. Scene: [PhysicalAI-SmartSpaces](https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces) by NVIDIA, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), cropped and drawn on.*

Two ways out, and both keep the network itself in 8 bits:

- **Stop before the arithmetic.** Let the graph return raw offsets and sizes, and finish the boxes on the CPU. [My warehouse export](https://github.com/SamuelAlexander/dragonwing-near-miss-twin/blob/809bff587f57b06a15ffed724060e18161e3e159/README.md?plain=1#L150) does this.
- **Lift only the arithmetic back to float**, in the quantized ONNX file, before the TFLite compile. [`exact_boxes`](https://github.com/SamuelAlexander/dragonwing-table-twin/blob/658a21bfd8f3ad4ba95903da27c8ab8736d4bf2b/scripts/export_aihub.py#L98-L169) does this. Matched boxes went from 96.3% to [99.8%](https://github.com/SamuelAlexander/dragonwing-table-twin/blob/658a21bfd8f3ad4ba95903da27c8ab8736d4bf2b/results/gates/gate2.json#L8) on the same clip. The arithmetic wasn't the whole gain: 62 of the 134 missed boxes had been [dropped at the picture's edge](05b-imsdk-in-depth.md#other-reasons-boxes-go-missing) (measured, not published yet).

### Ceilings and flicker in depth maps

An 8-bit output can't say more than its largest number. In depth maps that number is easy to hit:

| w8a8 depth model | [Ceiling](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/output_range.log#L3-L8) | What the float file says | What you see |
|---|---|---|---|
| Depth Anything V2-S, 518x392 | 4.802 | [6.3 to 10.2](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/output_checks.log#L14), per frame | everything near is a flat patch, [up to 18.9%](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/output_checks.log#L17) of a frame |
| YOLO26n-depth, 768x576 | 13.09 m | [48 m](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/range_check_float.log#L27) on a street | [92.9%](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/README.md?plain=1#L44) of the street at the same distance |
| YOLO26m-depth, 768x576 | 10.62 m | [45 m](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/range_check_float.log#L28) on a street | [99.2%](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/README.md?plain=1#L44) of the street at the same distance |

The mixed calibration set raised Depth Anything's ceiling to 9.977. It hardly moved the YOLO26 ones: 13.08 and 11.22 m. An indoor benchmark hardly shows the YOLO26 ceilings: its [ground truth ends at 10 m](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/accuracy.log#L3).

The maps also flicker more. In front of a still scene, this share of the pixels in a thin depth slice changed [from frame to frame](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/temporal.log):

| Model | Float | w8a8 |
|---|---|---|
| Depth Anything V2-S | 8.1% | 23.4% |
| Depth Anything V3-S | 8.6% | 32.1% |
| YOLO26n-depth | 12.8% | 39.6% |
| YOLO26m-depth | 10.6% | 20.0% |

Quantizing made every model flicker 1.9 to 3.7 times as much. If your display must be calm, use float, or smooth over time.

### Score the 8-bit file on the NPU

In float, CPU and NPU agree or something is broken. In 8 bits they may differ without either being broken.

For YOLO26n-depth in w8a8, [78 to 86% of the pixels](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/verify_npu.log#L10-L14) differed by more than 5% of the range. Compared with the float model, [the NPU was 1.38 times closer](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/quant_fidelity.log#L14-L19) than the CPU.

| w8a8 model, [against ground truth](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/accuracy.log#L18-L26) | Measure | Board's CPU | NPU |
|---|---|---|---|
| YOLO26m-depth | pixels within 25% of the true distance | 47.8% | 70.8% |
| YOLO26n-depth | the same | 47.9% | 60.9% |
| Depth Anything V2-S | [rank correlation](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/accuracy.log#L35-L36) | 0.910 | 0.902 |

So an 8-bit score belongs to the chip it was measured on. Take it from another computer, and you may throw away a good model or ship a bad model.

It isn't always that wild. DM-Count had the same average error on a computer's CPU and on the NPU, [0.58%](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/results/npu_vs_ref/w8a8_qio_maccpu.json). In IMSDK 2.1, the fire detector found [34 of 34 CPU boxes](https://github.com/SamuelAlexander/dragonwing-smoke-fire/blob/623afdf2a6cb5068922d4e99b27cec9187f0accf/results/npu_vs_cpu/summary.json) again on the NPU, which reported 35 in all.

### When 8 bits aren't enough: w8a16

16-bit values between the layers should shrink these ceilings and steps (my expectation, not measured). I couldn't get them into a `.tflite` for this board. The quantizing works, the compile stops:

```
When targeting TF-Lite, QuantizeLinear layer 'QcQuantizeOp_images_q' cannot have output dtype 'uint16'.
```

That was [YOLO26n-depth, 10 Dec 2026](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/yolo26_w8a16.log). For YOLO26 detection, AI Hub's own export offers [w8a16 only, and no `.tflite`](https://github.com/SamuelAlexander/dragonwing-yolo26-cpu-to-npu/blob/5e5e97683da734af726fbf133030788f1d35206f/README.md?plain=1#L407) (July 2026). So w8a16 means another file type and another runtime. I haven't measured its accuracy on the board.

Don't jump to 16-bit weights either. In [the issue above](https://github.com/onnxruntime/onnxruntime-qnn/issues/974) the maintainers found w16a16 further from the CPU than w8a16 on this NPU generation, for several convolutions (read, not measured, 15 Oct 2026).

**What I do instead:** float on the NPU, if it passes the check and is fast enough. Otherwise 8 bits with the few sensitive steps lifted back to float.

## Is it my preprocessing?

If the float file is wrong on the CPU too, stop suspecting the NPU. Each of these can look like a broken model:

| What you see | What it can be | Check |
|---|---|---|
| Depth is inside out, and almost believable | Depth Anything V2 says bigger is nearer. V3 says bigger is farther. YOLO26-depth gives meters | [the measured direction of each](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/output_checks.log#L1-L10) |
| Faces score low | The picture was squashed to 4:3. Padding it took the score from [0.681 to 0.925](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/README.md?plain=1#L226-L229), and landmarks inside the box from 90 to 100% (face_det_lite, 640x480) | keep the shape, pad the rest |
| Boxes are shifted | The padding was never taken off again, or it's in another place. IMSDK puts the picture [top left on black](https://github.com/SamuelAlexander/dragonwing-smoke-fire/blob/623afdf2a6cb5068922d4e99b27cec9187f0accf/README.md?plain=1#L141), YOLOX trains with gray (114) | calibrate and test with the padding of the board |
| Small differences on a model with gray input | OpenCV's gray isn't everyone's gray. face_det_lite uses [0.2125, 0.7154, 0.0721](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/README.md?plain=1#L238) for red, green and blue | the model's own demo code |
| Gaze is off, with no error | EyeGaze wants a [warp, not a crop](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/README.md?plain=1#L246-L250): centered between the eye corners, 1.5 times as wide as they are apart, center at (80, 48) of 160x96 | look at the patch |
| Left and right eye disagree | [The right eye must be mirrored](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/README.md?plain=1#L201) and its yaw negated | the training code, not the demo |
| Red and blue are swapped | YOLOX trains on BGR, IMSDK feeds RGB. Swap the first layer's channels once in the export: boxes then agree [to 0.0017 px](https://github.com/SamuelAlexander/dragonwing-smoke-fire/blob/623afdf2a6cb5068922d4e99b27cec9187f0accf/results/export_check.log) | compare the export with the original |
| Good boxes, but too few of them | The color order. AI Hub's YOLOX asks for RGB and does better with BGR: mAP [34.3 to 38.3](../results/2026-12-27-coco/scores.log#L49) | [score both orders](02-will-my-model-run.md#the-detectors-on-1000-varied-pictures) |
| Everything is garbage | The export multiplies by 255 itself and wants [0 to 1](https://github.com/SamuelAlexander/dragonwing-shelf-monitor/blob/9ad57f13bc6bdc181afcb0b452113c3dc30e809b/scripts/export_aihub.py#L5). Or it wants channels first, not last | print the shape, type and range of the input |
| The input buffer has the wrong size | IMSDK's buffer can be larger than the image: [519,168 bytes of picture in 532,480](https://github.com/SamuelAlexander/dragonwing-smoke-fire/blob/623afdf2a6cb5068922d4e99b27cec9187f0accf/README.md?plain=1#L210) at 416x416, the rest zeros | read height x width x 3 bytes, ignore the rest |

**The quickest test:** save the tensor right before `invoke`, turn it back into a picture, and look at it. Then feed that same tensor to the original model.

If each model passes and the app still disagrees, the errors are growing on the way. In my gaze app every model matched its CPU twin, and the whole chain ended degrees apart. That story, and what saved it, is in [Small errors grow in a chain](06-live-cameras-and-robots.md#small-errors-grow-in-a-chain).

Got an error text instead of a wrong answer? It's in [Error messages, word for word](08-error-index.md).

## What I don't know yet

- **What QAIRT 2.46 gets wrong in float YOLOX and the head detector,** and which version ended it. 2.50 is right. I haven't tried 2.49.
- **Why Face Attributes fails in float,** on 2.46 and on 2.50. No value between the layers comes near the 16-bit limit. Next step: make the layers extra outputs and compare them on the board.
- Why MediaPipe's person detector finds nobody, and why the point tracker is right as a DLC and wrong as TFLite.
- Whether a newer runtime cures those two. The tracker ran on AI Hub.
- Why the quantizer ended YOLO26n's score scale at exactly 0. It did it again with other calibration pictures.
- How much of the 8-bit file's flipped labels better calibration pictures would repair.
- Whether night-only calibration would save a night-only camera.
- What w8a16 is worth on this board.

---

[Contents](../README.md) | Back: [How fast is it, and how to measure without fooling yourself](03-how-fast.md) | Next: [IMSDK pipelines that work](05-imsdk-pipelines.md)
