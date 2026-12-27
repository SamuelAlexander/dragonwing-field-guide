# Marks for the detector test on varied pictures, written before any run

27 Dec 2026. The first pick for detection is the ready-made YOLOX of AI Hub release v0.70.0, 640x640, w8a8. So far its answers were checked on 20 pictures, 19 of them from the same highway clip. This test asks whether the pick holds on varied pictures.

**Pictures.** 1,000 of the 5,000 pictures of [COCO val2017](https://cocodataset.org/#download), drawn with the fixed seed 20261227 by `sources/checks/coco/pick_images.py`. The list is `images.txt`. COCO's annotations are CC BY 4.0. The pictures belong to their Flickr authors under [their own terms](https://cocodataset.org/#termsofuse), so they aren't in this repo.

**File.** The one the guide links to, `yolox-tflite-w8a8.zip`, SHA-256 of the `.tflite` `395ad4a4...`. The float reference is `yolox-tflite-float.zip` of the same release, `82137e5c...`, on the CPU, because it is wrong on the NPU with the board's QAIRT 2.46.

**Input.** RGB bytes, the shape kept, the picture top left, the rest gray (114), as in the train project the guide points to.

**Published, for the same network.** Qualcomm's [`numerics.yaml`](https://github.com/quic/ai-hub-models/blob/v0.70.0/src/qai_hub_models/models/yolox/numerics.yaml) of this release gives 38.3 mAP in float and 35.9 in w8a8, both as TFLite on a Galaxy S25, on 300 samples of val2017. So 8 bits should cost about 2.4 points.

## The pick holds if all of these pass

| | Mark | Why this number |
|---|---|---|
| 0 | The float file on the CPU gets 36 to 42 mAP | A test of the test. Outside of it my input or my scoring is wrong and the run says nothing about the pick |
| 1 | w8a8 on the NPU is at most 3.5 mAP points under float on the CPU | the published 2.4, and about a point for other pictures and another NPU |
| 2 | With boxes from a score of 0.4, recall and precision against COCO's own boxes (IoU 0.5) are each at most 3 points under float's | what an app sees. Of 100 objects it may miss 3 more |
| 3 | Of float's boxes from 0.4, w8a8 on the NPU finds 90% or more with the same class at IoU 0.5, and adds 10% or fewer | a reader who swaps the file shouldn't lose more than every tenth box |
| 4 | Against the same w8a8 file on the CPU, the NPU is at most 1 mAP point lower, and finds 90% or more of its boxes | the NPU itself may round differently, but it must not cost accuracy |

Any failed mark from 1 to 4 means the pick doesn't hold as it stands. A failed mark 0 means unclear. The marks count as measured on the 1,000 pictures. I also give the 95% interval of the mAP difference, from drawing the pictures again 500 times.

I knew the result of the 20 pictures when I wrote this: 32 of 37 boxes, 86%. Mark 3 would have failed there.

## Also run, for information, without a mark

- YOLO26n in float, and in w8a8 with the sigmoid first, both on the NPU and the CPU. They are the detectors that could replace the pick. Their license is AGPL-3.0.
- YOLOX float and w8a8 on QAIRT 2.50, in the container.
- YOLOX w8a8 with the padding black instead of gray, as IMSDK does it, and with the picture stretched, as in the 20-picture test.
- YOLOX with red and blue swapped (BGR). The original network was trained on BGR, and Qualcomm's file takes RGB.

COCO is the world this network was trained on (its training half, not these pictures). A pass says that the file and the NPU keep what the network can do. It doesn't say that the network is good at your scene.

# What came out

Run on 27 Dec 2026, 12:13 to 12:21 (UTC+7; the board's clock says 05:13 to 05:20 UTC). Nothing above this line changed after the run.

| | Mark | Result | |
|---|---|---|---|
| 0 | float on the CPU gets 36 to 42 mAP | 37.6 | pass |
| 1 | at most 3.5 mAP points under float | 3.26, 95% interval 2.79 to 3.74 | pass, narrowly |
| 2 | recall and precision at most 3 points under float | 0.97 and 0.57 | pass |
| 3 | 90% or more of float's boxes, 10% or fewer extra | 95.2%, 3.5% | pass |
| 4 | the same file on the CPU: at most 1 mAP point lower, 90% or more of its boxes | 0.06, 96.4% | pass |

**The pick holds.** The interval of mark 1 crosses 3.5, so another 1,000 pictures could land on the other side.

Without a mark: red and blue swapped (BGR) gave the pick 3.95 points more, and the float file 4.40. YOLO26n float on the NPU got 42.4 mAP, its w8a8 file with the sigmoid first 30.7. YOLOX w8a8 gives byte for byte the same answers on QAIRT 2.46 and 2.50.

- `scores.log` is the output of `score.py`, `runs.log` and `container.log` are the board's own, `versions.log` has the files and versions.
- After the run I rewrote how `score.py` draws the pictures for the 95% interval, because the first way was too slow. The scores and the marks are the same in both versions.
- Before the run I tried the scripts on 40 of the pictures, on a computer's CPU. The marks were already committed.
- The answers themselves, 21 MB, aren't in the repo. `board_run.sh` makes them again in 8 minutes.
