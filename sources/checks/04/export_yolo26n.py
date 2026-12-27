"""YOLO26n in w8a8, twice from the same weights and the same 26 calibration pictures:

    join      the class scores of the three grids are joined, then go through the sigmoid (how the zoo exports it)
    sigmoid   sigmoid first, join afterwards (the fix in chapter 4)

The AI Hub part is the script printed in chapter 2, read out of the chapter, with the size and the output names changed.
Needs qai-hub-models 0.59.0 with ultralytics 8.4.45, an AI Hub account, and yolo26n.pt in the current folder.

    python export_yolo26n.py join|sigmoid YOLO26_REPO/test-data GAZE_REPO/test-data OUTPUT_FOLDER

The two test-data folders are in dragonwing-yolo26-cpu-to-npu and dragonwing-gaze-attention. bus.jpg is left out of the calibration on purpose.
"""
import functools
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from qai_hub_models.models._shared.ultralytics import detect_patches
from qai_hub_models.models.yolo26_det.model import Yolo26Detector

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from printed import printed  # noqa: E402

way, yolo, gaze, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])


def picture(bgr):
    """Stretched to 640x640, RGB from 0 to 1, channels first."""
    return (cv2.resize(bgr, (640, 640))[..., ::-1].astype(np.float32) / 255).transpose(2, 0, 1)[None]


def frames_of(clip, numbers):
    cap = cv2.VideoCapture(str(clip))
    for n in numbers:
        cap.set(cv2.CAP_PROP_POS_FRAMES, n)
        ok, bgr = cap.read()
        assert ok, (clip, n)
        yield picture(bgr)


frames = [*frames_of(yolo / "car-highway.mp4", range(0, 288, 24)),            # 12, the tests use later frames
          *frames_of(gaze / "desk-worker.mp4", range(0, 288, 48)),            # 6
          *frames_of(gaze / "face-closeup.mp4", (0, 90, 180)),                # 3
          *(picture(cv2.imread(str(p))) for p in sorted(gaze.glob("portrait-*.jpg")))]     # 5
assert len(frames) == 26, len(frames)

model = Yolo26Detector.from_pretrained("yolo26n.pt").eval()
if way == "sigmoid":
    head, after_join = model.model.model[-1], detect_patches.patched_ultryaltics_det_head_inference

    def before_join(self, boxes, scores, feats=None):
        flat = [s.sigmoid().flatten(2) for s in scores]
        boxes, joined = after_join(self, boxes, scores, feats)
        assert torch.equal(joined, torch.cat(flat, 2)), "the two ways must give the same float answer"
        return boxes, torch.cat(flat, 2)

    # the zoo's forward looks the function up in its own module
    detect_patches.patched_ultryaltics_det_head_inference = before_join
    head._inference = functools.partial(before_join, head)

code = printed("raw_compile")
for old, new in (("544, 960", "640, 640"), ("--output_names density", "--output_names boxes,scores,class_idx")):
    assert old in code
    code = code.replace(old, new)
out.mkdir(parents=True, exist_ok=True)
os.chdir(out)
exec(compile(code, "chapter 2", "exec"), {"model": model, "frames": frames})
Path("model_w8a8.tflite").rename(f"yolo26n_{way}_w8a8.tflite")
