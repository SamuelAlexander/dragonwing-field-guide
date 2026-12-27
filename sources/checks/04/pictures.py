"""The 20 test tensors for compare.py: bus.jpg and 19 late frames of car-highway.mp4 (dragonwing-yolo26-cpu-to-npu/test-data),
stretched to 640x640, RGB. Each comes as bytes (u8), and as floats from 0 to 1, channels last (f32). Needs numpy and opencv-python.

    python pictures.py YOLO26_REPO/test-data OUTPUT_FOLDER
"""
import sys
from pathlib import Path

import cv2
import numpy as np

data, out = Path(sys.argv[1]), Path(sys.argv[2])
cap, pictures = cv2.VideoCapture(str(data / "car-highway.mp4")), {"bus": cv2.imread(str(data / "bus.jpg"))}
for n in range(300, 449, 8):                                      # the 8-bit files were calibrated on frames 0 to 264
    cap.set(cv2.CAP_PROP_POS_FRAMES, n)
    pictures[f"highway{n}"] = cap.read()[1]
for kind in ("u8", "f32"):
    (out / kind).mkdir(parents=True, exist_ok=True)
for name, bgr in pictures.items():
    x = cv2.resize(bgr, (640, 640))[None, ..., ::-1]
    np.save(out / "u8" / f"{name}.npy", x.copy())
    np.save(out / "f32" / f"{name}.npy", (x / 255).astype(np.float32))
print(len(pictures), "pictures")
