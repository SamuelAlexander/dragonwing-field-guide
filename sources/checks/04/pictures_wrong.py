"""Test tensors for the two other float files that answer wrongly on QAIRT 2.46: heads (BGR, 0 to 255) and Face Attributes (RGB, 0 to 1).

    python pictures_wrong.py FOLDER_FROM_pictures.py GAZE_REPO/test-data
"""
import sys
from pathlib import Path

import cv2
import numpy as np

out, gaze = Path(sys.argv[1]), Path(sys.argv[2])
for kind in ("heads", "faces"):
    (out / kind).mkdir(exist_ok=True)
for name in ("bus", "highway300", "highway348", "highway396", "highway444"):
    np.save(out / "heads" / f"{name}.npy", np.load(out / "u8" / f"{name}.npy")[..., ::-1].astype(np.float32))
for p in sorted(gaze.glob("portrait-*.jpg")):                 # the middle square of each portrait
    im = cv2.imread(str(p))
    side = min(im.shape[:2])
    y, x = (im.shape[0] - side) // 2, (im.shape[1] - side) // 2
    face = cv2.resize(im[y:y + side, x:x + side], (128, 128), interpolation=cv2.INTER_AREA)
    np.save(out / "faces" / f"{p.stem}.npy", face[None, ..., ::-1].astype(np.float32) / 255)
