"""The input tensors, made once so that every run gets the same bytes: python prepare.py LIST.txt JPEGS OUT_FOLDER [gray black stretch]

gray     keeps the shape, picture top left, the rest gray 114 (how YOLOX was trained, and how the train project feeds it)
black    the same on black (how IMSDK fills up the input)
stretch  squashed to 640x640 (how the 20 pictures of results/2026-12-27-board were made)
Each is one file, N x 640 x 640 x 3, bytes, RGB.
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

names, jpegs, out = Path(sys.argv[1]).read_text().split(), Path(sys.argv[2]), Path(sys.argv[3])


def tensor(bgr, way):
    if way == "stretch":
        return cv2.resize(bgr, (640, 640))[..., ::-1]
    h, w = bgr.shape[:2]
    r = min(640 / w, 640 / h)
    small = cv2.resize(bgr, (round(w * r), round(h * r)), interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR)
    pad = np.full((640, 640, 3), {"gray": 114, "black": 0}[way], np.uint8)
    pad[:small.shape[0], :small.shape[1]] = small
    return pad[..., ::-1]


def work(job):
    i, way = job
    np.load(out / f"{way}.npy", mmap_mode="r+")[i] = tensor(cv2.imread(str(jpegs / f"{int(names[i]):012d}.jpg")), way)


if __name__ == "__main__":
    ways = sys.argv[4:] or ["gray"]
    for way in ways:
        np.lib.format.open_memmap(out / f"{way}.npy", "w+", np.uint8, (len(names), 640, 640, 3)).flush()
    cv2.setNumThreads(1)
    with Pool(8) as pool:
        pool.map(work, [(i, w) for w in ways for i in range(len(names))], chunksize=16)
    print(len(names), "pictures,", ", ".join(ways), "OpenCV", cv2.__version__)
