"""What the detections look like, from the answers outputs.py saved on the board. Runs on any computer with numpy.

    python scores.py FOLDER_WITH_NPZ

For each picture it takes the boxes of the float file on the CPU over 0.4 as the truth, and looks for each in the other runs:
the same class, IoU 0.5 or more, the highest score that fits.
"""
import sys
from pathlib import Path

import numpy as np

COCO = {0: "person", 2: "car", 5: "bus", 7: "truck"}
folder = Path(sys.argv[1])


def load(run):
    d = np.load(folder / f"{run}.npz")
    return {p: (d[f"{p}/boxes"][0], d[f"{p}/scores"][0], d[f"{p}/classes"][0].astype(int)) for p in sorted({k.split("/")[0] for k in d})}


def iou(a, b):
    lo, hi = np.maximum(a[:2], b[:, :2]), np.minimum(a[2:], b[:, 2:])
    both = np.clip(hi - lo, 0, None).prod(1)
    return both / ((a[2:] - a[:2]).prod() + (b[:, 2:] - b[:, :2]).prod(1) - both + 1e-9)


def detections(boxes, scores, classes, least):
    """Greedy, over all classes. Of equal scores the first in the list wins."""
    left, kept = [i for i in np.argsort(-scores, kind="stable") if scores[i] >= least], []
    while left:
        i = left.pop(0)
        kept.append((boxes[i], float(scores[i]), int(classes[i])))
        if left:
            left = [j for j, o in zip(left, iou(boxes[i], boxes[left])) if o < 0.45]
    return kept


def table(truth_run, runs):
    truth = {p: detections(*v, 0.4) for p, v in load(truth_run).items()}
    print(f"\n# truth: {truth_run}, {sum(map(len, truth.values()))} boxes over 0.4 in {len(truth)} pictures")
    for run in runs:
        got = load(run)
        found, flipped, extra, off, n = 0, 0, 0, [], 0
        for p, v in got.items():
            mine = detections(*v, 0.4)
            n += len(truth[p])
            hits = set()
            for box, score, cls in truth[p]:
                o = iou(box, np.array([m[0] for m in mine])) if mine else np.zeros(0)
                near = [i for i in np.flatnonzero(o >= 0.5) if i not in hits]
                same = [i for i in near if mine[i][2] == cls]
                pick = (same or near or [None])[0]
                if pick is not None:
                    hits.add(pick)
                    found += pick in same
                    flipped += pick not in same
                    off += [abs(mine[pick][1] - score)] * (pick in same)
            extra += len(mine) - len(hits)
        every = np.concatenate([v[1] for v in got.values()])
        print(f"{run:28} pictures {len(got):2}  found {found:3} of {n:3}  other class {flipped:2}  extra {extra:4}  highest score {every.max():.3f}  "
              f"over 0.5: {(every > 0.5 + 1e-6).sum():5}  different scores {len(np.unique(every)):6}  score off by {np.mean(off) if off else float('nan'):.3f} on average")
        if "bus" in got:
            print("    bus.jpg:", ", ".join(f"{COCO.get(c, c)} {s:.2f}" for _, s, c in detections(*got["bus"], 0.4)[:12]))


table("yolo26n_float_cpu", ["yolo26n_float_cpu", "yolo26n_float_htp"] + [f"yolo26n_{w}_w8a8_{b}" for w in ("old", "join", "sigmoid") for b in ("cpu", "htp")])
table("yolox_float_cpu", ["yolox_float_cpu", "yolox_float_htp", "yolox_w8a8_cpu", "yolox_w8a8_htp"])
