"""Score the answers of detect.py: python score.py instances_val2017.json LIST.txt FOLDER_WITH_NPZ [ROUNDS]

Two views of the same answers:
  COCO      pycocotools, the way detectors are published: scores from 0.01, NMS per class at IoU 0.65, 100 boxes a picture at most
  app       what a program sees: scores from 0.4, NMS over all classes at IoU 0.45 (the rules of sources/checks/04/scores.py)
ROUNDS (default 500) is how often the pictures are drawn again for the 95% interval of the mAP difference.
"""
import contextlib
import io
import sys
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

APP = 0.4
with contextlib.redirect_stdout(io.StringIO()):
    truth = COCO(sys.argv[1])
ids = [int(i) for i in Path(sys.argv[2]).read_text().split()]
folder, rounds = Path(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 500
cats = sorted(truth.getCatIds())


def iou(a, b):
    lo, hi = np.maximum(a[:2], b[:, :2]), np.minimum(a[2:], b[:, 2:])
    both = np.clip(hi - lo, 0, None).prod(1)
    return both / ((a[2:] - a[:2]).prod() + (b[:, 2:] - b[:, :2]).prod(1) - both + 1e-9)


def nms(boxes, scores, groups, limit):
    order, keep = np.argsort(-scores, kind="stable"), []
    while len(order):
        i, order = order[0], order[1:]
        keep.append(i)
        if len(order):
            order = order[~((iou(boxes[i], boxes[order]) >= limit) & (groups[order] == groups[i]))]
    return np.array(keep, int)


def load(run):
    """Per picture (boxes in the picture's own pixels, scores, classes)."""
    d = np.load(folder / f"{run}.npz")
    assert int(d["pictures"]) == len(ids), run
    where, boxes, scores, classes = d["picture"], d["boxes"], d["scores"], d["classes"].astype(int)
    out = []
    for n, i in enumerate(ids):
        w, h = truth.imgs[i]["width"], truth.imgs[i]["height"]
        k = where == n
        sx, sy = (640 / w, 640 / h) if "stretch" in run else (min(640 / w, 640 / h),) * 2
        out.append((np.clip(boxes[k] / [sx, sy, sx, sy], 0, [w, h, w, h]), scores[k], classes[k]))
    return out


def as_coco(answers):
    return [{"image_id": i, "category_id": cats[c], "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]], "score": float(s)}
            for i, (boxes, scores, classes) in zip(ids, answers) for b, s, c in zip(boxes.tolist(), scores, classes)]


def coco_view(answers):
    out = []
    for b, s, c in answers:
        k = nms(b, s, c, 0.65)[:100]
        out.append((b[k], s[k], c[k]))
    return out


def app_view(answers):
    out = []
    for b, s, c in answers:
        k = s >= APP
        b, s, c = b[k], s[k], c[k]
        k = nms(b, s, np.zeros(len(c)), 0.45)
        out.append((b[k], s[k], c[k]))
    return out


def evaluate(answers):
    with contextlib.redirect_stdout(io.StringIO()):
        e = COCOeval(truth, truth.loadRes(as_coco(answers)), "bbox")
        e.params.imgIds = ids
        e.evaluate()
        e.accumulate()
        e.summarize()
    return e


def person_ap(e):
    p = e.eval["precision"][:, :, 0, 0, 2]
    return p[p > -1].mean() * 100


def counts(e):
    """Hits, wrong boxes and objects at IoU 0.5, for all sizes, small, medium and large. Crowd regions don't count."""
    n, out = len(ids), []
    for a in range(4):
        hit = wrong = objects = 0
        for k in range(len(cats)):
            for im in e.evalImgs[(k * 4 + a) * n:(k * 4 + a + 1) * n]:
                if im:
                    use = ~im["dtIgnore"][0].astype(bool)
                    hit += int((im["dtMatches"][0][use] > 0).sum())
                    wrong += int((im["dtMatches"][0][use] == 0).sum())
                    objects += int((np.array(im["gtIgnore"]) == 0).sum())
        out.append((hit, wrong, objects))
    return out


def agree(ref, other):
    """The rules of scores.py: each box of the reference, best score first, looks for a box with IoU 0.5, first of the same class."""
    n = found = flipped = extra = sure = sure_found = 0
    for (rb, rs, rc), (ob, os_, oc) in zip(ref, other):
        hits = set()
        for b, s, c in zip(rb, rs, rc):
            near = [j for j in np.flatnonzero(iou(b, ob) >= 0.5) if j not in hits] if len(ob) else []
            same = [j for j in near if oc[j] == c]
            pick = (same or near or [None])[0]
            n, sure = n + 1, sure + (s >= 0.5)
            if pick is not None:
                hits.add(pick)
                found, flipped = found + (pick in same), flipped + (pick not in same)
                sure_found += (s >= 0.5) and pick in same
        extra += len(ob) - len(hits)
    return n, found, flipped, extra, sure, sure_found


def prepare_map(e):
    """Per class: objects per picture, and every box, best score first, with its picture, hit and ignore flags per IoU."""
    n, out = len(ids), []
    for k in range(len(cats)):
        ims = e.evalImgs[k * 4 * n:(k * 4 + 1) * n]
        objects = np.array([(np.array(im["gtIgnore"]) == 0).sum() if im else 0 for im in ims])
        some = [(j, im) for j, im in enumerate(ims) if im and len(im["dtScores"])]
        if not some:
            out.append((objects, None, None, None))
            continue
        order = np.argsort(-np.concatenate([im["dtScores"] for _, im in some]), kind="mergesort")
        where = np.concatenate([np.full(len(im["dtScores"]), j) for j, im in some])[order]
        hit = np.concatenate([im["dtMatches"] for _, im in some], 1)[:, order] > 0
        use = ~np.concatenate([im["dtIgnore"] for _, im in some], 1)[:, order].astype(bool)
        out.append((objects, where, hit & use, ~hit & use))
    return out


def fast_map(prepared, times):
    """mAP when picture j is drawn times[j] times. The sums of COCOeval.accumulate, for all sizes and 100 boxes."""
    points, per_class = np.linspace(0, 1, 101), []
    for objects, where, hit, wrong in prepared:
        total = int((objects * times).sum())
        if not total:
            continue
        if where is None:
            per_class += [0.0] * 10                                      # a class without any box counts at every IoU, like the others
            continue
        w = times[where]
        tp, fp = np.cumsum(hit * w, 1), np.cumsum(wrong * w, 1)
        recall, precision = tp / total, tp / (tp + fp + np.spacing(1))
        precision = np.maximum.accumulate(precision[:, ::-1], 1)[:, ::-1]
        for r, p in zip(recall, precision):
            at = np.searchsorted(r, points, side="left")
            per_class.append(np.where(at < len(p), p[np.minimum(at, len(p) - 1)], 0).mean())
    return 100 * float(np.mean(per_class))


objects = sum(1 for a in truth.loadAnns(truth.getAnnIds(imgIds=ids)) if not a["iscrowd"])
print(f"COCO val2017, {len(ids)} pictures, {objects} objects without the crowd regions\n")
runs = [r for r in ("yolox_float_cpu", "yolox_w8a8_cpu", "yolox_w8a8_htp", "yolox_w8a8_htp250", "yolox_float_htp250", "yolox_w8a8_htp_black",
                    "yolox_w8a8_htp_stretch", "yolox_float_cpu_bgr", "yolox_w8a8_htp_bgr", "yolo26n_float_cpu", "yolo26n_float_htp",
                    "yolo26n_sigmoid_w8a8_cpu", "yolo26n_sigmoid_w8a8_htp") if (folder / f"{r}.npz").exists()]
evals, apps = {}, {}
print(f"{'# COCO view':28}{'mAP':>7}{'AP50':>7}{'AP75':>7}{'small':>7}{'medium':>7}{'large':>7}{'AR100':>7}{'person':>8}")
for r in runs:
    a = load(r)
    evals[r], apps[r] = evaluate(coco_view(a)), app_view(a)
    s = evals[r].stats * 100
    print(f"{r:28}{s[0]:7.1f}{s[1]:7.1f}{s[2]:7.1f}{s[3]:7.1f}{s[4]:7.1f}{s[5]:7.1f}{s[8]:7.1f}{person_ap(evals[r]):8.1f}")

print(f"\n{'# app view, from 0.4':28}{'boxes':>7}{'recall':>8}{'precision':>11}{'recall small':>14}{'medium':>8}{'large':>7}")
seen = {}
for r in runs:
    c = counts(evaluate(apps[r]))
    seen[r] = 100 * c[0][0] / c[0][2], 100 * c[0][0] / (c[0][0] + c[0][1])
    print(f"{r:28}{sum(len(a[1]) for a in apps[r]):7}{seen[r][0]:8.1f}{seen[r][1]:11.1f}{100 * c[1][0] / c[1][2]:14.1f}{100 * c[2][0] / c[2][2]:8.1f}{100 * c[3][0] / c[3][2]:7.1f}")

print("\n# agreement, boxes from 0.4, IoU 0.5")
shares = {}
for ref, other in (("yolox_float_cpu", "yolox_w8a8_cpu"), ("yolox_float_cpu", "yolox_w8a8_htp"), ("yolox_w8a8_cpu", "yolox_w8a8_htp"),
                   ("yolox_float_cpu", "yolox_float_htp250"), ("yolox_float_cpu", "yolox_w8a8_htp250"), ("yolox_w8a8_htp", "yolox_w8a8_htp250"),
                   ("yolo26n_float_cpu", "yolo26n_float_htp"), ("yolo26n_float_cpu", "yolo26n_sigmoid_w8a8_cpu"),
                   ("yolo26n_float_cpu", "yolo26n_sigmoid_w8a8_htp"), ("yolo26n_sigmoid_w8a8_cpu", "yolo26n_sigmoid_w8a8_htp")):
    if ref in apps and other in apps:
        n, found, flipped, extra, sure, sure_found = agree(apps[ref], apps[other])
        shares[ref, other] = 100 * found / n, 100 * extra / n
        print(f"{other} finds {found} of {n} boxes of {ref} with the same class ({100 * found / n:.1f}%), {flipped} with another class, {extra} extra "
              f"({100 * extra / n:.1f}%); of its {sure} boxes from 0.5: {sure_found} ({100 * sure_found / max(sure, 1):.1f}%)")

print(f"\n# mAP lost, with the 95% interval from {rounds} draws of the pictures")
pairs = [(a, b) for a, b in (("yolox_float_cpu", "yolox_w8a8_htp"), ("yolox_w8a8_cpu", "yolox_w8a8_htp"), ("yolox_float_cpu", "yolox_float_htp250"),
                             ("yolox_w8a8_htp_bgr", "yolox_w8a8_htp"), ("yolox_float_cpu_bgr", "yolox_float_cpu"), ("yolox_float_cpu_bgr", "yolox_w8a8_htp_bgr"),
                             ("yolox_w8a8_htp", "yolox_w8a8_htp_stretch"), ("yolo26n_float_cpu", "yolo26n_float_htp"),
                             ("yolo26n_float_cpu", "yolo26n_sigmoid_w8a8_htp"), ("yolo26n_float_htp", "yolox_w8a8_htp"),
                             ("yolo26n_float_htp", "yolox_w8a8_htp_bgr")) if a in evals and b in evals]
lost, rng = {}, np.random.default_rng(20261227)
draws = [np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids)) for _ in range(rounds)]
drawn = {}
for r in sorted({x for pair in pairs for x in pair}):
    ready = prepare_map(evals[r])
    assert abs(fast_map(ready, np.ones(len(ids), int)) - evals[r].stats[0] * 100) < 0.02, "fast_map must equal pycocotools"
    drawn[r] = np.array([fast_map(ready, d) for d in draws])
for a, b in pairs:
    lost[a, b] = (evals[a].stats[0] - evals[b].stats[0]) * 100
    lo, hi = np.percentile(drawn[a] - drawn[b], [2.5, 97.5]) if rounds else (float("nan"),) * 2
    print(f"{a} minus {b}: {lost[a, b]:.2f} points ({lo:.2f} to {hi:.2f})")

if {"yolox_float_cpu", "yolox_w8a8_cpu", "yolox_w8a8_htp"} <= set(runs):
    f, c, h = "yolox_float_cpu", "yolox_w8a8_cpu", "yolox_w8a8_htp"
    print("\n# the marks of MARKS.md, YOLOX w8a8 on the NPU")
    for name, ok, said in (
            ("0 the test itself: float on the CPU gets 36 to 42 mAP", 36 <= evals[f].stats[0] * 100 <= 42, f"{evals[f].stats[0] * 100:.1f}"),
            ("1 mAP: at most 3.5 points under float", lost[f, h] <= 3.5, f"{lost[f, h]:.2f}"),
            ("2 recall from 0.4: at most 3 points under float", seen[f][0] - seen[h][0] <= 3, f"{seen[f][0] - seen[h][0]:.2f}"),
            ("2 precision from 0.4: at most 3 points under float", seen[f][1] - seen[h][1] <= 3, f"{seen[f][1] - seen[h][1]:.2f}"),
            ("3 boxes of float found, same class: 90% or more", shares[f, h][0] >= 90, f"{shares[f, h][0]:.1f}%"),
            ("3 extra boxes: 10% or fewer", shares[f, h][1] <= 10, f"{shares[f, h][1]:.1f}%"),
            ("4 mAP against the same file on the CPU: at most 1 point under", lost[c, h] <= 1, f"{lost[c, h]:.2f}"),
            ("4 boxes of the same file on the CPU found, same class: 90% or more", shares[c, h][0] >= 90, f"{shares[c, h][0]:.1f}%")):
        print(f"{'pass' if ok else 'FAIL'}  {name}: {said}")
