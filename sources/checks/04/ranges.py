"""What can a .tflite hold inside? Runs on a computer's CPU, no board needed. Needs numpy, opencv-python and ai-edge-litert.

    python ranges.py scales  MODEL.tflite PICTURE          # 8-bit file: every join (CONCATENATION) of three or more parts, and the outputs
    python ranges.py largest MODEL.tflite PICTURE... [--bgr255]   # float file: the largest value in any tensor, against 65,504

A picture is a .jpg or VIDEO.mp4@FRAME. It is fitted at the top left on black, RGB from 0 to 1 (--bgr255: BGR from 0 to 255).
Plain kernels, no XNNPACK, so that every tensor in between can be read back.
"""
import hashlib, sys
from pathlib import Path
import cv2, numpy as np
from ai_edge_litert.interpreter import Interpreter, OpResolverType

LIMIT = 65504                                              # the largest 16-bit float


def picture(name):
    if "@" not in name: return cv2.imread(name)
    clip, n = name.split("@"); cap = cv2.VideoCapture(clip); cap.set(cv2.CAP_PROP_POS_FRAMES, int(n)); return cap.read()[1]


def feed(net, im, bgr255):
    d = net.get_input_details()[0]; s = list(d["shape"]); nchw = len(s) == 4 and s[1] == 3
    h, w = s[2:] if nchw else s[1:3]; r = min(w / im.shape[1], h / im.shape[0])
    a = cv2.resize(im, (int(im.shape[1] * r), int(im.shape[0] * r)), interpolation=cv2.INTER_AREA)
    x = np.zeros((h, w, 3), np.uint8); x[:a.shape[0], :a.shape[1]] = a
    x = x.astype(np.float32) if bgr255 else x[..., ::-1].astype(np.float32) / 255
    if nchw: x = x.transpose(2, 0, 1)
    if d["dtype"] != np.float32:
        q, z = d["quantization"]; i = np.iinfo(d["dtype"]); x = np.clip(np.round(x / q + z), i.min, i.max)
    net.set_tensor(d["index"], x[None].astype(d["dtype"])); net.invoke()


args = [a for a in sys.argv[1:] if a != "--bgr255"]; mode, model, pictures = args[0], args[1], args[2:]
net = Interpreter(model, experimental_preserve_all_tensors=True, num_threads=4, experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
net.allocate_tensors(); ops = net._get_ops_details(); info = {t["index"]: t for t in net.get_tensor_details()}
print(f"# {mode} {Path(model).name} sha256 {hashlib.sha256(Path(model).read_bytes()).hexdigest()[:16]} pictures {[Path(p).name for p in pictures]}")


def row(tag, k):
    t = info[k]; q, z = t["quantization"]; v = net.get_tensor(k)
    if not q or t["dtype"] == np.float32: return print(f"  {tag:4} {list(map(int, t['shape']))} {t['dtype'].__name__}: seen {v.min():.4f} to {v.max():.4f}, {len(np.unique(v))} different values")
    i = np.iinfo(t["dtype"]); f = lambda n: (float(n) - z) * q
    print(f"  {tag:4} {list(map(int, t['shape']))} {t['dtype'].__name__}: step {q:.4f}, can hold {f(i.min):.4f} to {f(i.max):.4f}, seen {f(v.min()):.4f} to {f(v.max()):.4f}")


if mode == "scales":
    feed(net, picture(pictures[0]), "--bgr255" in sys.argv)
    last = max((n for n, o in enumerate(ops) if o["op_name"] == "LOGISTIC"), default=-1)
    for n, o in enumerate(ops):
        if o["op_name"] == "CONCATENATION" and len(o["inputs"]) >= 3 and len(info[o["outputs"][0]]["shape"]) == 3 or n == last:
            print(o["op_name"]); [row("in", k) for k in o["inputs"]]; [row("out", k) for k in o["outputs"]]
    print("OUTPUTS, and the 8-bit tensor behind each")
    made = {k: o for o in ops for k in o["outputs"]}
    for d in net.get_output_details():
        row(d["name"], d["index"]); o = made[d["index"]]
        if o["op_name"] == "DEQUANTIZE": row("from", o["inputs"][0])
else:
    top = {}
    for p in pictures:
        feed(net, picture(p), "--bgr255" in sys.argv)
        for o in ops:
            for k in o["outputs"]:
                v = net.get_tensor(k)
                if v.dtype == np.float32 and v.size: top[k] = max(top.get(k, (0,))[0], float(np.abs(v).max())), o["op_name"], list(map(int, v.shape))
    best = max(top.values(), key=lambda t: t[0])
    print(f"  {len(ops)} operations, {len(pictures)} pictures: largest value {best[0]:.1f} ({best[1]} {best[2]}), "
          f"{sum(t[0] > LIMIT for t in top.values())} of {len(top)} tensors over {LIMIT}, {sum(not np.isfinite(t[0]) for t in top.values())} not finite")
