"""Run a detector over all tensors and keep every candidate with a score of 0.01 or more: python detect.py MODEL.tflite cpu|htp TENSORS.npy OUT.npz [--bgr]"""
import sys
import time

import numpy as np
from ai_edge_litert.interpreter import Interpreter, load_delegate

model, backend, tensors, out = sys.argv[1:5]
FLOOR = 0.01
npu = [load_delegate("libQnnTFLiteDelegate.so", options={"backend_type": "htp", "htp_performance_mode": "1"})] if backend == "htp" else []
net = Interpreter(model, experimental_delegates=npu, num_threads=8)
net.allocate_tensors()
door, details = net.get_input_details()[0], net.get_output_details()
pictures = np.load(tensors, mmap_mode="r")


def role(d):
    if len(d["shape"]) == 3:
        return "boxes"
    return "classes" if np.issubdtype(d["dtype"], np.integer) and not d["quantization"][0] or "class" in d["name"] else "scores"


roles = {role(d): d for d in details}
assert len(roles) == 3, [(d["name"], d["shape"], d["dtype"]) for d in details]


def answer(what):
    d = roles[what]
    v, (scale, zero) = net.get_tensor(d["index"])[0], d["quantization"]
    return (v.astype(np.float32) - zero) * np.float32(scale) if scale else v


kept, spent, start = {"picture": [], "boxes": [], "scores": [], "classes": []}, 0.0, time.time()
for i in range(len(pictures)):
    x = np.asarray(pictures[i:i + 1])
    if "--bgr" in sys.argv:
        x = x[..., ::-1].copy()
    if door["dtype"] != np.uint8:
        x = (x / 255).astype(np.float32)
    net.set_tensor(door["index"], x)
    t = time.perf_counter()
    net.invoke()
    spent += time.perf_counter() - t
    scores = answer("scores")
    sure = scores >= FLOOR
    kept["picture"].append(np.full(sure.sum(), i, np.int32))
    kept["boxes"].append(answer("boxes")[sure].astype(np.float32))
    kept["scores"].append(scores[sure].astype(np.float32))
    kept["classes"].append(answer("classes")[sure].astype(np.uint8))
np.savez_compressed(out, pictures=len(pictures), **{k: np.concatenate(v) for k, v in kept.items()})
print(f"{model} {backend} {tensors} {' '.join(sys.argv[5:])}: {len(pictures)} pictures, {sum(map(len, kept['scores']))} candidates over {FLOOR}, "
      f"input {door['dtype'].__name__}, {spent / len(pictures) * 1000:.2f} ms a picture in invoke (CPU clock not pinned, not a benchmark), {time.time() - start:.0f} s in all")
