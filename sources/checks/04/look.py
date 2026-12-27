"""The bytes themselves, and who ran what: python3 look.py, next to m/, in/ and whole_graph.py (chapter 2, as printed)"""
import sys
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter, load_delegate
from whole_graph import whole_graph


def run(name, x, options):
    npu = [load_delegate("libQnnTFLiteDelegate.so", options={"backend_type": "htp", **options})] if options is not None else []
    net = Interpreter(f"m/{name}.tflite", experimental_delegates=npu, num_threads=8)
    net.allocate_tensors()
    net.set_tensor(net.get_input_details()[0]["index"], x)
    net.invoke()
    d = net.get_output_details()[0]
    v, (scale, zero) = net.get_tensor(d["index"]).astype(np.float64), d["quantization"]
    return (v - zero) * scale if scale else v, whole_graph(net)


ramp, scores = np.load("in/ramp.npy"), np.load("in/scores.npy")
for label, options in (("CPU", None), ("NPU, mode not set", {}), ("NPU, mode 1", {"htp_performance_mode": "1"})):
    print(f"# {label}")
    y, whole = run("bytes", ramp, options)
    pairs = {int(b): sorted(set(y[ramp == b].round(6).tolist())) for b in range(256)}
    ones = [b for b, v in pairs.items() if len(v) == 1 and abs(v[0] - 1) < 0.001]
    print(f"bytes: in one block {whole}. 0 -> {pairs[0]}, 1 -> {pairs[1]}, 2 -> {pairs[2]}, 128 -> {pairs[128]}, 255 -> {pairs[255]}; {len(ones)} of 256 byte values come out as 1")
    y, whole = run("picture_cast", ramp, options)
    print(f"picture_cast: in one block {whole}. {len(np.unique(y))} different values, {y.min():.4f} to {y.max():.4f}")
    for name in ("class_cast", "class_int", "class_bytes"):
        y, whole = run(name, scores, options)
        print(f"{name}: in one block {whole}. classes {y[0, :8].astype(int).tolist()} ..., {len(np.unique(y))} different")
if "--small" not in sys.argv:
    print("# whole_graph on the bigger files, on the NPU")
    for name, x in (("yolox_w8a8", "u8/bus"), ("yolox_float", "f32/bus"), ("yolo26n_float", "f32/bus"), ("yolo26n_old_w8a8", "bus_nchw/bus"),
                    ("yolo26n_join_w8a8", "f32/bus"), ("yolo26n_sigmoid_w8a8", "f32/bus")):
        print(f"{name}: in one block {run(name, np.load(f'in/{x}.npy'), {})[1]}")
