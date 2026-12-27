"""Tiny graphs for the "all zeros" question of chapter 4: bytes cast to float inside the graph, and the ways around it.
Fixed numbers, nothing trained. Needs onnx, qai-hub and an AI Hub account.

    python export_cast.py OUTPUT_FOLDER

    bytes         bytes in, cast to float, out
    picture_cast  bytes in, cast to float, times 1/255, an 8-bit convolution           (the form that failed me)
    picture_io    float in, the same convolution, --quantize_io --quantize_io_type uint8     (fix 1)
    class_cast    scores in, ArgMax, cast to bytes, cast to float                       (the form that failed me)
    class_int     scores in, ArgMax, cast from the integer to float                     (fix 2)
    class_bytes   scores in, ArgMax, cast to bytes, bytes out                           (fix 2, the other way)
"""
import sys
from pathlib import Path

import numpy as np
import onnx
import qai_hub as hub
from onnx import TensorProto as T
from onnx import helper, numpy_helper

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
node = helper.make_node
PICTURE, SCORES = [1, 3, 64, 64], [1, 256, 80]


def save(name, nodes, i, o, **weights):
    graph = helper.make_graph(nodes, name, [helper.make_tensor_value_info("x", *i)], [helper.make_tensor_value_info("y", *o)],
                              [numpy_helper.from_array(np.asarray(v), k) for k, v in weights.items()])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, out / f"{name}.onnx")


def conv(start):
    """An 8-bit 3x3 convolution from 3 channels to 4, all weights positive, so only an input of zeros gives zeros."""
    rng = np.random.default_rng(0)
    w = rng.integers(1, 128, (4, 3, 3, 3)).astype(np.int8)
    top = float(w.astype(float).sum((1, 2, 3)).max() * 0.001)                       # the output for an all-white picture
    return [node("QuantizeLinear", [start, "in_scale", "zero"], ["xq"]), node("DequantizeLinear", ["xq", "in_scale", "zero"], ["xd"]),
            node("DequantizeLinear", ["w", "w_scale", "w_zero"], ["wd"]),
            node("Conv", ["xd", "wd"], ["c"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
            node("QuantizeLinear", ["c", "out_scale", "zero"], ["cq"]), node("DequantizeLinear", ["cq", "out_scale", "zero"], ["y"])], dict(
        w=w, w_scale=np.float32(0.001), w_zero=np.int8(0), in_scale=np.float32(1 / 255), zero=np.uint8(0), out_scale=np.float32(top / 255))


nodes, weights = conv("small")
save("bytes", [node("Cast", ["x"], ["y"], to=T.FLOAT)], (T.UINT8, PICTURE), (T.FLOAT, PICTURE))
save("picture_cast", [node("Cast", ["x"], ["f"], to=T.FLOAT), node("Mul", ["f", "k"], ["small"]), *nodes],
     (T.UINT8, PICTURE), (T.FLOAT, [1, 4, 64, 64]), k=np.float32(1 / 255), **weights)
nodes, weights = conv("x")
save("picture_io", nodes, (T.FLOAT, PICTURE), (T.FLOAT, [1, 4, 64, 64]), **weights)
top = node("ArgMax", ["x"], ["i"], axis=2, keepdims=0)
save("class_cast", [top, node("Cast", ["i"], ["b"], to=T.UINT8), node("Cast", ["b"], ["y"], to=T.FLOAT)], (T.FLOAT, SCORES), (T.FLOAT, SCORES[:2]))
save("class_int", [top, node("Cast", ["i"], ["y"], to=T.FLOAT)], (T.FLOAT, SCORES), (T.FLOAT, SCORES[:2]))
save("class_bytes", [top, node("Cast", ["i"], ["y"], to=T.UINT8)], (T.FLOAT, SCORES), (T.UINT8, SCORES[:2]))

# The test inputs: every byte value from 0 to 255, and scores whose winner is known and never class 0.
ramp = (np.arange(np.prod(PICTURE)) % 256).astype(np.uint8).reshape(PICTURE)
np.save(out / "ramp.npy", ramp)
rng = np.random.default_rng(1)
scores = rng.random(SCORES, np.float32) * 0.5
scores[0, np.arange(256), np.arange(256) % 79 + 1] = 0.9
np.save(out / "scores.npy", scores)

if "--no-submit" not in sys.argv:
    device = hub.Device("Dragonwing IQ-9075 EVK")
    jobs = {p.stem: hub.submit_compile_job(str(p), device=device, options="--target_runtime tflite" + (
        " --quantize_io --quantize_io_type uint8" if p.stem == "picture_io" else "")) for p in sorted(out.glob("*.onnx"))}
    for name, job in jobs.items():
        job.wait()
        model = job.get_target_model()
        print(name, job.get_status().code, job.get_status().message or "")
        if model:
            model.download(str(out / f"{name}.tflite"))
