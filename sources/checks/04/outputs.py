"""Save what a model answers, for scores.py: python3 outputs.py MODEL.tflite cpu|htp OUT.npz INPUT.npy [INPUT.npy ...]"""
import sys
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter, load_delegate

path, backend, out = sys.argv[1:4]
npu = [load_delegate("/usr/lib/libQnnTFLiteDelegate.so", options={"backend_type": "htp"})] if backend == "htp" else []
net = Interpreter(path, experimental_delegates=npu, num_threads=8)
net.allocate_tensors()
answers = {}
for name in sys.argv[4:]:
    net.set_tensor(net.get_input_details()[0]["index"], np.load(name))
    net.invoke()
    for what, d in zip(("boxes", "scores", "classes"), net.get_output_details()):
        v, (scale, zero) = net.get_tensor(d["index"]), d["quantization"]
        answers[f"{Path(name).stem}/{what}"] = (v.astype(np.float32) - zero) * np.float32(scale) if scale else v
np.savez_compressed(out, **answers)
