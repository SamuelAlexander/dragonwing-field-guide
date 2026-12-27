"""Does the NPU answer like the CPU? python3 compare.py MODEL.tflite INPUT.npy [INPUT.npy ...]
Each .npy is the exact input tensor your app feeds the model. On a computer without the NPU, add --cpu-only to test the script."""
import sys
import numpy as np
from ai_edge_litert.interpreter import Interpreter, load_delegate

NEAR, SHARE, CORR, SURE = 0.05, 0.01, 0.999, 0.4      # pass marks: write yours down BEFORE you run it
model, *files = [a for a in sys.argv[1:] if a != "--cpu-only"]
npu = [] if "--cpu-only" in sys.argv else [load_delegate("libQnnTFLiteDelegate.so", options={"backend_type": "htp"})]

def run(delegates):
    net = Interpreter(model, experimental_delegates=delegates, num_threads=8)
    net.allocate_tensors()
    outs = net.get_output_details()
    answers = [[] for _ in outs]
    for name in files:
        net.set_tensor(net.get_input_details()[0]["index"], np.load(name))
        net.invoke()
        for d, seen in zip(outs, answers):
            v, (scale, zero) = net.get_tensor(d["index"]).astype(np.float64), d["quantization"]
            seen.append((v - zero) * scale if scale else v)
    return outs, [np.stack(a) for a in answers] if files else []

(outs, cpu), (_, other) = run([]), run(npu)
is_class = [np.issubdtype(d["dtype"], np.integer) and not d["quantization"][0] for d in outs]
bad = 0
for d, a, b, whole in zip(outs, cpu, other, is_class):
    if whole:      # class numbers: they mean nothing where the score is low
        scores = next((s for s, w in zip(cpu, is_class) if not w and s.shape == a.shape), None)
        sure = np.ones(a.shape, bool) if scores is None else scores > SURE
        wrong = int((a != b)[sure].sum())
        ok = sure.any() and wrong <= SHARE * sure.sum()
        said = f"{wrong} of {sure.sum()} class numbers differ" + ("" if scores is None else f", where the score is over {SURE}")
    else:
        far = np.abs(a - b) > NEAR * (np.ptp(a) or 1.0)
        corr = np.corrcoef(a.ravel(), b.ravel())[0, 1] if np.ptp(a) and np.ptp(b) else float(np.allclose(a, b))
        ok = np.isfinite(b).all() and far.mean() <= SHARE and corr >= CORR
        said = (f"CPU {a.min():.3f} to {a.max():.3f}  NPU {b.min():.3f} to {b.max():.3f}  off by over {NEAR:.0%}: {far.mean():.2%}  "
                f"correlation {corr:.5f}  worst input {files[np.abs(a - b).reshape(len(a), -1).mean(1).argmax()]}")
    print(f"{'pass' if ok else 'FAIL'}  {d['name']}  {said}")
    bad += not ok
sys.exit(f"{bad} of {len(cpu)} outputs failed" if bad or not cpu else 0)
