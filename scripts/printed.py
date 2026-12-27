"""Write a script to a file exactly as a chapter prints it, so the text and the test can't drift apart.

    python3 scripts/printed.py time_model FOLDER     # chapter 3
    python3 scripts/printed.py compare FOLDER        # chapter 4
    python3 scripts/printed.py whole_graph FOLDER    # chapter 2, a function
    python3 scripts/printed.py raw_compile FOLDER    # chapter 2, needs `model` and `frames`, see sources/checks/04/export_yolo26n.py
"""
import re
import sys
from pathlib import Path

DOCS = Path(__file__).resolve().parent.parent / "docs"
BLOCKS = {"time_model": ("03-how-fast.md", '"""Time a .tflite'), "compare": ("04-right-answers.md", '"""Does the NPU answer'),
          "raw_compile": ("02-will-my-model-run.md", "import qai_hub as hub\nimport torch\n\ndevice"),
          "whole_graph": ("02-will-my-model-run.md", "def whole_graph(net)")}


def printed(name):
    chapter, start = BLOCKS[name]
    found = [b for b in re.findall(r"^```python\n(.*?)^```$", (DOCS / chapter).read_text(), re.S | re.M) if b.startswith(start)]
    assert len(found) == 1, f"{len(found)} blocks start with {start!r} in {chapter}"
    return found[0]


if __name__ == "__main__":
    out = Path(sys.argv[2]) / f"{sys.argv[1]}.py"
    out.write_text(printed(sys.argv[1]))
    print(out)
