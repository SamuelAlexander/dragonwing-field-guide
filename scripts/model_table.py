"""Rebuild the model table in README.md from the tables in docs/02-will-my-model-run.md, so the two can't drift apart.
The README shows the best build of each model, chapter 2 shows every build.

    python3 scripts/model_table.py           # write it
    python3 scripts/model_table.py --check   # exit 1 if README.md is out of date
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHAPTER, README = ROOT / "docs/02-will-my-model-run.md", ROOT / "README.md"
START, END = "| Task | Model |", "\n\n"
TIMES = ("Default, ms", "Mode 1, ms")
KEY = ("Model", "Input, W x H", "Precision")
ORDER = ["Detection", "Pose", "Hands", "Segmentation", "Faces", "Depth", "Crowd density", "Image features", "Video features", "Optical flow"]
TASK = {"DM-Count": "Crowd density", "V-JEPA": "Video features", "DINOv2": "Image features", "Depth": "Depth", "YOLO26n-depth": "Depth",
        "YOLO26m-depth": "Depth", "Mask2Former": "Segmentation", "SEA-RAFT": "Optical flow", "Muse": "Language and vision",
        "HRNet pose": "Pose", "RTM": "Pose", "MediaPipe pose": "Pose", "MediaPipe hand": "Hands", "Hand-touch": "Hands"}
STATUS = {"yes": "same", "no": "**wrong**", "partly": "partly", "not checked": "not checked", "-": "not checked"}
RANK = ["same", "same, but", "partly", "differs", "not checked", "**wrong**"]     # the best answer first
MARKS = "†‡"


def task(section, name):
    if section == "Object detectors":
        return "Detection"
    if section == "Faces":
        return "Faces"
    if name.startswith("YOLO26") and "depth" not in name:
        return "Segmentation" if "segment" in name else "Pose"
    return next(t for start, t in TASK.items() if name.startswith(start))


def family(name):
    """Builds of the same network share the name before the comma. The two halves of V-JEPA 2 ViT-L are two networks."""
    return name if name.startswith("V-JEPA 2 ") else re.split(r", | \(trains", name)[0]


def plain(cell):
    return re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", cell)


def number(cell):
    m = re.match(r"[\d.,]+", plain(cell))
    return float(m[0].replace(",", "")) if m else None


def best(a, b):
    """A public number beats an unpublished number, and any number beats a dash."""
    rank = lambda c: 0 if number(c) is None else 2 if "](" in c else 1
    return a if rank(a) >= rank(b) else b


def tables():
    """Every table row of chapter 2 as (section, dict)."""
    section = head = None
    for line in CHAPTER.read_text().split("## Is my model on the list?")[1].split("## My model isn't on the list")[0].splitlines():
        if line.startswith("### "):
            section, head = line[4:], None
        cells = [c.strip() for c in line.strip().strip("|").split(" | ")] if line.startswith("|") else []
        if cells and cells[0] == "Model":
            head = cells
        elif head and cells and not cells[0].startswith("---"):
            assert len(cells) == len(head), f"{len(cells)} cells instead of {len(head)}: {line}"
            yield section, dict(zip(head, cells))


def rows():
    """Every build that ran on the board, with a row for each clock joined into a single row."""
    main = [(s, r) for s, r in tables() if "Default, ms" in r]
    detail = {(*(r[k] for k in KEY), r["Run"]): r for _, r in tables() if "Nodes on the NPU" in r}
    out = {}
    for section, r in main:
        if not r["Model"].startswith("Muse"):
            nodes = detail.pop((*(r[k] for k in KEY), r["Run"]))["Nodes on the NPU"]      # KeyError: the details table lacks this row
            if {r["Default, ms"], r["Mode 1, ms"], r["Same as the CPU?"], nodes} == {"-"}:
                continue                                                                  # it ran on the CPU only
        key = tuple(r[k] for k in KEY)
        if key in out and all("](" in r[c] for c in TIMES):
            out[key] = r | {"task": out[key]["task"]}                                     # a run with both clocks and a public log replaces an older mix
        elif key in out:
            for c in TIMES:
                out[key][c] = best(out[key][c], r[c])
            out[key]["Run"] += ", " + r["Run"]
        else:
            out[key] = r | {"task": task(section, r["Model"])}
    assert not detail, f"only in the details table: {list(detail)}"
    return list(out.values())


def answer(r):
    cell = r["Same as the CPU?"]
    status = STATUS[plain(cell).strip(MARKS)]
    if r["Model"] == "YOLO26n-depth" and status == "**wrong**":            # not a fault: the NPU is closer to the float file than the CPU
        return "[differs](docs/04-right-answers.md#score-the-8-bit-file-on-the-npu)"
    if r["Model"] == "YOLO26n detect" and r["Precision"] == "w8a8":         # same on both, and flat on both
        return "same, but [no score goes over 0.50](docs/04-right-answers.md#why-do-my-scores-stop-at-050)"
    link = re.search(r"\]\(((?:https|\.\./)[^)]*)\)", cell)
    if link and status == "**wrong**":
        return f"**[wrong]({link[1]})**"
    return f"[{status}]({link[1]})" if link else status + ("†" if "†" in cell else "")


def quality(r):
    a = plain(answer(r)).strip(MARKS)
    time = number(r["Mode 1, ms"]) or number(r["Default, ms"]) or 1e9
    rank = next(i for i, s in reversed(list(enumerate(RANK))) if a.startswith(s))
    rank += 2 * ("QAIRT 2.50" in r["Model"])                                 # it needs the container: only if the board's own runtime has nothing as good
    return rank, a == "not checked" and r["Precision"] != "float", time      # nobody checked it: 8 bits can lose more than they gain, so float goes first


def best_builds():
    """The build with the best answer, then the fastest. A model with neither a time nor a check stays in chapter 2."""
    groups = {}
    for r in rows():
        if r["task"] != "Language and vision":
            groups.setdefault((r["task"], family(r["Model"])), []).append(r)
    picks = [min(g, key=quality) for g in groups.values()]
    return [r for r in picks if quality(r)[2] < 1e9 or plain(answer(r)) != "not checked"]


def table():
    lines = [f"{START} Input, W x H | Precision | Default, ms | Mode 1, ms | Answers | Run |", "|" + "---|" * 8]
    for r in sorted(best_builds(), key=lambda r: ORDER.index(r["task"])):
        times = [r[c].replace("not logged", "-") for c in TIMES]
        lines.append(f"| {r['task']} | {r['Model']} | {r['Input, W x H']} | {r['Precision']} | {times[0]} | {times[1]} | {answer(r)} | {r['Run']} |")
    lines.append("| Language and vision | Muse Glimmer 30B | text and pictures | Q4_K, 16.76 GB | - | - | on the CPU, "
                 "[2.84 tokens/s](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/README.md?plain=1#L253-L256), "
                 "[chapter 7](docs/07-language-and-vision-models.md) | - |")
    return "\n".join(lines).replace("](../", "](")                         # chapter 2 sits a folder deeper


if __name__ == "__main__":
    text = README.read_text()
    a = text.index(START)
    new = text[:a] + table() + text[text.index(END, a):]
    new, n = re.subn(r"(I ran |has all )\d+", lambda m: m[1] + str(len(rows())), new)         # the two counts above the table
    assert n == 2, f"{n} counts of the builds in README.md instead of 2"
    if "--check" in sys.argv:
        sys.exit(0 if new == text else "README.md is out of date: run python3 scripts/model_table.py")
    README.write_text(new)
    print(len(rows()), "builds in chapter 2,", table().count("\n") - 1, "rows in the README")
