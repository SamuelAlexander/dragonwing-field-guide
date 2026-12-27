"""Pick 1,000 of the 5,000 pictures of COCO val2017 by a fixed seed, write the list, and download them.

    python pick_images.py instances_val2017.json LIST.txt [FOLDER_FOR_THE_JPEGS]

COCO's annotations are CC BY 4.0. The pictures belong to their Flickr authors, each under its own Flickr terms
(https://cocodataset.org/#termsofuse), so they stay out of this repo.
"""
import json
import random
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SEED, HOW_MANY = 20261227, 1000
ids = sorted(i["id"] for i in json.load(open(sys.argv[1]))["images"])
chosen = sorted(random.Random(SEED).sample(ids, HOW_MANY))
Path(sys.argv[2]).write_text("".join(f"{i}\n" for i in chosen))
print(f"{len(chosen)} of {len(ids)} pictures, seed {SEED}")


def fetch(i):
    to = Path(sys.argv[3]) / f"{i:012d}.jpg"
    if not to.exists():
        part = to.with_suffix(".part")
        urllib.request.urlretrieve(f"http://images.cocodataset.org/val2017/{to.name}", part)
        part.rename(to)
    return to.stat().st_size


if len(sys.argv) > 3:
    Path(sys.argv[3]).mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(16) as pool:
        print(f"{sum(pool.map(fetch, chosen)) / 1e6:.0f} MB")
