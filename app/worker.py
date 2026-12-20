"""One-shot GPU worker in the pinned Qwen environment."""
import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from productguard.editor import padded
from run_qwen21 import digest, run, verify_weights


def render(folder):
    data = json.loads((folder / "request.json").read_text())
    with Image.open(folder / "source.png") as source:
        image, crop = padded(source.convert("RGB"))
    path = folder / "input.png"
    image.save(path)
    row = dict(image_sha256=digest(path), crop=json.dumps(crop))
    args = SimpleNamespace(item=folder.name, variant="scene", seed=data["seed"],
                           prompt=data["prompt"], offload=False, plate=None)
    run(args, image, row, folder / "native")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    if os.environ.get("PG_VERIFY_ONLY") == "1":
        verify_weights()
    else:
        render(args.directory)
