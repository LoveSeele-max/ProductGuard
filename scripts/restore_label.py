"""Apply optional print restoration on an existing image, without loading Qwen."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from productguard.compositing.label import AlignmentError, restore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("edited", type=Path)
    parser.add_argument("output_dir", type=Path, help="New directory for derived PNGs")
    parser.add_argument("--box", nargs=4, type=int, required=True, metavar=("L","T","R","B"))
    parser.add_argument("--shape", choices=("round", "rectangle"), default="round")
    args = parser.parse_args()
    with Image.open(args.source) as source, Image.open(args.edited) as target:
        x, y, r, b = args.box
        if not (0 <= x < r <= source.width and 0 <= y < b <= source.height):
            parser.error("Select the visible label in the original image")
        if target.mode not in ("RGB", "RGBA"):
            parser.error("Expected RGB or RGBA output")
        try:
            fixed, mask, match = restore(source.crop(args.box), target, shape=args.shape)
        except AlignmentError as e:
            parser.error(f"Skipping restoration: {e}")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    fixed.save(args.output_dir / "restored.png")
    mask.save(args.output_dir / "mask.png")
    (args.output_dir / "match.json").write_text(json.dumps(
        dict(source_box=args.box, shape=args.shape, match=asdict(match)), indent=2)+"\n")


if __name__ == "__main__":
    main()
