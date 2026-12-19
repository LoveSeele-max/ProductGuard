"""Single-factor D1 experiment: append a crop of the original visible label to T2."""
import argparse
import json
from types import SimpleNamespace

from batch_qwen21 import validate
from run_qwen21 import ROOT, WORK, read_input, run, specification, verify_weights
from target_qwen21 import location

CFG = json.loads((ROOT / "configs/qwen21-label.json").read_text())
ITEM = CFG["item"]
OUT = WORK / "outputs" / CFG["run"] / ITEM


def prepare():
    image, row = read_input(ITEM)
    args = SimpleNamespace(item=ITEM, variant="T2", offload=False, plate=None)
    control = specification(args, image, row)
    validate(location(ITEM, "T2"), control)
    OUT.mkdir(parents=True, exist_ok=True)
    args.variant = "D1"
    args.box = CFG["label_box"]
    args.detail = OUT / "label.png"
    if not args.detail.exists():
        image.crop(args.box).save(args.detail)
    spec = specification(args, image, row)
    if any(spec[k] != v for k, v in control.items() if k != "variant"):
        raise RuntimeError("D1 must match the T2 control")
    print(ITEM, spec["prompt"], spec["seed"], spec["detail_box"], spec["detail_sha256"])
    path = OUT / "D1"
    if path.exists():
        validate(path, spec)
        print("Already complete")
        return None
    return args, image, row, path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    task = prepare()
    if task and args.run:
        verify_weights()
        run(*task)
