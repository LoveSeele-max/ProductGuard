"""Validate, run or resume the six-item Qwen comparison, plus one isolated diagnostic."""
import argparse
import json
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image

from run_qwen21 import CONFIG, ROOT, TRIAL, WORK, digest, read_input, run, specification, verify_weights

sys.path.insert(0, str(ROOT / "src"))
from productguard.plate import navy_plate

OUT = WORK / "outputs" / CONFIG["run"]


def prepare_plate(item, row):
    folder = WORK / "outputs" / TRIAL["run"] / "inputs" / item
    if digest(folder / "M.png") != row["M_sha256"]:
        raise ValueError(f"Mask hash mismatch: {item}")
    with Image.open(folder / "M.png") as mask:
        fg = np.asarray(mask) == 0
    if fg.shape != (int(row["height"]), int(row["width"])) or fg.sum() != int(row["fg"]):
        raise ValueError(f"Mask geometry mismatch: {item}")
    plate = navy_plate(fg)
    path = OUT / item / "plate.png"
    if path.exists():
        with Image.open(path) as existing:
            if not np.array_equal(plate, np.asarray(existing)):
                raise ValueError(f"Plate changed: {item}")
    else:
        path.parent.mkdir(exist_ok=True, parents=True)
        Image.fromarray(plate).save(path)
    return path


def validate(out, spec):
    record = json.loads((out / "record.json").read_text())
    expected = dict(spec, status="ok", steps=spec["config"]["num_inference_steps"],
                    output_size=spec["input_size"], canvas_sha256=digest(out / "raw_canvas.png"),
                    output_sha256=digest(out / "raw.png"))
    wrong = [k for k, v in expected.items() if k not in record or record[k] != v]
    if wrong:
        raise ValueError(f"Cannot reuse {out}: {wrong}")
    return record


def jobs():
    items = CONFIG["items"]
    if len(set(items)) != 6 or len(items) != 6 or "072" not in items:
        raise ValueError("Expected six unique items including 072")
    yield "072", "target"
    for variant in ("Q1", "Q2", "Q3"):
        for item in items:
            yield item, variant


def plan():
    pending = []
    for item, variant in jobs():
        image, row = read_input(item)
        plate = prepare_plate(item, row) if variant == "Q3" else None
        args = SimpleNamespace(item=item, variant=variant, offload=False, plate=plate)
        spec = specification(args, image, row)
        out = OUT / item / variant
        if out.exists():
            validate(out, spec)
            print("Reuse", item, variant)
        else:
            pending.append((args, image, row, out))
            print("Pending", item, variant, spec["seed"], image.size)
    return pending


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", action="store_true", help="Run missing jobs only")
    args = p.parse_args()
    pending = plan()
    verify_weights()
    print(len(pending), "pending")
    if args.run:
        pipe = None
        for job in pending:
            pipe = run(*job, pipe=pipe)


if __name__ == "__main__":
    main()
