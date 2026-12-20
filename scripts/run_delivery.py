"""Freeze and render the original-photo Qwen delivery candidate. Default is audit only."""
import argparse
import csv
import hashlib
import json
from types import SimpleNamespace

from PIL import Image

from batch_qwen21 import validate
from productguard.editor import instruction, padded, prepare_image
from run_qwen21 import CONFIG, MODEL, ROOT, WORK, digest, run, specification, verify_weights

FILE = ROOT/"configs/qwen21-delivery.json"
TARGETS = ROOT/"configs/qwen21-delivery-targets.json"
TASKS = ROOT/"configs/qwen21-delivery-tasks.json"
CFG = json.loads(FILE.read_text())
OUT = WORK/"outputs"/CFG["run"]
REPORT = WORK/"reports"/CFG["run"]


def read(path):
    with path.open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def validate_split(rows, selection, targets):
    selected = {int(r["row_idx"]): r["split"] for r in selection}
    actual = {int(r["row_idx"]): r["split"] for r in rows}
    if (len(rows) != len(selection) or len(actual) != len(rows) or actual != selected
            or len({r["rgb_sha256"] for r in rows}) != len(rows)):
        raise ValueError("Duplicate, missing or reassigned product")
    keys = sorted(f"{k:03}" for k, split in selected.items() if split == CFG["selection"])
    if len(keys) != CFG["products"] or sorted(targets) != keys:
        raise ValueError("Unexpected holdout list")
    return keys


def sources():
    for name, sha in CFG["frozen"].items():
        if digest(ROOT/name) != sha:
            raise ValueError(f"Frozen source changed: {name}")
    if (MODEL["repo_id"] != CFG["model"] or MODEL["revision"] != CFG["revision"]
            or CONFIG["settings"] != CFG["settings"]):
        raise ValueError("Changed model or sampling")
    rows = read(WORK/"manifests/samples.csv")
    selection = read(ROOT/"configs/finegrain_selection.csv")
    targets = json.loads(TARGETS.read_text())
    keys = validate_split(rows, selection, targets)
    for index, key in enumerate(keys):
        r = next(row for row in rows if int(row["row_idx"]) == int(key))
        path = WORK/r["image"]
        if r["revision"] != CFG["dataset"] or path.stem != key:
            raise ValueError(f"Revision or path mismatch for {key}")
        with Image.open(path) as img:
            if hashlib.sha256(img.convert("RGB").tobytes()).hexdigest() != r["rgb_sha256"]:
                raise ValueError(f"Source content mismatch for {key}")
        image = prepare_image(path)
        canvas, crop = padded(image)
        directory = OUT/"inputs"/key
        directory.mkdir(parents=True, exist_ok=True)
        for name, frame in [("source", image), ("input", canvas)]:
            dest = directory/(name+".png")
            if not dest.exists():
                frame.save(dest)
            with Image.open(dest) as stored:
                if stored.size != frame.size or stored.mode != frame.mode or stored.tobytes() != frame.tobytes():
                    raise ValueError(f"Input changed: {dest}")
        yield key, dict(name=r["name"], source_sha256=r["rgb_sha256"],
                        image_sha256=digest(directory/"input.png"), crop=crop, size=list(canvas.size),
                        shard=index%2, target=targets[key][0], remove=targets[key][1])


def manifest():
    tasks = []
    for key, source in sources():
        for scene, text in CFG["scenes"].items():
            tasks.append(dict(item=key, scene=scene, path=f"{key}/{scene}", seed=CFG["seed"],
                              prompt=instruction(source["target"], source["remove"], text), **source))
    if len(tasks) != 32 or len({t["path"] for t in tasks}) != len(tasks):
        raise ValueError("Expected 32 unique tasks")
    return dict(protocol_sha256=digest(FILE), targets_sha256=digest(TARGETS), tasks=tasks)


def check_task(task):
    key = task["item"]
    path = OUT/task["path"]
    image_path = OUT/"inputs"/key/"input.png"
    if digest(image_path) != task["image_sha256"]:
        raise ValueError(f"Invalid input: {key}")
    with Image.open(image_path) as im:
        image = im.convert("RGB")
    if list(image.size) != task["size"]:
        raise ValueError("Unexpected canvas")
    row = dict(image_sha256=task["image_sha256"], crop=json.dumps(task["crop"]))
    args = SimpleNamespace(item=key, variant="scene", prompt=task["prompt"], seed=task["seed"],
                           offload=False, plate=None)
    if path.exists():
        record = validate(path, dict(specification(args, image, row),
                                     runner_sha256=CFG["frozen"]["scripts/run_qwen21.py"]))
        if "control" in record:
            raise ValueError("Control enabled in native run")
        with Image.open(path/"raw.png") as out, Image.open(path/"raw_canvas.png") as canvas:
            crop = canvas.crop(task["crop"])
            if (out.size != crop.size or out.mode != crop.mode or crop.tobytes() != out.tobytes()
                    or out.getchannel("A").getextrema()[1] == 0):
                raise ValueError("Invalid native result")
        return None
    return args, image, row, path


def pending(data, shard=None):
    if data != json.loads(TASKS.read_text()):
        raise ValueError("Manifest mismatch")
    jobs = []
    for t in data["tasks"]:
        if shard is not None and t["shard"] != shard:
            continue
        job = check_task(t)
        if job:
            jobs.append(job)
    return jobs


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--freeze", action="store_true", help="Create manifest once, before looking at outputs")
    mode.add_argument("--run", action="store_true")
    p.add_argument("--shard", type=int, choices=(0,1))
    opts = p.parse_args()
    data = manifest()
    if opts.freeze:
        with TASKS.open("x") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.write("\n")
    jobs = pending(data, opts.shard)
    print("Tasks", len(data["tasks"]), "shard", opts.shard, "pending", len(jobs))
    if opts.run and jobs:
        verify_weights()
        pipe = None
        for job in jobs:
            pipe = run(*job, pipe=pipe)
        if pending(data, opts.shard):
            raise RuntimeError("Incomplete batch")
        print("Shard complete", opts.shard)
