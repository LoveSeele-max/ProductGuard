"""Frozen warm-studio comparisons and a separate two-product lighting pilot."""
import argparse
import csv
import hashlib
import json
from types import SimpleNamespace

from PIL import Image

from batch_qwen21 import validate
from run_qwen21 import DEV, ROOT, TARGET, TRIAL, WORK, digest, read_input, run, specification, verify_weights

CFG = json.loads((ROOT / "configs/qwen21-scenes.json").read_text())
OUT = WORK / "outputs" / CFG["run"]
REPORT = WORK / "reports" / CFG["run"]


def jobs():
    if CFG["primary"] != DEV["studio_ids"] or CFG["extra"] != ["008", "030"]:
        raise ValueError("Unexpected development items")
    for item in CFG["primary"]:
        yield "studio", item
    for scene in ("studio", "bath"):
        for item in CFG["extra"]:
            yield scene, item


def source(item):
    stress = CFG["stress"]
    if item != stress["id"]:
        return read_input(item)
    with (WORK / "manifests/samples.csv").open(encoding="utf-8-sig") as f:
        if any(row["rgb_sha256"] == stress["rgb_sha256"] or int(row["row_idx"]) == int(item)
               for row in csv.DictReader(f)):
            raise ValueError("Stress sample overlaps the existing split")
    with Image.open(WORK / stress["source"]) as im:
        rgb = im.convert("RGB")
        if rgb.size != (1200, 1200) or hashlib.sha256(rgb.tobytes()).hexdigest() != stress["rgb_sha256"]:
            raise ValueError("Stress image changed")
        image = rgb.resize((1024, 1024), Image.Resampling.LANCZOS)
    path = OUT / "inputs" / item / "image.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        image.save(path)
    with Image.open(path) as archived:
        if archived.size != image.size or archived.tobytes() != image.tobytes():
            raise ValueError("Unexpected canvas")
    return image, dict(image_sha256=digest(path), crop="[0,0,1024,1024]")


def request(scene, item):
    prefix = ""
    if item in TARGET["targets"]:
        prefix = "，".join(TARGET["targets"][item]) + "。"
    elif item == "103":
        prefix = CFG["bag"]
    seeds = TRIAL["seeds"] | DEV["extra_seeds"] | {CFG["stress"]["id"]: CFG["stress"]["seed"]}
    return SimpleNamespace(item=item, variant="scene", seed=seeds[item], offload=False,
                           plate=None, prompt=prefix + CFG["scenes"][scene])


def plan():
    pending = []
    for scene, item in jobs():
        image, row = source(item)
        args = request(scene, item)
        path = OUT / scene / item
        spec = specification(args, image, row)
        if path.exists():
            validate(path, spec)
            print("Reuse", scene, item)
        else:
            pending.append((args, image, row, path))
            print(scene, item, args.seed, image.size, args.prompt)
    return pending


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", action="store_true")
    opts = p.parse_args()
    todo = plan()
    print(len(todo), "pending")
    if opts.run and todo:
        verify_weights()
        pipe = None
        for job in todo:
            pipe = run(*job, pipe=pipe)
