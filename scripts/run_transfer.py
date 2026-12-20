"""Fixed detail-rule transfer on three other development products and three supplemental images."""
import argparse
import csv
import hashlib
import json
from types import SimpleNamespace

from PIL import Image, ImageChops, ImageOps

from batch_qwen21 import validate
from run_qwen21 import CONFIG, ROOT, WORK, digest, specification, run, verify_weights
from run_scenes import CFG as SCENES
from productguard.compositing.paper import polygon_mask
from productguard.sampling import qwen21, relight


def rows(name):
    with (WORK/"manifests"/name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def sha(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def input_canvas(key, group):
    selected = rows("samples.csv")
    split = {r["rgb_sha256"]: r["split"] for r in selected}
    r = next(r for r in rows("finegrain_audit.csv") if int(r["row_idx"]) == int(key))
    if r["revision"] != "17c618f809f87091e35533e0c4dacda065448d7d":
        raise ValueError("Source revision changed")
    if group == "dev":
        if split.get(r["rgb_sha256"]) != "dev" or not any(
                int(s["row_idx"]) == int(key) and s["split"] == "dev" for s in selected):
            raise ValueError("Not a development product")
    elif group != "extra" or r["rgb_sha256"] in split or any(int(s["row_idx"]) == int(key) for s in selected):
        raise ValueError("Not an independent supplemental image")
    with Image.open(WORK/r["image"]) as im, Image.open(WORK/r["mask"]) as m:
        src = im.convert("RGB")
        if (sha(src) != r["rgb_sha256"] or digest(WORK/r["mask"]) != r["mask_sha256"]
                or m.size != src.size or m.mode != "L" or len(m.getcolors() or []) != 2):
            raise ValueError("Input changed")
        rgb = ImageOps.contain(src, (1024, 1024), Image.Resampling.LANCZOS)
        mask = m.resize(rgb.size, Image.Resampling.NEAREST)
    origin = tuple((1024-v)//2 for v in rgb.size)
    canvas = Image.new("RGB", (1024, 1024), (180,)*3)
    matte = Image.new("L", canvas.size)
    canvas.paste(rgb, origin)
    matte.paste(mask, origin)
    return canvas, matte, r

FILE = ROOT/"configs/qwen21-transfer.json"
CFG = json.loads(FILE.read_text())
OUT = WORK/"outputs"/CFG["run"]
REPORT = WORK/"reports"/CFG["run"]
LAYOUT = json.loads((ROOT/"configs/qwen21-control.json").read_text())["layout"]
FLOW = json.loads((ROOT/"configs/qwen21-relight.json").read_text())["flow"]
PROMPTS = {"navy": CONFIG["prompt"], "studio": SCENES["scenes"]["studio"]}
RULES = {"simple": "none", "detail": "detail"}


def check_config():
    for name, expected in CFG["frozen"].items():
        if digest(ROOT/name) != expected:
            raise ValueError(f"Changed input or algorithm: {name}")
    if {key: spec["group"] for key, spec in CFG["items"].items()} != {
            "040": "dev", "056": "dev", "103": "dev",
            "031": "extra", "057": "extra", "118": "extra"}:
        raise ValueError("Transfer split changed")
    for field in ("seed", "ref"):
        if len({s[field] for s in CFG["items"].values()}) != 6:
            raise ValueError("Duplicate item or seed")


def inputs(key):
    spec = CFG["items"][key]
    canvas, matte, r = input_canvas(key, spec["group"])
    ref, alpha, box = qwen21.compose(canvas, matte, LAYOUT)
    if sha(ref) != spec["ref"]:
        raise ValueError("Changed reference")
    focus = ImageChops.multiply(alpha, polygon_mask(ref.size, spec["focus"]))
    if not focus.getbbox():
        raise ValueError("Empty focus")
    return canvas, r, ref, alpha, focus, box


def jobs():
    check_config()
    for key, spec in CFG["items"].items():
        canvas, r, ref, alpha, focus, box = inputs(key)
        row = dict(image_sha256=sha(canvas), crop="[0,0,1024,1024]")
        for scene, prompt in PROMPTS.items():
            args = SimpleNamespace(item=key, variant="scene", seed=spec["seed"], prompt=prompt,
                                   offload=False, plate=None)
            for arm, rule in RULES.items():
                meta = dict(method="both", scene=scene, arm=arm, rule=rule, flow=FLOW, layout=LAYOUT,
                            protocol_sha256=digest(FILE), source_rgb_sha256=r["rgb_sha256"],
                            input_digest_mode="raw_rgb", reference_rgb_sha256=sha(ref),
                            mask_sha256=r["mask_sha256"], focus_sha256=sha(focus), box=box)
                control = relight.RelightControl(ref, alpha, meta, focus)
                yield args, canvas, row, OUT/key/scene/arm, control


def plan():
    pending = []
    for args, image, row, path, control in jobs():
        if path.exists():
            validate(path, dict(specification(args, image, row), control=control.meta))
        else:
            print("Pending", path.relative_to(OUT))
            pending.append((args, image, row, path, control))
    return pending


def verify():
    schedules = set()
    for key in CFG["items"]:
        conditions, masks = set(), set()
        for scene in PROMPTS:
            for arm in RULES:
                path = OUT/key/scene/arm
                rec = json.loads((path/"record.json").read_text())
                t = rec["trace"]
                conditions.add((t["noise_sha256"], t["reference_latents_sha256"]))
                if t["grid"] != [1, 4096, 64]:
                    raise ValueError("Unexpected grid")
                if arm == "simple":
                    if t["protected_tokens"] or t["steps"]:
                        raise ValueError("Baseline was modified")
                    continue
                masks.add((t["protected_tokens"], t["weights_sha256"]))
                steps = t["steps"]
                if (not 0 < t["protected_tokens"] < t["active_tokens"]
                        or [s[0] for s in steps] != list(range(1, 41))
                        or steps[-1][1:] != [0, 0] or max(s[2] for s in steps) != FLOW["gain"]
                        or any(qwen21.strength(s, FLOW) != gain for _, s, gain in steps)):
                    raise ValueError("Unexpected control trace")
                schedules.add(json.dumps(steps))
        if len(conditions) != 1 or len(masks) != 1:
            raise ValueError("Seed, reference or focus mismatch")
        print("Verified", key, next(iter(masks))[0], "tokens")
    if len(schedules) != 1:
        raise ValueError("Schedules differ")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", action="store_true")
    opts = p.parse_args()
    todo = plan()
    if todo and opts.run:
        verify_weights()
        pipe = None
        for args, image, row, path, control in todo:
            pipe = run(args, image, row, path, pipe, control=control)
        todo = plan()
    if not todo:
        verify()
