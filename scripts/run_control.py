"""Paired subject-control ablations on two known development cases. Dry-run by default."""
import argparse
from copy import copy
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from batch_qwen21 import validate
from run_qwen21 import (CONFIG, ROOT, TARGET, TRIAL, WORK, digest, read_input, run,
                        specification, verify_weights)
from run_scenes import OUT as STUDIO, request
from target_qwen21 import location
from productguard.sampling import qwen21 as alg

CFG = json.loads((ROOT / "configs/qwen21-control.json").read_text())
OUT = WORK / "outputs" / CFG["run"]
REPORT = WORK / "reports" / CFG["run"]


def baseline(item, scene, image, row):
    args = request("studio", item)
    path = STUDIO / scene / item
    if scene == "navy":
        args.prompt = "，".join(TARGET["targets"][item]) + "。" + CONFIG["prompt"]
        path = location(item, "T2")
    spec = specification(args, image, row)
    if scene == "navy":
        spec["variant"] = "T2"
    validate(path, spec)
    return args, path


def inputs(item):
    image, row = read_input(item)
    path = WORK / "outputs" / TRIAL["run"] / "inputs" / item / "M.png"
    if digest(path) != row["M_sha256"]:
        raise ValueError("Mask digest mismatch")
    with Image.open(path) as mask:
        fg = np.asarray(mask) == 0
    if fg.sum() != int(row["fg"]):
        raise ValueError("Foreground area mismatch")
    ref, matte, box = alg.compose(image, Image.fromarray(fg.astype("uint8")*255), CFG["layout"])
    return image, row, ref, matte, box


def methods(simple):
    return CFG["methods"] + (["simple"] if simple else [])


def plan(simple=False):
    if (CFG["items"] != ["008", "079"] or CFG["scenes"] != ["studio", "navy"]
            or CFG["methods"] != ["both", "vae", "flow"]):
        raise ValueError("Unexpected development matrix")
    pending = []
    for scene in CFG["scenes"]:
        for item in CFG["items"]:
            image, row, ref, matte, box = inputs(item)
            args, old = baseline(item, scene, image, row)
            for method in methods(simple):
                meta = dict(method=method, scene=scene, layout=CFG["layout"], box=box,
                            mask_sha256=row["M_sha256"], baseline_sha256=digest(old / "raw.png"),
                            reference_rgb_sha256=hashlib.sha256(ref.tobytes()).hexdigest(),
                            matte_sha256=hashlib.sha256(matte.tobytes()).hexdigest(),
                            control_sha256=digest(Path(alg.__file__)))
                if method == "flow":
                    meta["flow"] = CFG["flow"]
                if method == "simple":
                    args = copy(args)
                    prefix = "，".join(TARGET["targets"][item]) + "。"
                    if not args.prompt.startswith(prefix):
                        raise ValueError("Unexpected baseline request")
                    args.prompt = args.prompt.removeprefix(prefix)
                    meta.update(method="both", prompt_mode="scene_only")
                path = OUT / scene / item / method
                if path.exists():
                    spec = dict(specification(args, image, row), control=meta)
                    validate(path, spec)
                    print("Reuse", scene, item, method)
                else:
                    pending.append((args, image, row, path, alg.Control(ref, matte, meta)))
                    print("Pending", scene, item, method, box)
    return pending


def verify_traces(simple=False):
    for item in CFG["items"]:
        traces = []
        for scene in CFG["scenes"]:
            for method in methods(simple):
                path = OUT / scene / item / method / "record.json"
                t = json.loads(path.read_text())["trace"]
                if t["grid"] != [1, 4096, 64] or not t["core_tokens"]:
                    raise ValueError("Unexpected latent grid")
                if method == "flow":
                    steps = t["steps"]
                    if ([s[0] for s in steps] != list(range(1, 41)) or steps[-1][1:] != [0, 0]
                            or max(s[2] for s in steps) != CFG["flow"]["gain"]):
                        raise ValueError("Incomplete flow trace")
                elif t["steps"]:
                    raise ValueError("Unexpected intervention")
                traces.append((t["noise_sha256"], t["reference_latents_sha256"]))
        if len(set(traces)) != 1:
            raise ValueError(f"Latents or noise differ within {item}")
        print("Matched noise and VAE latents", item, *traces[0])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", action="store_true")
    p.add_argument("--simple", action="store_true", help="Also test the cutout with a scene-only prompt")
    opts = p.parse_args()
    pending = plan(opts.simple)
    if pending and opts.run:
        verify_weights()
        pipe = None
        for args, image, row, path, control in pending:
            pipe = run(args, image, row, path, pipe, control=control)
        pending = plan(opts.simple)
    if not pending:
        verify_traces(opts.simple)
