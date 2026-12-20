"""Paired single-image relighting study. Requires the earlier simple baseline, dry-run by default."""
import argparse
import hashlib
import json
from pathlib import Path

from PIL import ImageChops

import run_control as prior
from run_qwen21 import ROOT, WORK, TARGET, digest, run, specification, verify_weights
from productguard.compositing import paper
from productguard.sampling import relight

CFG = json.loads((ROOT/"configs/qwen21-relight.json").read_text())
PRINT = json.loads((ROOT/"configs/qwen21-print.json").read_text())
OUT = WORK/"outputs"/CFG["run"]
REPORT = WORK/"reports"/CFG["run"]
BASE = prior.OUT
RULES = dict(full="full", local="local", detail="detail", lift="none", lift_detail="detail")


def arms(item):
    return CFG["arms"] + (CFG["paper_arms"] if item in CFG["paper"] else [])


def inputs(item):
    image, row, ref, matte, box = prior.inputs(item)
    focus = paper.polygon_mask(ref.size, [PRINT[item], *CFG["extra_print"][item]])
    focus = ImageChops.multiply(focus, matte)
    lit = None
    if item in CFG["paper"]:
        lit = paper.lift_shadow(ref, matte, **CFG["paper"][item])
    return image, row, ref, matte, box, focus, lit


def record(path):
    return json.loads((path/"record.json").read_text())


def plan():
    if CFG["items"] != ["008", "079"] or CFG["scenes"] != ["navy", "studio"]:
        raise ValueError("Unexpected development cases")
    if prior.plan(simple=True):
        raise ValueError("Missing control baseline")
    prior.verify_traces(simple=True)
    jobs = []
    for item in CFG["items"]:
        image, row, ref, matte, box, focus, lit = inputs(item)
        for scene in CFG["scenes"]:
            args, _ = prior.baseline(item, scene, image, row)
            args.prompt = args.prompt.removeprefix("，".join(TARGET["targets"][item])+"。")
            base = record(BASE/scene/item/"simple")
            spec = specification(args, image, row)
            if any(base[k] != v for k, v in spec.items()):
                raise ValueError("Mismatch with scene-only baseline")
            for arm in arms(item):
                lifting = arm in CFG["paper_arms"]
                condition = lit if lifting else ref
                meta = dict(method="both", arm=arm, rule=RULES[arm], flow=CFG["flow"], scene=scene,
                            layout=prior.CFG["layout"], box=box, mask_sha256=row["M_sha256"],
                            reference_rgb_sha256=hashlib.sha256(condition.tobytes()).hexdigest(),
                            focus_sha256=hashlib.sha256(focus.tobytes()).hexdigest(),
                            baseline_sha256=base["output_sha256"], paper=CFG["paper"][item] if lifting else None,
                            relight_sha256=digest(Path(relight.__file__)), paper_sha256=digest(Path(paper.__file__)),
                            control_sha256=base["control"]["control_sha256"])
                path = OUT/scene/item/arm
                if path.exists():
                    prior.validate(path, dict(spec, control=meta))
                    print("Reuse", scene, item, arm)
                else:
                    print("Pending", scene, item, arm)
                    control = relight.RelightControl(condition, matte, meta, focus)
                    jobs.append((args, image, row, path, control))
    return jobs


def verify():
    for item in CFG["items"]:
        refs, masks, schedules = {}, {}, set()
        for scene in CFG["scenes"]:
            base = record(BASE/scene/item/"simple")["trace"]
            for arm in arms(item):
                t = record(OUT/scene/item/arm)["trace"]
                if t["noise_sha256"] != base["noise_sha256"] or t["grid"] != base["grid"]:
                    raise ValueError("Noise or latent geometry mismatch")
                lift = arm in CFG["paper_arms"]
                refs.setdefault(lift, set()).add(t["reference_latents_sha256"])
                if (t["reference_latents_sha256"] == base["reference_latents_sha256"]) == lift:
                    raise ValueError("Unexpected reference")
                if RULES[arm] == "none":
                    if t["steps"] or t["protected_tokens"]:
                        raise ValueError("Unexpected protection")
                    continue
                if ([s[0] for s in t["steps"]] != list(range(1, 41)) or t["steps"][-1][1:] != [0, 0]
                        or max(s[2] for s in t["steps"]) != CFG["flow"]["gain"]):
                    raise ValueError("Missing sampling steps")
                schedules.add(json.dumps(t["steps"]))
                masks.setdefault(arm == "full", set()).add((t["protected_tokens"], t["weights_sha256"]))
        if len(schedules) != 1 or any(len(s) != 1 for s in [*refs.values(), *masks.values()]):
            raise ValueError("Inconsistent mask, reference, or schedule")
        small, full = [next(iter(masks[key]))[0] for key in (False, True)]
        if not 0 < small < full:
            raise ValueError("Unexpected protected area")
        print("Paired", item, "local/full tokens", small, full)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    todo = plan()
    if todo and args.run:
        verify_weights()
        pipe = None
        for request, img, row, path, control in todo:
            pipe = run(request, img, row, path, pipe, control=control)
        todo = plan()
    if not todo:
        verify()
