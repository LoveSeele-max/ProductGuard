"""Nine one-pass Qwen diagnostics with the same references as the earlier transfer experiments."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from PIL import ImageChops

import run_control as old
import run_relight as previous
import run_transfer as tr
from productguard.compositing.paper import polygon_mask
from productguard.sampling import alignment, registration
from run_qwen21 import ROOT, WORK, digest, run, specification, verify_weights

FILE = ROOT/"configs/qwen21-alignment.json"
CFG = json.loads(FILE.read_text())
OUT = WORK/"outputs"/CFG["run"]
REPORT = WORK/"reports"/CFG["run"]


def label(case):
    return f'{case["key"]}-{case["scene"]}-{case["seed"]}'


def historical(case, arm):
    k, s = case["key"], case["scene"]
    if k == "008":
        return (old.OUT if arm == "simple" else previous.OUT)/s/k/arm
    return tr.OUT/k/s/arm


def baseline(case):
    return OUT/label(case)/"simple" if "simple" in case["modes"] else historical(case, "simple")


def inputs(case):
    k = case["key"]
    if k == "008":
        im, row, ref, matte, box = old.inputs(k)
        polys = [previous.PRINT[k]]
    elif k in ("031", "118"):
        im, _, ref, matte, _, box = tr.inputs(k)
        row = dict(image_sha256=tr.sha(im), crop="[0,0,1024,1024]")
        polys = tr.CFG["items"][k]["focus"]
    else:
        raise ValueError("Unknown development input")
    panels = [ImageChops.multiply(matte, polygon_mask(ref.size, [p])) for p in polys]
    return im, row, ref, matte, panels


def jobs():
    tr.check_config()
    for case in CFG["cases"]:
        im, row, ref, matte, panels = inputs(case)
        args = SimpleNamespace(item=case["key"], variant="scene", seed=case["seed"], plate=None,
                               offload=False, prompt=tr.PROMPTS[case["scene"]])
        spec = specification(args, im, row)
        # Only validate historical record fields. No edited frame is used for the pose search.
        if "simple" not in case["modes"]:
            for arm in ("simple", "detail"):
                rec = tr.validate(historical(case, arm), spec)
                if rec["control"]["reference_rgb_sha256"] != tr.sha(ref):
                    raise ValueError("Changed reference")
        for mode in case["modes"]:
            path = OUT/label(case)/mode
            meta = dict(method="both", arm=mode, scene=case["scene"], flow=tr.FLOW,
                        limits=CFG["limits"], previews=CFG["previews"], protocol_sha256=digest(FILE),
                        align_sha256=digest(Path(alignment.__file__)),
                        registration_sha256=digest(Path(registration.__file__)),
                        reference_rgb_sha256=tr.sha(ref), matte_sha256=tr.sha(matte),
                        panel_sha256=[tr.sha(p) for p in panels])
            yield args, im, row, path, alignment.AlignControl(ref, matte, meta, panels, path)


def plan():
    todo = []
    for args, im, row, path, ctl in jobs():
        if path.exists():
            tr.validate(path, dict(specification(args, im, row), control=ctl.meta))
        else:
            print("Pending", path.relative_to(OUT))
            todo.append((args, im, row, path, ctl))
    return todo


def verify():
    for case in CFG["cases"]:
        base = previous.record(baseline(case))
        previews = set()
        for mode in case["modes"]:
            path = OUT/label(case)/mode
            rec = previous.record(path)
            t = rec["trace"]
            if any(t[k] != base["trace"][k] for k in ("noise_sha256", "reference_latents_sha256")):
                raise ValueError("Changed paired inputs")
            if ([r["step"] for r in t["previews"]] != CFG["previews"]
                    or [i for i, _, _ in t["steps"]] != list(range(1, 41))):
                raise ValueError("Incomplete diagnostic")
            if mode != "fixed":
                previews.add(tuple(r["clean_sha256"] for r in t["previews"]))
                if any(a for i, _, a in t["steps"] if i < CFG["previews"][-1]):
                    raise ValueError("Early intervention")
            if not any(a for _, _, a in t["steps"]) and rec["output_sha256"] != base["output_sha256"]:
                raise ValueError("No-op differs from simple")
            if mode == "fixed" and rec["output_sha256"] != previous.record(historical(case, "detail"))["output_sha256"]:
                raise ValueError("Reproduction differs from original")
            print(label(case), mode, [(p["decision"], p["applied"]) for p in t["panels"]])
        if len(previews) != 1:
            raise ValueError("Unequal before intervention")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", action="store_true")
    jobs_left = plan()
    if p.parse_args().run and jobs_left:
        verify_weights()
        pipe = None
        for args, im, row, path, ctl in jobs_left:
            pipe = run(args, im, row, path, pipe, control=ctl)
        jobs_left = plan()
    if not jobs_left:
        verify()
