"""One extra sample for 008: replace the full adaptive panel by the three lines of instructions."""
import argparse
import json

from PIL import ImageChops

import run_alignment as a

BOX = (411, 578, 619, 643)  # right and bottom exclusive, chosen on the previous preview
KEY = "008-navy-2026121805"
OUT = a.WORK/"outputs"/"qwen21-lines-v1"
REPORT = a.WORK/"reports"/"qwen21-lines-v1"


def job():
    args, image, row, old, control = next(
        j for j in a.jobs() if j[3] == a.OUT/KEY/"adaptive")
    spec = a.specification(args, image, row)
    whole = a.tr.validate(old, dict(spec, control=control.meta))
    base = a.old.OUT/"navy"/"008"/"simple"
    baseline = a.tr.validate(base, spec)
    if whole["output_sha256"] != baseline["output_sha256"] or any(
            gain for _, _, gain in whole["trace"]["steps"]):
        raise ValueError("Expected whole-label no-op")
    x, y, u, v = BOX
    mask = a.polygon_mask(image.size, [[[x,y],[u-1,y],[u-1,v-1],[x,v-1]]])
    mask = ImageChops.multiply(control.mask, mask)
    if mask.getbbox() != BOX:
        raise ValueError("Panel geometry changed")
    meta = dict(control.meta, panel_sha256=[a.tr.sha(mask)], box=list(BOX))
    ctl = a.alignment.AlignControl(control.reference, control.mask, meta, [mask], OUT)
    return args, image, row, ctl, whole, base


def check(args, image, row, ctl, whole, base):
    result = a.tr.validate(OUT, dict(a.specification(args, image, row), control=ctl.meta))
    before, after = whole["trace"], result["trace"]
    for field in ("noise_sha256", "reference_latents_sha256", "previews"):
        if before[field] != after[field]:
            raise ValueError(f"Changed inputs before decision: {field}")
    active = [i for i, _, amount in after["steps"] if amount]
    if active and active[0] < a.CFG["previews"][-1]:
        raise ValueError("Unexpected early intervention")
    if not active and result["output_sha256"] != whole["output_sha256"]:
        raise ValueError("No-op did not match baseline")
    summary = dict(box=BOX, seed=args.seed, prompt=args.prompt,
                   reference_rgb_sha256=a.tr.sha(ctl.reference),
                   baseline_sha256=a.digest(base/"raw.png"), output_sha256=result["output_sha256"],
                   whole=before["panels"][0], lines=after["panels"][0], active_steps=active,
                   previews=after["previews"], inference_s=result["inference_s"],
                   peak_allocated_mib=result["peak_allocated_mib"], load_s=result.get("load_s"))
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT/"record.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2)+"\n")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    opts = parser.parse_args()
    args, image, row, ctl, whole, base = job()
    if not OUT.exists() and opts.run:
        a.verify_weights()
        a.run(args, image, row, OUT, control=ctl)
    if OUT.exists():
        check(args, image, row, ctl, whole, base)
    else:
        print("Pending", KEY, BOX, "one sample")
