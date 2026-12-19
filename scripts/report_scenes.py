"""Validate warm-studio controls and render the independent label transfer stress cases."""
import csv
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import sys
from time import perf_counter

import numpy as np
from PIL import Image

from run_scenes import CFG, DEV, OUT, REPORT, ROOT, WORK, digest, jobs, plan, source
from report_qwen21 import sheet

sys.path.insert(0, str(ROOT / "src"))
from productguard.compositing.label import AlignmentError, restore

LABELS = json.loads((ROOT / "configs/qwen21-studio-labels.json").read_text())


def baseline(item, row, dest):
    with (ROOT / "docs/runs/studio.csv").open(encoding="utf-8-sig") as stream:
        ref, = (r for r in csv.DictReader(stream) if r["mode"] == "standard" and r["id"] == item)
    if ref["image_sha256"] != row["image_sha256"] or int(ref["seed"]) != row["seed"]:
        raise ValueError("Mismatch with historical source")
    folder = WORK / "outputs" / DEV["run"] / "studio" / item / "standard"
    for tag, field in [("A", "raw_sha256"), ("B", "composite_sha256")]:
        if digest(folder / f"{tag}.png") != ref[field]:
            raise ValueError("SDXL mismatch")
        shutil.copyfile(folder / f"{tag}.png", dest / f"{tag}.png")


def transfer(item, original, path, dest):
    config = LABELS[item]
    patch = original.crop(config["box"])
    patch.save(dest / "patch.png")
    with Image.open(path) as native:
        native.load()
        start = perf_counter()
        try:
            fixed, mask, match = restore(patch, native, shape=config["shape"])
        except AlignmentError as exc:
            return dict(status="fallback", reason=str(exc))
        ms = round((perf_counter() - start)*1000, 1)
        fixed.save(dest / "restored.png")
        mask.save(dest / "mask.png")
        with Image.open(dest / "restored.png") as saved:
            before, after = np.asarray(native), np.asarray(saved)
            changed = (before != after).any(axis=2)
            escaped = int((changed & (np.asarray(mask) == 0)).sum())
            if escaped or not changed.any() or not np.array_equal(before[..., 3], after[..., 3]):
                raise ValueError("Invalid transfer support or alpha")
        native.crop(match.box).save(dest / "before.png")
        fixed.crop(match.box).save(dest / "after.png")
    return dict(status="matched", **asdict(match), ms=ms, outside=escaped,
                changed=int(changed.sum()), sha256=digest(dest / "restored.png"))


def build():
    if plan():
        raise RuntimeError("Unfinished jobs")
    cases, rows, comparison, products = {}, [], [], []
    for scene, item in jobs():
        folder = OUT / scene / item
        dest = REPORT / scene / item
        dest.mkdir(exist_ok=True, parents=True)
        rec = json.loads((folder / "record.json").read_text())
        image, _ = source(item)
        source_path = dest / "source.png"
        image.crop(rec["crop"]).save(source_path)
        path = dest / "qwen.png"
        shutil.copyfile(folder / "raw.png", path)
        shutil.copyfile(folder / "record.json", dest / "record.json")
        case = dict(item=item, scene=scene, prompt=rec["prompt"], seconds=rec["inference_s"])
        if item in CFG["primary"]:
            baseline(item, rec, dest)
            comparison.extend([(f"{item}   Source", source_path), (f"{item}   SDXL B", dest/"B.png"),
                               (f"{item}   Qwen", path)])
        else:
            case["restore"] = transfer(item, image, path, dest)
            products.append((f"{item}   {scene}   native", path))
        cases[scene+"/"+item] = case
        rows.append(dict(scene=scene, item=item, cohort="primary" if item in CFG["primary"] else "extra",
                         seed=rec["seed"], seconds=rec["inference_s"], allocated_mib=rec["peak_allocated_mib"],
                         image_sha256=rec["image_sha256"], output_sha256=rec["output_sha256"],
                         restore=case.get("restore", {}).get("status", "not_applied")))
    sheet(comparison, 400, 3, REPORT / "studio.png")
    sheet(products, 500, 2, REPORT / "lighting.png")
    finals = []
    for key, case in cases.items():
        if case["item"] in LABELS:
            matched = case["restore"]["status"] == "matched"
            label = "restored" if matched else "native (fallback)"
            finals.append((key + "   " + label, REPORT / key / ("restored.png" if matched else "qwen.png")))
    sheet(finals, 560, 2, REPORT / "restored.png")
    with (REPORT / "records.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (REPORT / "cases.json").write_text(json.dumps(cases, ensure_ascii=False, indent=2)+"\n")
    template = (ROOT / "scripts/scenes.html").read_text()
    (REPORT / "index.html").write_text(template.replace("__DATA__", json.dumps(cases, ensure_ascii=False)))
    for key, case in cases.items():
        print(key, case.get("restore",{}))


if __name__ == "__main__":
    build()
