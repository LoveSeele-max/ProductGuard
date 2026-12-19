"""Run label restoration on frozen edits. Only write a derived local report."""
import json
import shutil
import sys
from dataclasses import asdict
from time import perf_counter

import numpy as np
from PIL import Image

from run_label import CFG, ITEM, OUT, location, prepare
from run_qwen21 import WORK, ROOT, read_input, digest
from report_qwen21 import sheet

sys.path.insert(0, str(ROOT / "src"))
from productguard.compositing.label import restore

REPORT = WORK / "reports" / CFG["run"]


def compare_reconstruction(original, meta):
    folder = OUT / "vae"
    record = json.loads((folder / "record.json").read_text())
    box = CFG["vae_context_box"]
    if record["image_sha256"] != meta["image_sha256"] or record["detail"] != box:
        raise ValueError("Invalid VAE input")
    source = original.crop(box)
    source.save(REPORT / "reference.png")
    paths = [("Reference", REPORT / "reference.png")]
    errors = {}
    for tag, title in [("full", "VAE / full frame"), ("detail", "VAE / enlarged crop")]:
        path = folder / (tag + ".png")
        if digest(path) != record["results"][tag]["sha256"]:
            raise ValueError("VAE output changed")
        with Image.open(path) as im:
            out = im.crop(box) if tag == "full" else im.resize(source.size, Image.Resampling.LANCZOS)
            result = out.convert("RGB")
        result.save(REPORT / (tag + ".png"))
        paths.append((title, REPORT / (tag + ".png")))
        delta = np.abs(np.asarray(source, np.float32) - np.asarray(result, np.float32))
        errors[tag] = round(float(delta[150:228, 56:204].mean()), 4)
    sheet(paths, 420, 3, REPORT / "vae.png")
    return errors


def build():
    if prepare() is not None:
        raise RuntimeError("Run D1 first")
    REPORT.mkdir(parents=True, exist_ok=True)
    original, row = read_input(ITEM)
    original.save(REPORT / "source.png")
    patch = original.crop(CFG["label_box"])
    patch.save(REPORT / "patch.png")
    stats = dict(vae_roi_mae=compare_reconstruction(original, row), cases={})
    for tag in ("T2", "T3", "D1"):
        folder = OUT / tag if tag == "D1" else location(ITEM, tag)
        rec = json.loads((folder / "record.json").read_text())
        path = folder / "raw.png"
        if (rec["status"] != "ok" or rec["image_sha256"] != row["image_sha256"]
                or rec["output_sha256"] != digest(path) or rec["item"] != ITEM or rec["variant"] != tag):
            raise ValueError(f"Unverified edit {tag}")
        shutil.copyfile(path, REPORT / (tag + ".png"))
        with Image.open(path) as image:
            image.load()
            start = perf_counter()
            fixed, mask, match = restore(patch, image)
            ms = round((perf_counter()-start)*1000, 1)
            fixed_path = REPORT / (tag+"-fixed.png")
            fixed.save(fixed_path)
            mask.save(REPORT / (tag+"-mask.png"))
            with Image.open(fixed_path) as saved:
                before, after = np.asarray(image), np.asarray(saved)
                diff = (before != after).any(axis=2)
                escaped = int((diff & (np.asarray(mask) == 0)).sum())
                if escaped or not diff.any() or np.any(before[:, :, 3] != after[:, :, 3]):
                    raise RuntimeError("Invalid transfer support or alpha")
            stats["cases"][tag] = dict(**asdict(match), cpu_ms=ms, outside_changed=escaped,
                                       changed=int(diff.sum()), before=digest(path), after=digest(fixed_path))
            x, y, r, b = match.box
            pad = round((r-x)*.10)
            box = (x-pad, y-pad, r+pad, b+pad)
            for key, frame in [("before", image), ("after", fixed)]:
                frame.crop(box).save(REPORT / f"{tag}-{key}.png")
        sheet([("Source", REPORT / "reference.png"), (tag+" / native", REPORT / f"{tag}-before.png"),
               (tag+" / restored", REPORT / f"{tag}-after.png")], 460, 3, REPORT / f"{tag}-zoom.png")
    sheet([(tag, REPORT / (tag+".png")) for tag in ("source", "T2", "D1", "T2-fixed")],
          360, 4, REPORT / "overview.png")
    (REPORT / "measurements.json").write_text(json.dumps(stats, indent=2)+"\n")
    shutil.copyfile(ROOT / "scripts/label.html", REPORT / "index.html")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    build()
