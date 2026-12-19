"""JudgeGate evidence adapter for the ProductGuard prompt test. No JudgeGate DB writes."""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from target_qwen21 import TARGET, WORK, location
from run_qwen21 import ROOT, TRIAL, digest, read_input

JG = Path(os.environ.get("JUDGEGATE", ROOT.parent / "JudgeGate"))
WEIGHTS = Path(os.environ.get("JG_MODELS", ROOT.parent / "JudgeGate-day0/models"))
sys.path.insert(0, str(JG / "src"))
from judgegate.tools.fg_segment import Rmbg, Foreground, EvidenceError, require_single_foreground
from judgegate.tools.subject_crop import padded_box, crop_pair
from judgegate.tools.dino_metric import DinoMetric
from judgegate.pipeline.evidence import dino_fingerprint
from judgegate.llm.client import JudgeConfig, VllmJudge
from judgegate.schemas import EvalSample, ImageRef, ToolEvidence

REPORT = WORK / "reports" / TARGET["run"]
VARIANTS = ("Q1", "T1", "T2", "Q3")
DINO_ID = "682a720424abdb471550461b8f45314fe6a97b8160bc6bdb27251ca9e85a8c4e"


def save_csv(name, rows, report=REPORT):
    with (report / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def foreground(mask):
    image = Image.fromarray(mask.astype(np.uint8) * 255)
    if not image.getbbox():
        raise EvidenceError("empty target")
    return Foreground(image, image.getbbox(), float(mask.mean()))


def measure(p, raw):
    # The reference mask is known. Keep the connected component with most overlap.
    labels, n = ndi.label(raw, np.ones((3, 3), bool))
    counts = np.bincount(labels[p], minlength=n+1)
    counts[0] = 0
    if not counts.any():
        raise EvidenceError("no overlap with target")
    q = labels == counts.argmax()
    def center(mask):
        x, y, r, b = foreground(mask).bbox
        return np.array([(x+r)/2, (y+b)/2])
    dx, dy = center(q) - center(p)
    return q, dict(iou=round(float((p & q).sum() / (p | q).sum()), 5),
                   dx_px=float(dx), dy_px=float(dy),
                   drift_pct=round(float(100*np.hypot(dx, dy)/np.hypot(*p.shape)), 3),
                   area_delta_pct=round(float(100*(q.sum()/p.sum()-1)), 3),
                   excluded_px=int((raw & ~q).sum()))


def evidence(geometry=False):
    report = WORK / "reports" / TARGET["geometry"]["run"] if geometry else REPORT
    items = TARGET["geometry"]["items"] if geometry else TARGET["targets"]
    variants = ("T2", "T3") if geometry else VARIANTS
    cfg = json.loads((ROOT / "configs/negative-space.json").read_text())
    weights = WEIGHTS / "rmbg-1.4/model.onnx"
    dino_dir = WEIGHTS / "dinov2-small"
    if digest(weights) != cfg["segment_sha256"] or dino_fingerprint(dino_dir) != DINO_ID:
        raise ValueError("Unexpected JudgeGate weights")
    model, metric = Rmbg(weights), DinoMetric(dino_dir)
    results = []
    for item in items:
        dest = report / item
        dest.mkdir(exist_ok=True, parents=True)
        reference, meta = read_input(item)
        box = json.loads(meta["crop"])
        ref = reference.crop(box)
        ref.save(dest / "source.png")
        bg = WORK / "outputs" / TRIAL["run"] / "inputs" / item / "M.png"
        if digest(bg) != meta["M_sha256"]:
            raise ValueError("Reference mask changed")
        p = np.asarray(Image.open(bg).crop(box)) == 0
        source = foreground(p)
        source.mask.save(dest / "P.png")
        for tag in variants:
            folder = location(item, tag)
            rec = json.loads((folder / "record.json").read_text())
            file = folder / "raw.png"
            if (rec["status"] != "ok" or rec["image_sha256"] != meta["image_sha256"]
                    or rec["output_sha256"] != digest(file) or rec["crop"] != box):
                raise ValueError(f"Invalid output {item}/{tag}")
            test = Image.open(file).convert("RGB")
            if test.size != ref.size:
                raise ValueError("Unexpected image dimensions")
            test.save(dest / f"{tag}.png")
            row = dict(item=item, tag=tag, seed=rec["seed"], output_sha256=rec["output_sha256"],
                       inference_s=rec.get("inference_s", rec.get("first_inference_s")),
                       allocated_mib=rec["peak_allocated_mib"], status="ok", multiple=False,
                       iou="", dx_px="", dy_px="", drift_pct="", area_delta_pct="", excluded_px="",
                       cosine_raw="", cosine_masked="")
            try:
                found = model.segment(test, threshold=cfg["segment_threshold"])
                try:
                    require_single_foreground(found)
                except EvidenceError:
                    row["multiple"] = True
                found.mask.save(dest / f"{tag}-all.png")
                q, fields = measure(p, np.asarray(found.mask) > 0)
                row.update(fields)
                target = foreground(q)
                target.mask.save(dest / f"{tag}-mask.png")
                pair = [source, target]
                boxes = [padded_box(s.bbox, ref.size, 0.1) for s in pair]
                crop_pair(ref.crop(boxes[0]), test.crop(boxes[1])).save(dest / f"{tag}-pair.png")
                scores = metric.compare([ref, test], pair, boxes, 127)
                for field in ("cosine_raw", "cosine_masked"):
                    row[field] = round(scores[field], 6)
            except EvidenceError as e:
                row["status"] = str(e)
            print(item, tag, row["status"], row["iou"], row["cosine_masked"], flush=True)
            results.append(row)
    save_csv("evidence.csv", results, report)


def judge():
    """Optional local VLM identity check. Keep the original responses outside Git."""
    import httpx2

    def ref(path):
        return ImageRef(path=str(path.relative_to(REPORT)), sha256=digest(path))

    rows = []
    text = (JG / "prompts/identity_v2_specific_subject.txt").read_text().strip()
    with httpx2.Client(base_url="http://127.0.0.1:8000/v1/", timeout=90, trust_env=False) as http:
        models = http.get("models")
        models.raise_for_status()
        model, = [m["id"] for m in models.json()["data"] if "27b" in m["id"].lower()]
        client = VllmJudge(http)
        for item, (keep, _) in TARGET["targets"].items():
            dest = REPORT / item
            prompt = ("参考图的目标商品为" + keep.removeprefix("只保留") +
                      "。只判断该商品身份，忽略周围其他物体的去留。用中文给出可见证据。\n" + text)
            config = JudgeConfig(REPORT, model, prompt, artifact_root=REPORT, max_attempts=1)
            for tag in VARIANTS:
                name = item + "-" + tag
                sample = EvalSample(sample_id=name, pair_id=name, split="dev",
                                    reference=ref(dest / "source.png"), test=ref(dest / f"{tag}.png"))
                crop = dest / f"{tag}-pair.png"
                ev = ToolEvidence(crop_sheet=ref(crop) if crop.exists() else None)
                request = client.prepare(sample, ev, config)
                file = dest / f"{tag}-judgment.json"
                if file.exists():
                    record = json.loads(file.read_text())
                    if record["request"] != request.summary:
                        raise ValueError("Changed request: " + name)
                else:
                    result = client.send(name, request, config.max_attempts)
                    record = dict(request=request.summary, response=result.model_dump())
                    with file.open("x") as f:
                        json.dump(record, f, ensure_ascii=False, indent=2)
                response = record["response"]
                rows.append(dict(item=item, tag=tag, identity=response["status"],
                                 crop=crop.exists(), seconds=response["attempts"][0]["elapsed_seconds"],
                                 reason=(response["judgment"] or {}).get("evidence", "")))
                print(name, rows[-1]["identity"], rows[-1]["reason"], flush=True)
    save_csv("identity.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--geometry", action="store_true", help="Measure only T2/T3 in a separate report")
    mode.add_argument("--judge", action="store_true", help="Use the restored local vLLM after evidence")
    args = parser.parse_args()
    if args.judge:
        judge()
    else:
        evidence(args.geometry)
