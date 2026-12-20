"""Read-only inspection of generated images, plus optional derivatives. No GPU required."""
import csv
from dataclasses import asdict
import json
from pathlib import Path
from shutil import copyfile

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from run_relight import BASE, CFG, OUT, PRINT, REPORT, arms, digest, inputs, plan, record, verify
from productguard.compositing.paper import polygon_mask
from productguard.compositing.print_detail import AlignmentError, recover_print


def shadow_gap(image):
    # Same two narrow bands either side of the old diagonal shelf shadow.
    x = np.arange(448, 500)
    edge = np.rint(509-(x-448)*.268).astype(int)
    gray = np.asarray(image.convert("L"))

    def band(d):
        return float(np.median([gray[edge+i, x] for i in range(d-2, d+3)]))

    return band(13) - band(-9)


def tint(image):
    # Keep the blank left sample in the green stripe from qwen21-control-v1.
    rgb = np.asarray(image.convert("RGB").crop((383, 529, 402, 548))).mean(axis=(0, 1))
    return round(float(rgb[2]-rgb[0]), 2)


def strokes(ref, image, item):
    """Dark-stroke agreement after a small integer translation, without a scale search."""
    if item == "008":
        polygon = [[420, 584], [610, 584], [623, 642], [408, 642]]
    else:
        polygon = PRINT[item]
    roi = polygon_mask(ref.size, [polygon])
    x, y, u, v = roi.getbbox()
    box = (x-12, y-12, u+12, v+12)
    inside = np.asarray(roi.crop(box)) > 0

    def ink(im):
        patch = im.crop(box).convert("L")
        paper = patch.filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.MinFilter(9))
        return (np.asarray(paper, np.float32)-np.asarray(patch)).clip(0, 128)

    pattern, seen = ink(ref)[inside], ink(image)
    norm = np.linalg.norm(pattern)
    scores = []
    for dx in range(-4, 5):
        for dy in range(-4, 5):
            candidate = np.roll(seen, (-dy, -dx), axis=(0, 1))[inside]
            score = float(pattern @ candidate / max(1., norm*np.linalg.norm(candidate)))
            scores.append((score, dx, dy))
    score, dx, dy = max(scores)
    return round(score, 4), dx, dy

NAMES = dict(source="输入照片", ref="灰底参考", focus="保护选区", lifted="减影后参考", simple="无保护",
             full="整件保护", local="局部保护", detail="局部细节", lift="仅减旧阴影", lift_detail="减影 + 局部细节",
             simple_ink="无保护 + 印字恢复", detail_ink="局部细节 + 印字恢复",
             lift_ink="减影 + 印字恢复", lift_detail_ink="减影 + 细节 + 印字恢复")
CROPS = {"008": (310, 349, 714, 725), "079": (316, 342, 720, 582)}


def sheet(folder, item, methods, name):
    """A fixed crop below each entire output. The HTML also links the original-size PNGs."""
    font_file = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
    font = ImageFont.truetype(str(font_file), 20, index=2) if font_file.exists() else None
    box = CROPS[item]
    w, h = box[2]-box[0], box[3]-box[1]
    out = Image.new("RGB", ((w+6)*len(methods)+6, w+h+62), "#f1f4f8")
    pen = ImageDraw.Draw(out)
    for idx, key in enumerate(methods):
        x = (w+6)*idx+6
        with Image.open(folder/(key+".png")) as im:
            rgb = im.convert("RGB")
        title = NAMES[key] if font else key
        pen.text((x+w//2, 24), title, font=font, fill="#142f4e", anchor="mm")
        out.paste(rgb.resize((w, w), Image.Resampling.LANCZOS), (x, 50))
        out.paste(rgb.crop(box), (x, 56+w))
    out.save(folder/(name+".png"))


def restore(folder, ref, matte, item, method):
    with Image.open(folder/(method+".png")) as frame:
        frame.load()
        try:
            ink, mask, fit = recover_print(ref, frame, matte, PRINT[item])
        except AlignmentError as exc:
            return dict(applied=False, reason=str(exc))
        output = folder/(method+"_ink.png")
        ink.save(output)
        mask.save(folder/(method+"_mask.png"))
        with Image.open(output) as check, Image.open(folder/(method+"_mask.png")) as saved_mask:
            delta = np.any(np.asarray(check) != np.asarray(frame), axis=-1)
            if delta[np.asarray(saved_mask) == 0].any() or not np.array_equal(
                    np.asarray(check.getchannel("A")), np.asarray(frame.getchannel("A"))):
                raise ValueError("Print recovery changed exterior or alpha")
        return dict(applied=True, **asdict(fit), changed_pixels=int(delta.sum()), sha256=digest(output))


def case(scene, item, rows, fits):
    src, _, ref, matte, _, focus, lit = inputs(item)
    folder = REPORT/scene/item
    folder.mkdir(exist_ok=True, parents=True)
    src.save(folder/"source.png")
    ref.save(folder/"ref.png")
    overlay = Image.blend(ref, Image.new("RGB", ref.size, "#fc3655"), .50)
    Image.composite(overlay, ref, focus).save(folder/"focus.png")
    keys = ["source", "ref", "focus"]
    if lit is not None:
        lit.save(folder/"lifted.png")
        keys.append("lifted")
    for method in ["simple", *arms(item)]:
        path = (BASE if method == "simple" else OUT)/scene/item/method
        rec = record(path)
        trace = rec["trace"]
        dest = folder/(method+".png")
        copyfile(path/"raw.png", dest)
        keys.append(method)
        if digest(dest) != rec["output_sha256"]:
            raise ValueError("Unexpected output digest")
        with Image.open(dest) as im:
            score, dx, dy = strokes(ref, im, item)
            gap = shadow_gap(im) if item == "079" else ""
            blue = tint(im) if item == "008" else ""
        rows.append(dict(scene=scene, item=item, method=method, seed=rec["seed"],
                         inference_s=rec["inference_s"], peak_allocated_mib=rec["peak_allocated_mib"],
                         load_s=rec.get("load_s",""), tokens=trace.get("protected_tokens", 0),
                         stroke_cosine=score, dx=dx, dy=dy, blue_minus_red=blue, old_shadow_gap=gap,
                         output_sha256=rec["output_sha256"], noise_sha256=trace["noise_sha256"],
                         vae_sha256=trace["reference_latents_sha256"], prompt=rec["prompt"]))
        if method in ("simple", "detail", "lift", "lift_detail"):
            fit = restore(folder, ref, matte, item, method)
            fits[f"{scene}/{item}/{method}"] = fit
            if fit["applied"]:
                keys.append(method+"_ink")
    sets = {"sampling": ["simple", "full", "local", "detail"]}
    if item == "079":
        sets["shadow"] = ["simple", "detail", "lift", "lift_detail"]
    proposal = "detail" if item == "008" else "lift_detail"
    compare = ["ref", "simple", proposal, proposal+"_ink"]
    if all(m in keys for m in compare):
        sets["result"] = compare
    for name, methods in sets.items():
        sheet(folder, item, methods, name)
    return dict(path=scene+"/"+item, keys=keys, sets=list(sets), proposal=proposal)


def main():
    if plan():
        raise SystemExit("Incomplete batch")
    verify()
    rows, fits = [], {}
    cases = [case(scene, item, rows, fits) for scene in CFG["scenes"] for item in CFG["items"]]
    with (REPORT/"samples.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (REPORT/"recovery.json").write_text(json.dumps(fits, ensure_ascii=False, indent=2)+"\n")
    template = Path(__file__).with_name("relight.html").read_text()
    data = json.dumps(dict(cases=cases, labels=NAMES, fits=fits), ensure_ascii=False)
    (REPORT/"index.html").write_text(template.replace("/*DATA*/", data))
    print(REPORT, len(rows), "raw,", sum(r["applied"] for r in fits.values()), "restored")


if __name__ == "__main__":
    main()
