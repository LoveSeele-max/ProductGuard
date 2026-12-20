"""Offline transfer comparison with identical crops and no postprocessing of model outputs."""
import csv
import json
from pathlib import Path
from shutil import copyfile

from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageChops

from run_transfer import CFG, ROOT, OUT, REPORT, PROMPTS, RULES, digest, inputs, plan, verify


def board(views, crop, path):
    """Full composition above a fixed source crop. Use identical scaling in every column."""
    file = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
    font = ImageFont.truetype(str(file), 22, index=2) if file.exists() else None
    size = 500
    w, h = crop[2]-crop[0], crop[3]-crop[1]
    height = round(h*size/w)
    out = Image.new("RGB", (size*3+24, size+height+64), "#eff3f7")
    d = ImageDraw.Draw(out)
    labels = ["灰底参考", "无保护", "局部细节保护"] if font else ["Reference", "Simple", "Detail"]
    for j, im in enumerate(views):
        left = j*(size+6)+6
        d.text((left+size//2, 25), labels[j], font=font, fill="#132943", anchor="mm")
        out.paste(im.resize((size, size), Image.Resampling.LANCZOS), (left, 52))
        out.paste(im.crop(crop).resize((size, height), Image.Resampling.LANCZOS), (left, size+58))
    out.save(path)


def export_item(key, rows):
    info = CFG["items"][key]
    src, r, ref, matte, focus, box = inputs(key)
    folder = REPORT/key
    folder.mkdir(parents=True, exist_ok=True)
    src.save(folder/"source.png")
    ref.save(folder/"ref.png")
    edge = ImageChops.subtract(focus.filter(ImageFilter.MaxFilter(5)), focus.filter(ImageFilter.MinFilter(5)))
    overlay = ref.copy()
    overlay.paste("#1ef7bf", mask=edge)
    overlay.save(folder/"focus.png")
    for scene in PROMPTS:
        views = [ref]
        for arm in RULES:
            path = OUT/key/scene/arm
            rec = json.loads((path/"record.json").read_text())
            trace = rec["trace"]
            target = folder/f"{scene}-{arm}.png"
            copyfile(path/"raw.png", target)
            if digest(target) != rec["output_sha256"]:
                raise ValueError("Output changed during copy")
            with Image.open(target) as im:
                views.append(im.convert("RGB"))
            rows.append(dict(item=key, group=info["group"], scene=scene, arm=arm, seed=rec["seed"],
                             protected=trace["protected_tokens"], foreground=trace["active_tokens"],
                             load_s=rec.get("load_s",""), inference_s=rec["inference_s"],
                             peak_allocated_mib=rec["peak_allocated_mib"],
                             noise_sha256=trace["noise_sha256"], vae_sha256=trace["reference_latents_sha256"],
                             output_sha256=rec["output_sha256"], prompt=rec["prompt"]))
        board(views, info["crop"], folder/f"{scene}.png")


def main():
    if plan():
        raise SystemExit("Incomplete matrix")
    verify()
    # The written observations apply only to the archived PNGs.
    with (ROOT/"docs/runs/qwen21-transfer.csv").open(encoding="utf-8-sig") as f:
        saved = {(r["item"], r["scene"], r["arm"]): r["output_sha256"] for r in csv.DictReader(f)}
    for key in CFG["items"]:
        for scene in PROMPTS:
            for arm in RULES:
                if digest(OUT/key/scene/arm/"raw.png") != saved[(key, scene, arm)]:
                    raise ValueError("Output differs from archived review. Review the new pair separately.")
    rows = []
    for key in CFG["items"]:
        export_item(key, rows)
    with (REPORT/"samples.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    observations = json.loads((ROOT/"docs/runs/qwen21-transfer-review.json").read_text())
    for key in CFG["items"]:
        for scene in PROMPTS:
            if sorted(observations[key][scene]["order"]) != sorted(RULES):
                raise ValueError("Missing pair review")
    data = json.dumps(dict(items=CFG["items"], notes=observations), ensure_ascii=False)
    template = Path(__file__).with_name("transfer.html").read_text()
    (REPORT/"index.html").write_text(template.replace("/*DATA*/", data))
    print(REPORT, len(rows), "outputs")


if __name__ == "__main__":
    main()
