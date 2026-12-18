"""Validate the pinned Finegrain Lite split, extract original bytes and draw contact sheets."""
import csv
import hashlib
import io
import json
from collections import defaultdict, Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageOps

ROOT = Path(__file__).resolve().parents[1]
W = ROOT.parent / "productguard-workspace"
DATA = W / "datasets/finegrain-17c618f8"
REPORT = W / "reports/finegrain"
MAN = W / "manifests"
REV = "17c618f809f87091e35533e0c4dacda065448d7d"
SHA = "09523852fe7b22f2f4c356ee209cd5384e18ecefdf512658e95ae1b0c7c42ad3"
RAW = DATA / "test-00000-of-00001.parquet"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        out = csv.DictWriter(f, fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def preview(im, mask, side):
    thumb = ImageOps.contain(im, (side, side), Image.Resampling.LANCZOS)
    m = mask.resize(thumb.size, Image.Resampling.NEAREST)
    tinted = Image.blend(thumb, Image.new("RGB", thumb.size, "#16debc"), 0.24)
    overlay = Image.composite(tinted, thumb, m)
    border = np.asarray(m.filter(ImageFilter.MaxFilter(3))) != np.asarray(m.filter(ImageFilter.MinFilter(3)))
    overlay.paste("#fb2859", (0, 0, *m.size), Image.fromarray(border))
    return thumb, overlay


def paste_center(canvas, im, x, y, side):
    canvas.paste(im, (x + (side - im.width) // 2, y + (side - im.height) // 2))


def overview(rows, page):
    side, cols = 234, 5
    width, height = side + 8, side + 33
    canvas = Image.new("RGB", (cols * width, ((len(rows)+cols-1)//cols)*height), "#edf1f5")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", 15)
    for k, r in enumerate(rows):
        x, y = (k % cols)*width+4, (k // cols)*height+3
        img = Image.open(REPORT / "overlays" / f"{r['row_idx']:03}.jpg")
        paste_center(canvas, ImageOps.contain(img, (side,side)), x, y, side)
        label = f"{r['row_idx']:03}   {r['priority'][0].upper()}   {r['fg_ratio']:.0%}"
        if r["same_image_rows"]:
            label += "  +" + r["same_image_rows"].replace("|",",")
        draw.text((x+4,y+side+3), label, fill="#14304c", font=font)
    canvas.save(REPORT / f"all_{page:02}.jpg", quality=92)


def main():
    for path in (DATA/"images", DATA/"masks", REPORT/"overlays", MAN):
        path.mkdir(exist_ok=True, parents=True)
    with RAW.open("rb") as f:
        check(hashlib.file_digest(f, "sha256").hexdigest() == SHA, "Parquet SHA256 mismatch")
    index = {int(r["row_idx"]): r for r in read_csv(DATA/"index.csv")}
    table = pq.read_table(RAW)
    check(len(index) == table.num_rows == 120, "unexpected row count")
    groups, rows = defaultdict(list), []
    for i, entry in enumerate(table.to_pylist()):
        idx = index[i]
        rgb, gray = (entry[key]["bytes"] for key in ("image", "mask"))
        im, mask = (Image.open(io.BytesIO(b)) for b in (rgb, gray))
        check((mask.mode, mask.format) == ("L", "PNG"), i)
        mode = im.mode
        ext = {"JPEG":"jpg", "PNG":"png", "WEBP":"webp"}[im.format]
        check(mode in ("L","RGB","RGBA") and im.getexif().get(274,1)==1, i)
        if mode == "RGBA":
            check(im.getextrema()[3] == (255,255), i)
        im = im.convert("RGB")
        w, h = im.size
        priority = "A" if min(w,h)>=1536 else "B" if min(w,h)>=1024 else "reserve"
        check(idx["dataset_revision"] == REV and idx["split"] == "test", i)
        check(im.size == mask.size and idx["priority"] == priority and int(idx["short_edge"]) == min(w,h), i)
        for key in ("image", "mask"):
            check((int(idx[key+"_width"]), int(idx[key+"_height"])) == im.size, i)
        hist = mask.histogram()
        check(hist[0] > 0 and hist[255] > 0 and hist[0]+hist[255] == w*h, i)
        digest = hashlib.sha256(im.tobytes()).hexdigest()
        groups[digest].append(i)
        image_path = DATA/"images"/f"{i:03}.{ext}"
        mask_path = DATA/"masks"/f"{i:03}.png"
        image_path.write_bytes(rgb)
        mask_path.write_bytes(gray)
        x0,y0,x1,y1 = mask.getbbox()
        rows.append(dict(row_idx=i, priority=priority, source_mode=mode, width=w, height=h,
                         image=str(image_path.relative_to(W)), mask=str(mask_path.relative_to(W)),
                         rgb_sha256=digest, mask_sha256=hashlib.sha256(gray).hexdigest(),
                         fg_ratio=round(hist[255]/(w*h),6), margin_px=min(x0,y0,w-x1,h-y1),
                         bbox_xyxy=f"{x0}|{y0}|{x1}|{y1}", same_image_rows="",
                         source_id=entry["image"]["path"], revision=REV))
        _, overlay = preview(im,mask,640)
        overlay.save(REPORT / "overlays" / f"{i:03}.jpg", quality=93)
    for r in rows:
        r["same_image_rows"] = "|".join(str(j) for j in groups[r["rgb_sha256"]] if j != r["row_idx"])
    write_csv(MAN/"finegrain_audit.csv", rows)
    for i in range(0,len(rows),30):
        overview(rows[i:i+30],i//30+1)
    summary = dict(revision=REV, parquet_sha256=SHA, rows=len(rows), unique_rgb=len(groups),
                   multiple_masks=[g for g in groups.values() if len(g)>1],
                   priorities=Counter(r["priority"] for r in rows), binary_masks=len(rows),
                   touches_frame=[r["row_idx"] for r in rows if not r["margin_px"]])
    (REPORT/"audit.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(summary)


if __name__ == "__main__":
    main()
