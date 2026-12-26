"""Export source/native triplets for one frozen application path, retaining full PNGs."""
import csv
import json
import sys
from pathlib import Path
from shutil import copyfile

from PIL import Image, ImageDraw, ImageFont, ImageOps

import run_delivery as d

sys.path.insert(0, str(d.ROOT))
from web.build import render_gallery

TASKS = json.loads(d.TASKS.read_text())
ROOT = d.REPORT
SCENES = ["kitchen", "navy"]


def product(key, rows):
    pair = [t for t in TASKS["tasks"] if t["item"] == key]
    if [t["scene"] for t in pair] != SCENES:
        raise ValueError("Expected both scenes")
    folder = ROOT/key
    folder.mkdir(parents=True, exist_ok=True)
    copyfile(d.OUT/"inputs"/key/"source.png", folder/"source.png")
    tiles = ["source"]+SCENES
    for task in pair:
        if d.check_task(task) is not None:
            raise ValueError("Missing output")
        path = d.OUT/task["path"]
        result = json.loads((path/"record.json").read_text())
        dest = folder/(task["scene"]+".png")
        copyfile(path/"raw.png",dest)
        if d.digest(dest) != result["output_sha256"]:
            raise ValueError("Changed copy")
        rows.append(dict(item=key, name=task["name"], scene=task["scene"], shard=task["shard"],
                         width=task["crop"][2]-task["crop"][0], height=task["crop"][3]-task["crop"][1],
                         steps=result["steps"], load_s=result.get("load_s",""),
                         inference_s=result["inference_s"], save_s=result["save_s"],
                         peak_allocated_mib=result["peak_allocated_mib"],
                         output_sha256=result["output_sha256"], status=result["status"]))
    font_file = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
    font = ImageFont.truetype(str(font_file), 21, index=2) if font_file.exists() else None
    board = Image.new("RGB", (1584,582), "#eef3f7")
    pen = ImageDraw.Draw(board)
    for i, tag in enumerate(tiles):
        with Image.open(folder/(tag+".png")) as im:
            rgb = ImageOps.contain(im.convert("RGB"), (520,520), Image.Resampling.LANCZOS)
        label = [key+" · "+pair[0]["name"], "木质厨房 · 侧窗暖光", "深蓝展台 · 冷轮廓光"][i] if font else key+" "+tag
        pen.text((266+526*i,26), label,font=font, fill="#17385a",anchor="mm")
        board.paste(rgb,(6+526*i+(520-rgb.width)//2,54+(520-rgb.height)//2))
    board.save(folder/"pair.png")
    return pair[0]


def main():
    if d.pending(d.manifest()):
        raise SystemExit("Incomplete run")
    rows = []
    products = [product(t["item"], rows) for t in TASKS["tasks"] if t["scene"]=="kitchen"]
    with (ROOT/"results.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    review = d.ROOT/"docs/runs/qwen21-delivery-review.json"
    if review.exists():
        checks = json.loads(review.read_text())
        if set(checks) != {t["item"] for t in products}:
            raise ValueError("Review coverage mismatch")
        with (d.ROOT/"docs/runs/qwen21-delivery.csv").open(encoding="utf-8-sig") as stream:
            old = list(csv.DictReader(stream))
        if [(r["item"],r["scene"],r["output_sha256"]) for r in rows] != [
                (r["item"],r["scene"],r["output_sha256"]) for r in old]:
            raise ValueError("These are not the reviewed outputs")
        data = dict(products=products, observations=checks, scenes=d.CFG["scenes"])
        html = render_gallery(data)
        (ROOT/"index.html").write_text(html,encoding="utf8")
    print(ROOT, len(rows), "verified outputs")


if __name__=="__main__":
    main()
