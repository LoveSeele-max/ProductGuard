"""Build an offline development viewer and CSV, keeping all imagery outside Git."""
import csv
import json
import shutil
from types import SimpleNamespace

from PIL import Image, ImageDraw, ImageOps

from batch_qwen21 import OUT, prepare_plate, validate
from run_qwen21 import CONFIG, DEV, ROOT, TRIAL, WORK, digest, read_input, specification

REPORT = WORK / "reports" / CONFIG["run"]
SOURCE = WORK / "outputs" / TRIAL["run"]
LABELS = {
    "072": ("折叠椅", "交叉椅腿", [65, 470, 580, 963]),
    "039": ("紫色发梳", "梳背标记与齿缝", [208, 331, 844, 888]),
    "043": ("环形陶瓶", "瓶口与相邻摆件", [120, 460, 560, 850]),
    "040": ("跑鞋", "鞋跟与侧标", [135, 146, 670, 550]),
    "079": ("松露薯片袋", "包装与净含量", [296, 176, 920, 824]),
    "008": ("磨砂膏圆盒", "手指与标签", [234, 311, 632, 722]),
}


def history(item, row, seed):
    path = (SOURCE / "sdxl" / item if item in TRIAL["seeds"]
            else WORK / "outputs" / DEV["run"] / "navy" / item / "standard")
    with (ROOT / "docs/runs/navy.csv").open(encoding="utf-8-sig") as stream:
        ref, = (r for r in csv.DictReader(stream) if r["mode"] == "standard" and r["id"] == item)
    if ref["image_sha256"] != row["image_sha256"] or int(ref["seed"]) != seed:
        raise ValueError(f"Unpaired SDXL input: {item}")
    for tag, field in [("A", "raw_sha256"), ("B", "composite_sha256")]:
        if digest(path / f"{tag}.png") != ref[field]:
            raise ValueError(f"SDXL image changed: {item}/{tag}")
    return path, float(ref["seconds"])


def sheet(paths, size, columns, dest):
    rows = (len(paths) + columns - 1) // columns
    page = Image.new("RGB", (size * columns, (size+34) * rows), "#edf2f8")
    draw = ImageDraw.Draw(page)
    for i, (label, path) in enumerate(paths):
        with Image.open(path) as image:
            thumb = ImageOps.contain(image.convert("RGB"), (size-4, size-4))
        x, y = (i % columns)*size, (i // columns)*(size+34)
        page.paste(thumb, (x+(size-thumb.width)//2, y+32+(size-thumb.height)//2))
        draw.text((x+10, y+4), label, fill="#143351", font_size=19)
    page.save(dest)


def build():
    items, costs, overview = {}, [], []
    for item in CONFIG["items"]:
        image, row = read_input(item)
        name, focus, box = LABELS[item]
        dst = REPORT / item
        dst.mkdir(parents=True, exist_ok=True)
        plate = prepare_plate(item, row)
        shutil.copyfile(plate, dst / "plate.png")
        image.save(dst / "source.png")
        tags = ["source", "A", "B", "Q1", "Q2", "Q3"]
        if item == "072":
            tags.append("target")
        times = {}
        for tag in tags[3:]:
            args = SimpleNamespace(item=item, variant=tag, offload=False,
                                   plate=plate if tag == "Q3" else None)
            path = OUT / item / tag
            r = validate(path, specification(args, image, row))
            sec = r.get("inference_s", r.get("first_inference_s"))
            times[tag] = sec
            costs.append(dict(item=item, variant=tag, seed=r["seed"], status=r["status"],
                              width=image.width, height=image.height, steps=r["steps"],
                              first_in_process=r.get("first_in_process", True),
                              load_s=r.get("load_s", ""), inference_s=sec, save_s=r.get("save_s", ""),
                              **{k: r[k] for k in ("peak_allocated_mib", "peak_reserved_mib",
                                 "image_sha256", "plate_sha256", "canvas_sha256", "output_sha256",
                                 "runner_sha256")}))
            shutil.copyfile(path / "raw_canvas.png", dst / f"{tag}.png")
            shutil.copyfile(path / "record.json", dst / f"{tag}.json")
        base, times["B"] = history(item, row, r["seed"])
        times["A"] = times["B"]
        for tag in ("A", "B"):
            canvas = base / f"{tag}_canvas.png"
            meta = json.loads((base / "record.json").read_text())
            if digest(canvas) != meta["files"][canvas.name]:
                raise ValueError(f"SDXL canvas changed: {item}/{tag}")
            with Image.open(canvas) as im, Image.open(base / f"{tag}.png") as crop:
                if im.crop(r["crop"]).tobytes() != crop.tobytes():
                    raise ValueError(f"Bad crop: {item}/{tag}")
            shutil.copyfile(canvas, dst / canvas.name.replace("_canvas", ""))
        for tag in tags:
            with Image.open(dst / f"{tag}.png") as im:
                if im.size != image.size:
                    raise ValueError(f"Unexpected size: {item}/{tag}")
                im.crop(box).save(dst / f"{tag}-detail.png")
            if tag != "target":
                overview.append((f"{item}   {tag}", dst / f"{tag}.png"))
        sheet([(v, dst / f"{v}-detail.png") for v in tags[:6]], 430, 3, dst / "details.png")
        if item == "079":
            # Equal-size manual windows, used only to inspect the shifted seal.
            pair = []
            for tag, x, y in [("source", 437, 445), ("Q3", 390, 637)]:
                with Image.open(dst / f"{tag}.png") as im:
                    im.crop((x, y, x+372, y+168)).save(dst / f"{tag}-seal.png")
                pair.append((f"{tag}   ({x}, {y})", dst / f"{tag}-seal.png"))
            sheet(pair, 390, 2, dst / "seal.png")
        if item == "072":
            sheet([("Original", dst / "source.png"), ("Q1", dst / "Q1.png"),
                   ("Q1 + target", dst / "target.png")], 500, 3, REPORT / "target.png")
        items[item] = dict(name=name, focus=focus, box=box, tags=tags, times=times,
                           seed=r["seed"], size=list(image.size))
    sheet(overview, 300, 6, REPORT / "overview.png")
    with (REPORT / "costs.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(costs[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(costs)
    # Only show the archived review for the exact reviewed outputs.
    notes = ROOT / "docs/runs/qwen21-review.json"
    archived = ROOT / "docs/runs/qwen21-costs.csv"
    if notes.is_file() and archived.is_file():
        with archived.open() as f:
            reviewed = {(r["item"], r["variant"]): r["canvas_sha256"] for r in csv.DictReader(f)}
        if reviewed == {(r["item"], r["variant"]): r["canvas_sha256"] for r in costs}:
            for item, note in json.loads(notes.read_text()).items():
                items[item]["note"] = note
    data = dict(items=items, prompt=CONFIG["prompt"], constraint=CONFIG["constraint"],
                target=CONFIG["target_072"])
    template = (ROOT / "scripts/qwen21.html").read_text()
    (REPORT / "index.html").write_text(template.replace("__DATA__", json.dumps(data, ensure_ascii=False)))
    print(REPORT, len(costs), "verified records")


if __name__ == "__main__":
    build()
