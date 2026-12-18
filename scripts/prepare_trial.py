"""Freeze shared inputs for both pipelines and inspect mask geometry on dev only."""
import hashlib
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps
import numpy as np

from prepare_finegrain import ROOT, W, MAN, read_csv, write_csv
sys.path.insert(0, str(ROOT / "src"))
from productguard.geometry import canvas, regions

CFG = json.loads((ROOT/"configs/trial.json").read_text())
OUT = W/"outputs"/CFG["run"]


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def save_image(array, path):
    if array.dtype == bool:
        array = array.astype(np.uint8)*255
    elif array.dtype != np.uint8:
        array = np.rint(255*np.clip(array, 0, 1)).astype(np.uint8)
    Image.fromarray(array).save(path)


def diagnostic(c, r, path, widths):
    tiles = [("Original",c.rgb), ("P  foreground", c.fg), ("d / 32", r.distance/32),
             ("K  core", r.core), ("Inner band", r.band), ("M = 1 - P", ~c.fg),
             ("M = 1 - K", ~r.core), ("W max (x2)", 2*r.weight), ("Alpha", r.alpha)]
    tiles.extend((f"Core: {radius}px fixed", c.fg & (r.distance>radius)) for radius in widths)
    sheet = Image.new("RGB",(1200, 3*325),"#edf2f6")
    d = ImageDraw.Draw(sheet)
    for i,(name,arr) in enumerate(tiles):
        x,y = (i%4)*300, (i//4)*325
        img = Image.fromarray(arr if arr.dtype==np.uint8 else np.uint8(255*np.clip(arr,0,1)))
        img = ImageOps.contain(img.convert("RGB"),(290,290))
        sheet.paste(img,(x+(300-img.width)//2,y+3))
        d.text((x+10,y+295),name,fill="#0b3244",font_size=17)
    sheet.save(path)


def prepare():
    dev = [r for r in read_csv(MAN/"samples.csv") if r["split"]=="dev"]
    trials = [f"{int(r['row_idx']):03}" for r in dev if r["trial"]=="1"]
    if len(dev)!=8 or set(trials)!=set(CFG["seeds"]) or len(trials)!=4:
        raise ValueError("Development split or trial IDs changed")
    out = OUT/"inputs"
    out.mkdir(exist_ok=True, parents=True)
    if (OUT/"trial.json").exists() and json.loads((OUT/"trial.json").read_text()) != CFG:
        raise ValueError("Change run name before changing a frozen config")
    rows = []
    widths = (8,16,24)
    for item in dev:
        key = f"{int(item['row_idx']):03}"
        directory = out/key
        directory.mkdir(exist_ok=True)
        with Image.open(W/item["image"]) as im, Image.open(W/item["mask"]) as m:
            if (hashlib.sha256(im.convert('RGB').tobytes()).hexdigest()!=item["rgb_sha256"]
                    or digest(W/item["mask"])!=item["mask_sha256"]):
                raise ValueError(f"Source hash mismatch: {key}")
            c = canvas(im,m,CFG["long_edge"],CFG["multiple"])
        r = regions(c.fg,CFG["radius"],CFG["thin_fraction"])
        arrays = {"image":c.rgb, "P":c.fg, "M":~c.fg, "K":r.core, "M_open":~r.core,
                  "alpha":r.alpha,"band":r.band,"weight":r.weight}
        for name, arr in arrays.items():
            path = directory/(name+".png")
            if path.exists():
                with Image.open(path) as old:
                    expected = arr if arr.dtype == np.uint8 else np.rint(arr.astype(np.float32)*255).astype(np.uint8)
                    if not np.array_equal(old, expected):
                        raise ValueError(f"Frozen image mismatch: {path}")
            else:
                save_image(arr,path)
        diagnostic(c,r,directory/"regions.png",widths)
        stats = dict(id=key,seed=CFG["seeds"].get(key,""),width=c.rgb.shape[1],height=c.rgb.shape[0],
                     crop=list(c.box),fg=int(c.fg.sum()),core=int(r.core.sum()),
                     core_fraction=round(r.core.sum()/c.fg.sum(),5))
        for width in widths:
            stats[f"fixed_{width}"]=round((r.distance>width).sum()/c.fg.sum(),5)
        for name in ["image","M","K"]:
            stats[name+"_sha256"]=digest(directory/(name+".png"))
        rows.append(stats)
    write_csv(OUT/"geometry.csv",rows)
    (OUT/"trial.json").write_text(json.dumps(CFG,indent=2)+"\n")
    for row in rows:
        print(row["id"],row["width"],row["height"],row["fixed_16"],row["core_fraction"])


if __name__=="__main__":
    prepare()
