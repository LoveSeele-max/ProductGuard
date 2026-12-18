"""Render a contact sheet and verify saved files without invoking the models."""
import argparse
import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from safetensors.torch import load_file
from prepare_trial import OUT, CFG, W, digest, read_csv, write_csv


def build(model):
    root = OUT/model
    dest = W/"reports"/CFG["run"]/model
    dest.mkdir(parents=True,exist_ok=True)
    samples = [x for x in read_csv(OUT/"geometry.csv") if x["seed"]]
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", 18)
    sheet = Image.new("RGB",(1450, 1540),"#eff3f7")
    draw = ImageDraw.Draw(sheet)
    for x,name in enumerate(["Input","Repaint mask","A   Native","B   Composite"]):
        draw.text((55+x*350,15),name,font=font,fill="#172d3f")
    table = []
    for i, row in enumerate(samples):
        key = row["id"]
        folder, src = root/key, OUT/"inputs"/key
        rec = json.loads((folder/"record.json").read_text())
        assert rec["trial_sha256"]==digest(OUT/"trial.json")
        for name,sha in rec["files"].items():
            assert digest(folder/name)==sha
        state = load_file(folder/"initial.safetensors")
        assert set(state)=={"initial","noise"}
        assert all(t.isfinite().all() for t in state.values())
        assert list(state["noise"].shape)==rec["noise_shape"]
        original = Image.open(src/"image.png")
        mask = Image.open(src/"M.png")
        core = np.asarray(Image.open(src/"K.png"))==255
        a,b = [Image.open(folder/f"{k}_canvas.png") for k in "AB"]
        fg = np.asarray(mask)==0
        assert np.array_equal(np.asarray(b)[core],np.asarray(original)[core])
        assert np.array_equal(np.asarray(a)[~fg],np.asarray(b)[~fg])
        frames = [im.crop(rec["crop"]) for im in (original,mask,a,b)]
        for k,im in zip("AB",frames[2:]):
            assert np.array_equal(im,Image.open(folder/f"{k}.png"))
        draw.text((8,210+370*i),key,font=font,fill="#172d3f")
        for j,im in enumerate(frames):
            thumb = ImageOps.contain(im.convert("RGB"),(342,342),Image.Resampling.LANCZOS)
            sheet.paste(thumb,(55+j*350+(342-thumb.width)//2,52+i*370+(342-thumb.height)//2))
        summary = {k:rec[k] for k in ("id","seed","width","height","steps","seconds","cold",
                   "peak_allocated_mib","peak_reserved_mib","core_pixels","core_changed_pixels","core_max")}
        summary.update({k+"_sha256":v for k,v in rec["files"].items()})
        table.append(summary)
    # Coordinates are in the unpadded image and shared across model reports.
    crops = {"079":[(510,330),(550,550)], "040":[(285,255),(815,737)],
             "103":[(347,310),(625,715)], "043":[(275,670),(292,785)]}
    detail = Image.new("RGB",(1390,1090),"#eff3f7")
    markers = ImageDraw.Draw(detail)
    for k,label in enumerate(["Original","A","B"]*2):
        markers.text((60+k*220,15),label,font=font,fill="#172d3f")
    for i,row in enumerate(samples):
        key = row["id"]
        src = OUT/"inputs"/key
        ims = [Image.open(src/"image.png").crop(json.loads(row["crop"]))]
        ims.extend(Image.open(root/key/f"{k}.png") for k in "AB")
        markers.text((6,145+i*260),key,font=font,fill="#172d3f")
        for n,(x,y) in enumerate(crops[key]):
            for j,im in enumerate(ims):
                detail.paste(im.crop((x-108,y-120,x+108,y+120)),(58+(n*3+j)*220,48+i*260))
    detail.save(dest/"details.png")
    sheet.save(dest/"overview.jpg",quality=94,subsampling=0)
    write_csv(dest/"results.csv",table)
    print("Verified",len(table),"records in",root)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("model",choices=["sdxl","fill"])
    build(parser.parse_args().model)
