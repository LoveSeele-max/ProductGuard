"""Verify paired development trials and render the same crops for both models."""
import json

import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps
from safetensors.torch import load_file

from prepare_models import LOCK
from prepare_trial import CFG, OUT, W, digest, read_csv
from report_trial import build


def verify_pair(row):
    key = row["id"]
    source = OUT/"inputs"/key
    expected = {
        "id": key, "seed": CFG["seeds"][key], "prompt": CFG["prompt"],
        "trial_sha256": digest(OUT/"trial.json"), "crop": json.loads(row["crop"]),
        "width": int(row["width"]), "height": int(row["height"]),
        "image_sha256": digest(source/"image.png"),
        "mask_sha256": digest(source/"M.png"),
        "core_pixels": int(row["core"]),
    }
    if expected["seed"] != int(row["seed"]) or digest(source/"K.png") != row["K_sha256"]:
        raise ValueError(f"Seed or core changed for {key}")
    for model in ("sdxl", "fill"):
        path = OUT/model/key
        rec = json.loads((path/"record.json").read_text())
        for field, value in dict(expected, model=model, config=CFG[model],
                                 revision=LOCK[model]["revision"]).items():
            if rec[field] != value:
                raise ValueError(f"{model} {key} mismatch: {field}")
        state = load_file(path/"initial.safetensors")
        if list(state["initial"].shape) != rec["initial_shape"]:
            raise ValueError(f"Initial latent shape mismatch: {model} {key}")
        if model == "fill":
            # At strength 1 the first sigma is 1. FLUX packs each 2x2 block.
            b, c, h, w = state["noise"].shape
            packed = state["noise"].reshape(b,c,h//2,2,w//2,2).permute(0,2,4,1,3,5)
            packed = packed.reshape(b,h*w//4,4*c)
            torch.testing.assert_close(packed, state["initial"], rtol=0, atol=0)
    print("Paired", key, expected["width"], expected["height"], expected["seed"])


def main():
    if CFG != json.loads((OUT/"trial.json").read_text()):
        raise ValueError("Trial configuration drift")
    rows = [r for r in read_csv(OUT/"geometry.csv") if r["seed"]]
    if len(rows) != 4 or set(CFG["seeds"]) != {r["id"] for r in rows}:
        raise ValueError("Expected four distinct trial IDs")
    for row in rows:
        verify_pair(row)
    for model in ("sdxl","fill"):
        build(model)
    labels = ["Original", "Mask", "SDXL   A", "SDXL   B", "FLUX   A", "FLUX   B"]
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", 21)
    sheet = Image.new("RGB",(2175,1520),"#eff3f7")
    draw = ImageDraw.Draw(sheet)
    for j, name in enumerate(labels):
        draw.text((62+j*352,18),name,font=font,fill="#006457" if j>=4 else "#172d3f")
    for i, row in enumerate(rows):
        key = row["id"]
        src = OUT/"inputs"/key
        crop = json.loads(row["crop"])
        views = [Image.open(src/name).crop(crop) for name in ("image.png","M.png")]
        views.extend(Image.open(OUT/model/key/name) for model in ("sdxl","fill")
                     for name in ("A.png","B.png"))
        draw.text((6,210+365*i),key,font=font,fill="#172d3f")
        for j, im in enumerate(views):
            thumb = ImageOps.contain(im.convert("RGB"),(344,344),Image.Resampling.LANCZOS)
            sheet.paste(thumb,(62+j*352+(344-thumb.width)//2,55+i*365+(344-thumb.height)//2))
    sheet.save(W/"reports"/CFG["run"]/"paired.jpg",quality=95,subsampling=0)


if __name__=="__main__":
    main()
