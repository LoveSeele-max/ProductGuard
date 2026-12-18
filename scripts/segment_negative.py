"""CPU-only resegmentation. Run with JudgeGate's environment, via its public Rmbg class."""
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
from scipy import ndimage as ndi

ROOT=Path(__file__).resolve().parents[1]
CONFIG=json.loads((ROOT/"configs/negative-space.json").read_text())
W=ROOT.parent/"productguard-workspace"
D=W/"outputs"
REPORT=W/"reports"/CONFIG["run"]
JUDGE=Path(os.environ.get("JUDGEGATE",ROOT.parent/"JudgeGate"))
sys.path.insert(0,str(JUDGE/"src"))
from judgegate.tools import fg_segment


def metrics(p, q, gap, outer):
    # Retain components that overlap the known product, not disconnected props.
    ids,n=ndi.label(q,np.ones((3,3),bool))
    counts=np.bincount(ids[p],minlength=n+1)
    hit=counts>0
    hit[0]=False
    subject=hit[ids]
    result=dict(raw_oer=(q&~p).sum()/p.sum(),raw_iou=(p&q).sum()/(p|q).sum(),
                status="ok" if subject.any() else "no_overlap")
    stats={"oer":(subject&~p).sum()/p.sum(),"missing":(p&~subject).sum()/p.sum(),
           "iou":(p&subject).sum()/(p|subject).sum(),
           "gir":(subject&gap).sum()/gap.sum(),"outer_occupancy":(subject&outer).sum()/outer.sum()}
    for k,v in stats.items():
        result[k]=round(float(v),7) if subject.any() else ""
    return result,subject


def main():
    weights=Path(os.environ.get("RMBG_WEIGHTS",ROOT.parent/"JudgeGate-day0/models/rmbg-1.4/model.onnx"))
    with weights.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=CONFIG["segment_sha256"]:
            raise ValueError("Unexpected segmenter")
    model=fg_segment.Rmbg(weights)
    print("ORT",ort.__version__, "segmenter",hashlib.sha256(Path(fg_segment.__file__).read_bytes()).hexdigest())
    rows=[]
    REPORT.mkdir(exist_ok=True,parents=True)
    with (D/"trial-v1/geometry.csv").open(encoding="utf-8-sig") as f:
        meta={r["id"]:r for r in csv.DictReader(f)}
    for key in CONFIG["ids"]:
        out=REPORT/"masks"/key
        out.mkdir(exist_ok=True,parents=True)
        box=json.loads(meta[key]["crop"])
        src=D/"trial-v1/inputs"/key
        root=D/CONFIG["run"]/key
        p=Image.open(src/"P.png").crop(box)
        g=Image.open(root/"gap.png").crop(box)
        o=Image.open(root/"outer.png").crop(box)
        margin=CONFIG["crop_margin"]
        l,t,r,b=p.getbbox()
        roi=(max(l-margin,0),max(t-margin,0),min(r+margin,p.width),min(b+margin,p.height))
        paths={"source":src/"image.png",
               "B":(D/"trial-v1/sdxl"/key if meta[key]["seed"] else D/"dev-sdxl-v1/navy"/key/"standard")/"B_canvas.png",
               "I":D/"structure-v1"/key/"I/B_canvas.png",
               **{tag:root/tag/"B_canvas.png" for tag in "JKL"}}
        for tag,file in paths.items():
            im=Image.open(file).crop(box).convert("RGB")
            for view in ("crop","full"):
                crop=im.crop(roi) if view=="crop" else im
                mask=model.segment(crop,threshold=CONFIG["segment_threshold"]).mask
                aligned=Image.new("L",p.size)
                aligned.paste(mask,roi[:2] if view=="crop" else (0,0))
                result,q=metrics(*(np.asarray(x)>0 for x in (p,aligned,g,o)))
                rows.append(dict(id=key,tag=tag,view=view,gap_pixels=int((np.asarray(g)>0).sum()),
                                 image_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),**result))
                Image.fromarray(q.astype(np.uint8)*255).save(out/f"{tag}-{view}.png")
                print(key,tag,view,result["oer"],result["missing"],result["gir"],flush=True)
    with (REPORT/"segmentation.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    main()
