"""Compare negative-space controls with cached B and I. No generation."""
import argparse
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from prepare_trial import read_csv, write_csv, digest
from run_negative import C, RUN, REPORT, path_for, verify, inputs
from run_dev import verify as dev_verify
from report_structure import gallery, sheet, mae
from productguard.geometry import composite

TAGS="BIJKL"
NAMES=dict(B="B  Standard",I="I  Structure",J="J  Plate init",K="K  J + gaps",L="L  K + outer")


def report(interactive):
    by_key={}
    scores=[]
    masks={(r["id"],r["tag"],r["view"]):r for r in read_csv(REPORT/"segmentation.csv")}
    for key in C["ids"]:
        im,c,r=inputs(key)
        frames=dict(source=im)
        gap=np.array(Image.open(RUN/key/"gap.png"))>0
        # Exploratory diagnostic, added after visually checking segmentation failures.
        # Count strong background gradients inside gaps, away from the real outline.
        interior=gap & (ndi.distance_transform_edt(~c.fg)>8)
        for tag in TAGS:
            path=path_for(key,tag)
            rec=dev_verify("navy",key,"standard") if tag=="B" else verify(key,tag)
            a,b=[np.array(Image.open(path/f"{v}_canvas.png")) for v in "AB"]
            np.testing.assert_array_equal(composite(c.rgb,a,r),b)
            np.testing.assert_array_equal(a[~c.fg],b[~c.fg])
            for v,arr in zip("AB",(a,b)):
                np.testing.assert_array_equal(c.crop(arr),np.array(Image.open(path/(v+".png"))))
            frames[tag]=Image.fromarray(b)
            frames[tag+"_raw"]=Image.fromarray(a)
            row=dict(id=key,tag=tag,seconds=rec["seconds"],peak_mib=rec["peak_allocated_mib"],
                     seed=rec["seed"],raw_band=mae(a,c.rgb,r.band),post_band=mae(b,c.rgb,r.band),
                     sha256=rec["files"]["B.png"])
            luma=b.astype(np.float32)@np.float32([0.2126,0.7152,0.0722])
            grad=np.hypot(ndi.sobel(luma,0),ndi.sobel(luma,1))/8
            row["interior_pixels"]=int(interior.sum())
            for threshold in (10,20,30):
                row[f"gradient_over_{threshold}"]=round(float((grad[interior]>threshold).mean()),7) if interior.any() else ""
            for view in ("crop","full"):
                obs=masks[key,tag,view]
                if obs["image_sha256"]!=digest(path/"B_canvas.png"):
                    raise ValueError("Stale measurement")
                for metric in ("oer","missing","gir","iou","outer_occupancy"):
                    row[view+"_"+metric]=obs[metric]
                pred=np.asarray(Image.open(REPORT/"masks"/key/f"{tag}-{view}.png"))>0
                fg=c.crop(c.fg)
                marked=c.crop(b).copy()
                for zone,color in ((pred&~fg,[255,35,90]),(fg&~pred,[0,240,208])):
                    marked[zone]=np.rint(0.25*marked[zone]+0.75*np.array(color))
                canvas=b.copy()
                c.crop(canvas)[:]=marked
                frames[tag+"_"+view]=Image.fromarray(canvas)
            scores.append(row)
            print(key,tag,round(row["post_band"],2),obs["status"])
        by_key[key]=(frames,c.box)
    write_csv(REPORT/"results.csv",scores)
    for stem,detail,raw in (("overview.jpg",False,False),("details.png",True,False),
                            ("raw.jpg",False,True),("raw-details.png",True,True)):
        sheet(by_key,stem,TAGS,detail,raw,dest=REPORT,names=NAMES)
    for view in ("crop","full"):
        data={k:({"source":f["source"],**{t:f[t+"_"+view] for t in TAGS}},box)
              for k,(f,box) in by_key.items()}
        sheet(data,view+"-seg.jpg",TAGS,dest=REPORT,names=NAMES)
    if interactive:
        gallery(by_key,scores,tags=TAGS,dest=REPORT,template_file="negative.html")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--html",action="store_true")
    report(parser.parse_args().html)
