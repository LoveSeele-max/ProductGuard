"""Read-only verification of the six matched paths, with fixed-region diagnostics."""
import base64
import io
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps
from safetensors.torch import load_file

from prepare_finegrain import write_csv
from run_structure import (EXP, SCENE, RUN, REPORT, BASELINES, preflight, inputs,
                           directory, verify, check, geometry, components, injection)
from productguard.geometry import composite

TAGS="BFDGHI"
CROPS={"072":(296,675),"039":(720,518),"043":(280,586),"040":(308,257)}


def mae(a,b,region):
    return round(float(np.abs(a[region].astype(np.int16)-b[region]).mean()),4)


def grid(mask):
    # Nearest downsampling used by this version of the native SDXL mask processor.
    return mask[::8,::8]


def diagnose(key):
    image,c,r=inputs(key)
    thin,k=geometry(c,r)
    root=RUN/key
    for name,mask in (("thin",thin),("core",k),("repaint",~k)):
        np.testing.assert_array_equal(np.array(Image.open(root/f"{name}.png")),mask.astype(np.uint8)*255)
    z=torch.zeros((1,4,c.fg.shape[0]//8,c.fg.shape[1]//8))
    w0,w1=[injection(tag,r,thin).latent_weight(z) for tag in "HI"]
    boost=(w1>w0)[0,0].numpy()
    cells=np.repeat(np.repeat(boost,8,axis=0),8,axis=1)
    if not cells.any() or not cells[thin].all():
        raise ValueError("Thin grid coverage mismatch")
    geo=dict(id=key,fg=int(c.fg.sum()),thin=int(thin.sum()),old_core=int(r.core.sum()),
             new_core=int(k.sum()),retained_band=round(float((c.fg&~k).sum()/r.band.sum()),5),
             old_cc=components(r.core),new_cc=components(k),fg_grid_cc=components(grid(c.fg)),
             old_grid_cc=components(grid(r.core)),new_grid_cc=components(grid(k)),
             boosted_cells=int(boost.sum()),boosted_outside_fraction=round(float((~c.fg)[cells].mean()),5))
    records=[]
    frames={"source":image}
    for tag in TAGS:
        path=directory(key,tag)
        rec=verify(SCENE,key,BASELINES[tag]) if tag in BASELINES else check(key,tag)
        a,b=[np.array(Image.open(path/f"{letter}_canvas.png")) for letter in "AB"]
        np.testing.assert_array_equal(b,composite(c.rgb,a,r))
        np.testing.assert_array_equal(b[~c.fg],a[~c.fg])
        np.testing.assert_array_equal(b[r.core],c.rgb[r.core])
        for letter,arr in zip("AB",(a,b)):
            np.testing.assert_array_equal(c.crop(arr),np.array(Image.open(path/f"{letter}.png")))
        if tag in "DHI":
            trace=json.loads((path/"trace.json").read_text())
            if len(trace)!=19 or trace[9]["mean_abs_delta"]<=0:
                raise ValueError("Incomplete injection")
            sequence=[s["coefficient"] for s in trace]
            if tag=="D":
                coefficients=sequence
            if sequence!=coefficients:
                raise ValueError("Schedule drift")
            snapshots=load_file(path/"steps.safetensors")
            for i in (1,10,19):
                expected=(w1 if tag=="I" else w0)*sequence[i-1]
                torch.testing.assert_close(snapshots[f"{i:02}_weight"],expected,rtol=0,atol=1e-6)
        frames[tag]=Image.fromarray(b)
        frames[tag+"_raw"]=Image.fromarray(a)
        records.append(dict(id=key,tag=tag,seed=rec["seed"],new=int(tag not in BASELINES),
                            steps=rec["steps"],seconds=rec["seconds"],peak_mib=rec["peak_allocated_mib"],
                            raw_band=mae(a,c.rgb,r.band),post_band=mae(b,c.rgb,r.band),
                            raw_thin=mae(a,c.rgb,thin),post_thin=mae(b,c.rgb,thin),
                            mask_sha256=rec["mask_sha256"],raw_sha256=rec["files"]["A.png"],
                            post_sha256=rec["files"]["B.png"]))
    if len({row["mask_sha256"] for row in records[-3:]})!=1:
        raise ValueError("Guard masks differ")
    return records,geo,frames,c.box


def sheet(data, name, tags, detail=False, raw=False, *, dest=REPORT, names=None):
    names=names or {"B":"B  Standard", "F":"F  Open", "D":"D  Open + late",
           "G":"G  Guard", "H":"H  Guard + late", "I":"I  H + max pool"}
    side=284 if detail else 312
    size=side+10
    img=Image.new("RGB",(65+size*(len(tags)+1),62+size*len(data)),"#edf2f6")
    font=ImageFont.truetype("DejaVuSans-Bold.ttf",18)
    draw=ImageDraw.Draw(img)
    for j,label in enumerate(["Input"]+[names[t] for t in tags]):
        draw.text((62+size*j,18),label,font=font,fill="#126452" if label[0] in "GHIJKL" and j else "#17364e")
    for i,(key,(frames,box)) in enumerate(data.items()):
        y=54+size*i
        draw.text((8,y+side//2),key,font=font,fill="#17364e")
        for j,tag in enumerate(["source"]+[t+("_raw" if raw else "") for t in tags]):
            frame=frames[tag]
            if detail:
                x0,y0=CROPS[key]
                tile=frame.crop((x0-142,y0-142,x0+142,y0+142))
            else:
                tile=ImageOps.contain(frame.crop(box),(side,side),Image.Resampling.LANCZOS)
            img.paste(tile,(62+j*size+(side-tile.width)//2,y+(side-tile.height)//2))
    img.save(dest/name,quality=95,subsampling=0)


def gallery(data, rows, *, tags=TAGS, dest=REPORT, template_file="structure.html"):
    def png(frame):
        b=io.BytesIO()
        frame.save(b,format="PNG")
        return base64.b64encode(b.getvalue()).decode("ascii")

    result={}
    for key,(frames,box) in data.items():
        x,y=CROPS[key]
        l,t,r,b=box
        images={"P":png(frames["source"].crop(box))}
        for tag in tags:
            for letter,suffix in (("A","_raw"),("B","")):
                images[tag+letter]=png(frames[tag+suffix].crop(box))
        scores={row["tag"]:[row["raw_band"],row["post_band"]] for row in rows if row["id"]==key}
        result[key]=dict(box=[r-l,b-t,x-l,y-t],images=images,stats=scores)
    template=Path(__file__).with_name(template_file).read_text(encoding="utf-8")
    (dest/"compare.html").write_text(template.replace("__DATA__",json.dumps(result)),encoding="utf-8")


def main():
    preflight()
    REPORT.mkdir(parents=True,exist_ok=True)
    rows,geometry_rows,data=[],[],{}
    for key in EXP["ids"]:
        results,geo,frames,box=diagnose(key)
        data[key]=(frames,box)
        rows.extend(results)
        geometry_rows.append(geo)
        print(geo)
        print("tag raw_band post_band raw_thin post_thin")
        for r in results:
            print(*(r[k] for k in ("tag","raw_band","post_band","raw_thin","post_thin")))
    write_csv(REPORT/"comparison.csv",rows)
    write_csv(REPORT/"geometry.csv",geometry_rows)
    gallery(data,rows)
    sheet(data,"overview.jpg",TAGS)
    sheet(data,"raw.jpg",TAGS,raw=True)
    sheet(data,"details.png",TAGS,detail=True)
    sheet(data,"focus.png","BDHI",detail=True)
    sheet(data,"raw-details.png",TAGS,detail=True,raw=True)


if __name__=="__main__":
    main()
