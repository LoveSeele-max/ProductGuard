"""Compare SDXL development paths using saved pixels, no new inference."""
import argparse
import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from safetensors.torch import load_file

from run_dev import DEV, ROWS, REPORT, folder, inputs, verify, pilot_check
from prepare_finegrain import write_csv


def paste(page, im, x, y, size):
    thumb=ImageOps.contain(im,(size,size),Image.Resampling.LANCZOS)
    page.paste(thumb,(x+(size-thumb.width)//2,y+(size-thumb.height)//2))


def render(scene,ids,modes):
    rows,signals=[],[]
    tags={"standard":("A standard","B standard"),"open":("E open","F open"),
          "early":("C early","D early"),"late":("C late","D late")}
    for start in range(0,len(ids),4):
        pages=[Image.new("RGB",(58+320*(len(modes)+1),1370),"#edf2f7") for _ in range(2)]
        font=ImageFont.truetype("DejaVuSans-Bold.ttf",18)
        for j,page in enumerate(pages):
            draw=ImageDraw.Draw(page)
            for n,label in enumerate(["Original"]+[tags[m][j] for m in modes]):
                draw.text((60+n*320,14),label,fill="#17364e",font=font)
        for i,key in enumerate(ids[start:start+4]):
            im,c,r=inputs(key)
            for page in pages:
                ImageDraw.Draw(page).text((8,194+330*i),key,fill="#17364e",font=font)
                paste(page,im.crop(c.box),55,48+330*i,314)
            for n,mode in enumerate(modes):
                path=folder(scene,key,mode)
                rec=verify(scene,key,mode)
                a,b=[np.asarray(Image.open(path/(letter+"_canvas.png"))) for letter in "AB"]
                if not (np.array_equal(c.rgb[r.core],b[r.core]) and np.array_equal(a[~c.fg],b[~c.fg])):
                    raise ValueError("Core or background check failed")
                for page,result in zip(pages,(a,b)):
                    paste(page,Image.fromarray(c.crop(result)),55+(n+1)*320,48+330*i,314)
                row={k:rec[k] for k in ("id","seed","width","height","steps","seconds","peak_allocated_mib","core_max")}
                row.update(raw_source_mae=round(float(np.abs(a.astype(np.int16)-c.rgb)[r.band].mean()),4),
                           composite_source_mae=round(float(np.abs(b.astype(np.int16)-c.rgb)[r.band].mean()),4),
                           scene=scene,mode=mode,reused=int(scene=="navy" and mode=="standard" and bool(ROWS[key]["seed"])),
                           image_sha256=rec["image_sha256"],mask_sha256=rec["mask_sha256"],
                           raw_sha256=rec["files"]["A.png"],composite_sha256=rec["files"]["B.png"])
                if mode=="open":
                    control=(a,b,rec["mask_sha256"])
                if mode in ("early","late"):
                    if control[2]!=rec["mask_sha256"]:
                        raise ValueError("Unmatched masks")
                    trace=json.loads((path/"trace.json").read_text())
                    if len(trace)!=19 or trace[9]["mean_abs_delta"]<=0:
                        raise ValueError("No injection effect")
                    for step in trace:
                        signals.append(dict(scene=scene,id=key,mode=mode,**step))
                    for tag,img,base in zip(("raw","composite"),(a,b),control[:2]):
                        diff=np.abs(img.astype(np.int16)-base)
                        row[tag+"_band_mae"]=round(float(diff[r.band].mean()),4)
                        row[tag+"_band_changed"]=round(float((diff[r.band]!=0).any(axis=1).mean()),6)
                else:
                    for tag in ("raw","composite"):
                        row[tag+"_band_mae"]=""
                        row[tag+"_band_changed"]=""
                rows.append(row)
        for page,version in zip(pages,("raw","composite")):
            page.save(REPORT/f"{scene}-{version}-{start//4+1}.jpg",quality=95,subsampling=0)
    write_csv(REPORT/f"{scene}.csv",rows)
    write_csv(REPORT/f"{scene}-trace.csv",signals)
    details(scene,modes)
    print(scene,len(rows),"records",sum(r["reused"] for r in rows),"reused")
    for m in modes[2:]:
        sub=[r for r in rows if r["mode"]==m]
        print(m,"mean band changes vs open", [round(np.mean([r[v+"_band_mae"] for r in sub]),3)
                                              for v in ("raw","composite")])


def details(scene, modes):
    # Unpadded content is sampled here in canvas coordinates (no additional resize).
    points={"079":(540,560), "040":(250,480), "103":(300,300), "043":(270,690),
            "008":(420,470), "039":(812,390), "072":(320,665), "056":(155,490)}
    ids=list(ROWS) if scene=="navy" else DEV["studio_ids"]
    page=Image.new("RGB",(60+262*(len(modes)+1),50+160*len(ids)),"#edf2f7")
    draw=ImageDraw.Draw(page)
    font=ImageFont.truetype("DejaVuSans-Bold.ttf",18)
    labels=dict(standard="B standard",open="F open",early="D early",late="D late")
    for i,title in enumerate(["Original"]+[labels[m] for m in modes]):
        draw.text((60+262*i,12),title,font=font,fill="#17364e")
    for i,key in enumerate(ids):
        x,y=points[key]
        draw.text((8,110+160*i),key,font=font,fill="#17364e")
        frames=[inputs(key)[0]]+[Image.open(folder(scene,key,m)/"B_canvas.png") for m in modes]
        for j,frame in enumerate(frames):
            page.paste(frame.crop((x-128,y-75,x+128,y+75)),(60+262*j,45+160*i))
    page.save(REPORT/(scene+"-detail.png"))


def pilot_sheet():
    page=Image.new("RGB",(1150,1140),"#edf2f7")
    font=ImageFont.truetype("DejaVuSans-Bold.ttf",18)
    draw=ImageDraw.Draw(page)
    for i,label in enumerate(("First 01","Middle 10","Final 19")):
        draw.text((235+305*i,12),label,fill="#17364e",font=font)
    for j,mode in enumerate(("early","late")):
        path=folder("navy","079",mode)
        snap=load_file(path/"steps.safetensors")
        trace=json.loads((path/"trace.json").read_text())
        for k,tag in enumerate(("W / 0.5","Mean |delta| / 0.2")):
            top=44+270*(2*j+k)
            draw.text((12,top+100),mode+"\n"+tag,fill="#17364e",font=font)
            for i,step in enumerate((1,10,19)):
                w=snap[f"{step:02}_weight"][0,0]
                change=(snap[f"{step:02}_after"].float()-snap[f"{step:02}_before"].float()).abs().mean(1)[0]
                data=[w/0.5,change/0.2][k]
                img=Image.fromarray((data.clamp(0,1)*255).byte().numpy())
                img=ImageOps.colorize(img,"#07172a","#ffce55").resize((240,240),Image.Resampling.NEAREST)
                x=228+305*i
                page.paste(img,(x,top))
                row=trace[step-1]
                label=f"sigma {row['sigma_after']:.3f}   coeff {row['coefficient']:.3f}" if k==0 else f"band MAE {row['mean_abs_delta']:.5f}"
                draw.text((x,top+242),label,fill="#16344f",font_size=16)
    page.save(REPORT/"pilot.png")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--studio",choices=["early","late"])
    args=p.parse_args()
    REPORT.mkdir(parents=True,exist_ok=True)
    pilot_check()
    pilot_sheet()
    render("navy",list(ROWS),["standard","open","early","late"])
    if args.studio:
        render("studio",DEV["studio_ids"],["standard","open",args.studio])
