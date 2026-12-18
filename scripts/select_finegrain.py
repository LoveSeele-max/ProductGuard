"""Apply the visual review decisions and generate a self-contained review gallery."""
import base64
import io
import json
from collections import Counter

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy.ndimage import distance_transform_edt, label

from prepare_finegrain import ROOT, W, REPORT, MAN, read_csv, write_csv, check, preview, paste_center


def diagnose(row):
    m = Image.open(W / row["mask"])
    m.thumbnail((1024, 1024), Image.Resampling.NEAREST)
    p = np.array(m) == 255
    core = distance_transform_edt(p) > 16
    n = label(p, np.ones((3,3)))[1]
    return dict(core16_fraction=round(float(core.sum()/p.sum()), 5), components_1024=n)


def selection(audit):
    config = read_csv(ROOT/"configs/finegrain_selection.csv")
    excluded = {}
    for r in read_csv(ROOT/"configs/finegrain_exclusions.csv"):
        for i in r["row_ids"].split():
            check(i not in excluded, f"duplicate exclusion {i}")
            excluded[i] = r["reason"]
    samples = []
    for item in config:
        i = item["row_idx"]
        r = audit[i]
        check(int(r["margin_px"]) > 0 and r["priority"] in ("A","B"), i)
        check(item["trial"]=="0" or item["split"]=="dev", i)
        check(item["auto_mask"]=="0" or item["split"]=="holdout", i)
        samples.append({**item, **diagnose(r), **r})
    check(Counter(x["split"] for x in samples) == {"dev":8,"holdout":16}, "split")
    check(sum(int(x["trial"]) for x in samples)==4, "trial")
    check(sum(int(x["auto_mask"]) for x in samples)==6, "auto mask")
    check(len({x["rgb_sha256"] for x in samples})==24, "image repeated")
    keep = {x["row_idx"]: x for x in samples}
    check(set(keep).isdisjoint(excluded) and set(keep)|set(excluded)==set(audit), "review coverage")
    write_csv(MAN/"samples.csv", samples)
    review = [dict(row_idx=i, decision=keep[i]["split"] if i in keep else "skip",
                   reason=keep[i]["notes"] if i in keep else excluded[i],
                   **{k:r[k] for k in ("priority","fg_ratio","same_image_rows","image","mask")})
              for i,r in audit.items()]
    write_csv(MAN/"review.csv",review)
    return samples,review


def sheet(rows,split):
    rows = [r for r in rows if r["split"]==split]
    cw,ch,side = 351,216,163
    h = 86 + ch*((len(rows)+3)//4) + 42
    img = Image.new("RGB",(4*cw+28,h),"#f0f4f7")
    d = ImageDraw.Draw(img)
    def font(sz):
        return ImageFont.truetype("/usr/share/fonts/truetype/arphic/uming.ttc",sz)
    title = "开发集  /  8 件" if split=="dev" else "留出集  /  16 件"
    d.text((22,15),"ProductGuard    "+title,font=font(29),fill="#132c42")
    d.text((22,55),"左为原图，右为掩码叠图。青色表示商品，红线表示轮廓。",font=font(17),fill="#354f65")
    for k,r in enumerate(rows):
        x,y=16+cw*(k%4),86+ch*(k//4)
        d.rounded_rectangle((x,y,x+cw-10,y+ch-10),radius=8,fill="white")
        im=Image.open(W/r["image"]).convert("RGB")
        m=Image.open(W/r["mask"])
        a,b=preview(im,m,side)
        paste_center(img,a,x+5,y+5,side)
        paste_center(img,b,x+10+side,y+5,side)
        d.text((x+11,y+175),f"{int(r['row_idx']):03}   {r['name']}",font=font(18),fill="#132c42")
        tag="试跑" if r["trial"]=="1" else "自动分割" if r["auto_mask"]=="1" else ""
        d.text((x+252,y+175),tag,font=font(17),fill="#006c62")
    d.text((22,h-34),"Finegrain Product Masks Lite    /    17c618f8    /    编号对应原始 test 行号，从 0 开始",font=font(16),fill="#354f65")
    img.save(REPORT/f"{split}.jpg",quality=94,subsampling=0)


def encoded(im,fmt="JPEG"):
    b=io.BytesIO()
    im.save(b,format=fmt,quality=88)
    return "data:image/"+fmt.lower()+";base64,"+base64.b64encode(b.getvalue()).decode("ascii")


def gallery(samples,review):
    keep = {x["row_idx"]:x for x in samples}
    items = []
    for row in review:
        r=keep.get(row["row_idx"],{})
        im=Image.open(W/row["image"]).convert("RGB")
        m=Image.open(W/row["mask"])
        a,b=preview(im,m,640 if r else 360)
        mask=m.resize(a.size,Image.Resampling.NEAREST)
        item={**row, **{k:r.get(k,"") for k in ("name","trial","auto_mask","thin","core16_fraction","background")}}
        item.update(original=encoded(a),overlay=encoded(b),mask_view=encoded(mask,"PNG"))
        items.append(item)
    template=(ROOT/"scripts/gallery.html").read_text()
    (REPORT/"gallery.html").write_text(template.replace("__ITEMS__",json.dumps(items,ensure_ascii=False).replace("<","\\u003c")))


def main():
    audit={r["row_idx"]:r for r in read_csv(MAN/"finegrain_audit.csv")}
    samples,review=selection(audit)
    for split in ("dev","holdout"):
        rows=[r for r in samples if r["split"]==split]
        print(split,Counter(r["background"] for r in rows),Counter(r["priority"] for r in rows),
              "thin",sum(int(r["thin"]) for r in rows))
        sheet(samples,split)
    gallery(samples,review)


if __name__=="__main__":
    main()
