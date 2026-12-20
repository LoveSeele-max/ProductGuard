"""Offline evidence page for the print alignment diagnostic."""
import json
from pathlib import Path
from shutil import copyfile

from PIL import Image, ImageDraw, ImageFont

from run_alignment import CFG, OUT, REPORT, baseline, digest, inputs, label, plan, previous, verify

TITLE = {"fixed":"固定保护", "late":"延后但固定", "follow":"强制跟随", "adaptive":"自适应保护",
         "simple":"无保护", "ref":"参考图", "23":"第 23 步预测", "29":"第 29 步预测"}
REASONS = {"weak":"粗匹配弱", "ambiguous":"位置歧义", "poor_fit":"精匹配弱", "unstable":"两次不稳",
           "follow":"匹配通过", "already_close":"已接近参考", "missing":"缺少匹配",
           "invalid":"数值异常", "invalid_support":"选区异常"}
CROPS = {"031":(110,584,690,906), "008":(308,352,722,746), "118":(340,413,768,853)}


def grid(tiles, crop, cols, path):
    file = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
    font = ImageFont.truetype(str(file), 20, index=2) if file.exists() else None
    w, h = crop[2]-crop[0], crop[3]-crop[1]
    out = Image.new("RGB", ((w+6)*cols+6, (h+52)*((len(tiles)+cols-1)//cols)+6), "#eef3f8")
    d = ImageDraw.Draw(out)
    for i,(name, view) in enumerate(tiles):
        x, y = (i%cols)*(w+6)+6, (i//cols)*(h+52)
        d.text((x+w//2, y+24), name if font else str(i+1), fill="#112d51", font=font, anchor="mm")
        with Image.open(view) as im:
            out.paste(im.convert("RGB").crop(crop), (x, y+52))
    out.save(path)


def case_view(case, entries):
    tag = label(case)
    folder = REPORT/tag
    folder.mkdir(parents=True, exist_ok=True)
    _, _, ref, _, panels = inputs(case)
    ref.save(folder/"ref.png")
    base = baseline(case)
    copyfile(base/"raw.png", folder/"simple.png")
    keys = ["ref", "simple"]
    for mode in case["modes"]:
        path = OUT/tag/mode
        rec = previous.record(path)
        t = rec["trace"]
        if mode != "simple":
            keys.append(mode)
            copyfile(path/"raw.png", folder/(mode+".png"))
        for p in t["previews"]:
            src = path/f"preview-{p['step']}.png"
            p["png_sha256"] = digest(src)
            copyfile(src, folder/f"{mode}-{p['step']}.png")
        entries[tag+"/"+mode] = dict(output_sha256=rec["output_sha256"],
            baseline_sha256=digest(base/"raw.png"), prompt=rec["prompt"], seed=rec["seed"],
            inference_s=rec["inference_s"], load_s=rec.get("load_s"), peak_allocated_mib=rec["peak_allocated_mib"],
            noise_sha256=t["noise_sha256"], reference_latents_sha256=t["reference_latents_sha256"],
            active_steps=[i for i,_,a in t["steps"] if a], previews=t["previews"], panels=t["panels"])
    tiles = [(TITLE[k], folder/(k+".png")) for k in keys]
    grid(tiles, CROPS[case["key"]], 3, folder/"compare.png")
    if "late" in keys:
        grid(tiles, (462,169,754,460), 3, folder/"lid.png")
        seq = [(TITLE[m]+" · "+TITLE[s], folder/f"{m}-{s}.png") if s!="raw" else
               (TITLE[m]+" · 成片",folder/(m+".png")) for m in ("fixed","late") for s in ("23","29","raw")]
        grid(seq, CROPS[case["key"]], 3, folder/"steps.png")
    scene = "深蓝" if case["scene"]=="navy" else "暖灰"
    title = {"031":"031 面霜", "008":"008 磨砂膏", "118":"118 滴管瓶"}[case["key"]]
    run = entries[tag+"/adaptive"]
    same = run["baseline_sha256"] == run["output_sha256"]
    caption = "文件与无保护版完全相同" if same else "实际干预步骤 "+", ".join(map(str,run["active_steps"]))
    lines = []
    for p in run["panels"]:
        region = ["罐盖", "罐身"][p["index"]] if case["key"]=="031" else "标签"
        m = p["poses"][-1]
        loc = f'中心偏移 ({m["dx"]:+g}, {m["dy"]:+g}) px，缩放 {m["scale"]:.3f}，局部相关 {m["score"]:.3f}' if m else "无有效估计"
        state = "跟随" if p["applied"] else "跳过"
        lines.append(f'<li><b>{region} · {state}</b>　{REASONS[p["decision"]]}。{loc}</li>')
    links = "　".join(f'<a href="{tag}/{k}.png">{TITLE[k]}</a>' for k in keys)
    links += "　" + "　".join(f'<a href="{tag}/adaptive-{s}.png">{TITLE[s]}</a>' for s in ("23","29"))
    extra = ""
    if "late" in keys:
        extra = f"""<details><summary>罐盖印字及重影出现的时间</summary>
        <img src="{tag}/lid.png"><img src="{tag}/steps.png"></details>"""
    return f"""<section><h2>{title} · {scene} · {case["seed"]}</h2><p>{links}</p>
    <a href="{tag}/compare.png"><img src="{tag}/compare.png"></a><p>自适应版　{caption}</p>
    <ul>{''.join(lines)}</ul>{extra}</section>"""


def main():
    if plan():
        raise SystemExit("Incomplete run")
    verify()
    entries = {}
    cards = "".join(case_view(case, entries) for case in CFG["cases"])
    html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
    <title>ProductGuard · 印字空间对齐</title><style>
    body{margin:3% auto;width:94%;max-width:1520px;background:#edf2f7;color:#132943;font:16px/1.6 system-ui,sans-serif}
    section{padding:1.6%;margin:20px 0;background:white;border-radius:14px}a{color:#185485}
    img{display:block;width:100%;margin:14px 0}summary{cursor:pointer}h2{margin:0}b{color:#105d55}</style>
    <h1>印字位置变化后，何时应该跟随？</h1>
    <p>每张成片独立进行一次 40 步编辑。局部图使用相同坐标，可点击列名查看完整 PNG。
    第 23、29 步展示模型在当时预测的干净图，推理时未读取最终成片。下方记录自适应版的分区操作。
    匹配分数用于判断对齐可靠性，不能说明文字完全正确。</p>
    <p>先看首组下排。延后保护仍按原位置写入。强制跟随接受低分匹配。自适应保护只使用通过检查的区域。</p>"""
    (REPORT/"index.html").write_text(html+cards+'<a href="trace.json">轨迹与文件摘要</a></html>')
    (REPORT/"trace.json").write_text(json.dumps(entries, ensure_ascii=False, indent=2)+"\n")
    print(REPORT)


if __name__ == "__main__":
    main()
