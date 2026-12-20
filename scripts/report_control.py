"""Build the local Qwen control contact sheets and a manifest without another GPU pass."""
import csv
from dataclasses import asdict
import json
from shutil import copyfile
import time

import numpy as np
from PIL import Image, ImageDraw

from run_control import CFG, OUT, REPORT, ROOT, baseline, digest, inputs, plan, verify_traces
from productguard.compositing.print_detail import AlignmentError, recover_print

POLYGONS = json.loads((ROOT/"configs/qwen21-print.json").read_text())
CROPS = {"008": (355, 420, 675, 710), "079": (365, 350, 685, 530)}
NAMES = ["native", "both", "simple", "vae", "flow"]
LABELS = ["原图输入 · T2", "抠图 · T2", "抠图 · 只写场景", "仅替换 VAE 参考", "VAE + 去噪保护"]
DETAIL = ["reference", "simple", "vae", "flow", "ink"]
CLOSE = ["参考图", "抠图 · 只写场景", "仅替换 VAE 参考", "VAE + 去噪保护", "VAE + 局部印字"]


def contact(folder, names, crop, filename):
    tiles = []
    for name in names:
        with Image.open(folder / (name+".png")) as im:
            rgb = im.convert("RGB")
        tiles.append(rgb.crop(crop) if crop else rgb.resize((320, 320), Image.Resampling.LANCZOS))
    sheet = Image.new("RGB", (320*len(tiles), tiles[0].height))
    for i, tile in enumerate(tiles):
        sheet.paste(tile, (i*320, 0))
    sheet.save(folder / filename)


def apply_ink(folder, ref, matte, item, method, suffix, fits, key):
    with Image.open(folder/(method+".png")) as frame:
        frame.load()
        start = time.perf_counter()
        try:
            ink, mask, fit = recover_print(ref, frame, matte, POLYGONS[item])
        except AlignmentError as exc:
            ink, mask = frame.copy(), Image.new("L", frame.size)
            fits[key] = dict(applied=False, reason=str(exc))
        else:
            fits[key] = dict(applied=True, **asdict(fit))
        fits[key]["cpu_ms"] = round(1000*(time.perf_counter()-start), 2)
        ink.save(folder/(suffix+".png"))
        mask.save(folder/(suffix+"-mask.png"))
        with Image.open(folder/(suffix+".png")) as saved, Image.open(folder/(suffix+"-mask.png")) as read_mask:
            delta = np.any(np.asarray(saved) != np.asarray(frame), axis=-1)
            if delta[np.asarray(read_mask)==0].any() or not np.array_equal(
                    np.asarray(saved.getchannel("A")), np.asarray(frame.getchannel("A"))):
                raise ValueError("Ink recovery escaped the mask or changed alpha")
            fits[key].update(changed=int(delta.sum()), sha256=digest(folder/(suffix+".png")))

def section(scene, item, rows, fits):
    image, row, ref, matte, _ = inputs(item)
    args, old = baseline(item, scene, image, row)
    key = f"{scene}/{item}"
    folder = REPORT/key
    folder.mkdir(exist_ok=True, parents=True)
    image.save(folder/"source.png")
    ref.save(folder/"reference.png")
    matte.save(folder/"matte.png")
    panel = ref.copy()
    ImageDraw.Draw(panel).polygon([tuple(p) for p in POLYGONS[item]], outline="#ec4164", width=2)
    panel.save(folder/"panel.png")
    for name in NAMES:
        path = old if name == "native" else OUT/key/name
        rec = json.loads((path/"record.json").read_text())
        trace = rec.get("trace", {})
        copyfile(path/"raw.png", folder/(name+".png"))
        rows.append(dict(scene=scene, item=item, method=name, seed=rec["seed"],
                         inference_s=rec["inference_s"], load_s=rec.get("load_s", ""),
                         peak_allocated_mib=rec["peak_allocated_mib"],
                         output_sha256=rec["output_sha256"], noise_sha256=trace.get("noise_sha256", ""),
                         reference_latents_sha256=trace.get("reference_latents_sha256", ""),
                         prompt=rec["prompt"]))
    for method, suffix in (("vae", "ink"), ("simple", "simple-ink")):
        apply_ink(folder, ref, matte, item, method, suffix, fits, key+"/"+suffix)
    if item == "008":
        # A blank part of the green stripe, chosen after inspecting these development images.
        patch = (383, 529, 402, 548)
        tint = {}
        for name in DETAIL+["simple-ink"]:
            with Image.open(folder/(name+".png")) as sample:
                rgb = np.asarray(sample.crop(patch).convert("RGB")).mean(axis=(0, 1))
                tint[name] = rgb.round(1).tolist()
        fits[key+"/tint"] = dict(sample_box=patch, sample_rgb=tint)
    contact(folder, NAMES, None, "scenes.png")
    contact(folder, DETAIL, CROPS[item], "detail.png")

    def strip(names, titles, filename):
        links = "".join(f'<a href="{key}/{n}.png">{t}</a>' for n, t in zip(names, titles))
        return f'<div class="row">{links}</div><a href="{key}/{filename}"><img src="{key}/{filename}" alt="{key}"></a>'

    contact(folder, ["reference", "simple", "simple-ink", "vae", "ink"], CROPS[item], "ink-compare.png")
    title = {"008": "008 磨砂膏", "079": "079 松露薯片"}[item]
    lighting = {"studio": "暖灰棚拍", "navy": "深蓝展台"}[scene]
    caption = "已恢复" if fits[key+"/ink"]["applied"] else "匹配失败，沿用 VAE 版"
    simple = "已恢复" if fits[key+"/simple-ink"]["applied"] else "匹配失败，沿用抠图版"
    return f"""<section><h2>{title} · {lighting}</h2>
    <p><a href="{key}/source.png">输入照片</a>　<a href="{key}/reference.png">灰底参考</a>　
    <a href="{key}/matte.png">商品掩码</a>　<a href="{key}/panel.png">手选印字区域</a></p>
    {strip(NAMES, LABELS, "scenes.png")}
    {strip(DETAIL, CLOSE, "detail.png")}
    <p>局部印字{caption}　<a href="{key}/ink-mask.png">实际作用范围</a>　种子 {args.seed}</p>
    <details><summary>展开两种输入方式的印字恢复对照</summary>
    {strip(["reference", "simple", "simple-ink", "vae", "ink"], ["参考图", "抠图 · 只写场景", "抠图 + 局部印字", "仅替换 VAE 参考", "VAE + 局部印字"], "ink-compare.png")}
    <p>抠图版{simple}　<a href="{key}/simple-ink-mask.png">实际作用范围</a></p></details>
    <details><summary>展开 T2 指令与 VAE 恢复前后对照</summary><p>{args.prompt}</p>
    <div class="compare"><img src="{key}/vae.png" alt="VAE"><img src="{key}/ink.png" alt="VAE + 印字"></div>
    </details></section>"""


def main():
    if plan(simple=True):
        raise SystemExit("Finish the controlled and scene-only runs before reporting")
    verify_traces(simple=True)
    rows, fits = [], {}
    content = "".join(section(scene, item, rows, fits) for item in CFG["items"]
                      for scene in ("navy", "studio"))
    html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1"><title>ProductGuard | 图像条件与去噪</title>
    <style>body{font:16px/1.6 system-ui,sans-serif;color:#152f41;background:#edf2f5;margin:3% auto;width:94%;max-width:1600px}
    h1,h2{line-height:1.25}section{background:white;padding:2%;margin:2em 0;border-radius:16px;overflow:auto}
    .row{display:grid;grid-template-columns:repeat(5,1fr);text-align:center;min-width:790px;margin:16px 0 6px}
    a{color:#07577e;text-underline-offset:4px}img{display:block;width:100%;min-width:790px}.compare{display:flex}
    .compare img{width:50%;min-width:480px}summary{cursor:pointer}</style>
    <h1>ProductGuard　图像条件与去噪</h1>
    <p>每件商品沿用一个种子，比较两种灯光。点击列名看完整 PNG，点击拼图看原尺寸。第二排截取相同坐标，列顺序与第一排不同。</p>
    <p>T2 点名商品并指定要移除的物体。抠图组两条路径共用灰底参考，VAE 组保留原图供视觉语言模型理解指令。
    去噪保护和局部印字分别从 VAE 组出发。局部印字使用手选区域，未再次生成。</p>"""
    (REPORT/"index.html").write_text(html+content+"</html>", encoding="utf-8")
    with (REPORT/"results.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (REPORT/"print.json").write_text(json.dumps(fits, ensure_ascii=False, indent=2)+"\n")
    print(REPORT, fits)


if __name__ == "__main__":
    main()
