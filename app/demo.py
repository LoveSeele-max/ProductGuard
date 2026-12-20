"""Local ProductGuard experiment UI. The web process never loads CUDA."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from uuid import uuid4

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"src"))
from productguard.editor import JOBS, SCENES, WORK, instruction, label_box, prepare_image, protect
from productguard.compositing.label import AlignmentError

os.environ.setdefault("GRADIO_TEMP_DIR", str(WORK/"gradio-cache"))
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
import gradio as gr
from PIL import Image, ImageDraw, ImageOps

SAMPLE = WORK / "reports/qwen21-scenes-v1/bath/008"
PREVIEW = (SAMPLE / "qwen.png").is_file() and (SAMPLE / "source.png").is_file()
SWITCH = bool(os.environ.get("PG_IDLE_CONTAINER_ID"))
NOTICE = "允许本次生成在 vLLM 空闲时暂停它，结束后自动恢复"
CACHE = Path(os.environ["GRADIO_TEMP_DIR"])


def open_png(path):
    with Image.open(path) as img:
        return img.copy()


def download(img, name):
    path = CACHE / uuid4().hex / name
    path.parent.mkdir(parents=True)
    img.save(path)
    return str(path)


def example():
    if not PREVIEW:
        return None
    return (open_png(SAMPLE/"source.png"), open_png(SAMPLE/"qwen.png"), "历史回放 · 008 圆盒")


def view(data, coords=""):
    if not data:
        return None, None, "", None, None, "上传一张商品照片开始。"
    src, edited, info = data
    return (data, src, coords, (src, edited) if edited else None,
            download(edited, "qwen.png") if edited else None, info)


def load_example():
    return (*view(example(), "325,414,533,622"), None, "图中银色的圆形磨砂膏盒",
            "拿着商品的手、手指和手臂", "浴室窗光", SCENES["浴室窗光"], "round")


def upload(path):
    try:
        img = prepare_image(path)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    return (*view((img, None, f"已载入 {img.width} × {img.height}，等待生成。")), None, "", "")


def point(data, coords, shape, evt: gr.SelectData):
    if not data:
        raise gr.Error("请先上传商品照片。")
    src = data[0]
    marked = src.copy()
    x, y = map(int, evt.index)
    old = coords.strip().split(",")
    draw = ImageDraw.Draw(marked)
    if len(old) != 2 or not all(i.isdigit() for i in old):
        draw.ellipse((x-7,y-7,x+7,y+7), fill="#00ceb6", outline="black", width=2)
        return f"{x},{y}", marked
    value = f"{coords},{x},{y}"
    try:
        box = label_box(src.size, value, shape)
    except ValueError as exc:
        gr.Warning(str(exc))
        return "", src
    if shape == "round":
        draw.ellipse(box, outline="#00b591", width=4)
    else:
        draw.rectangle(box, outline="#00b591", width=4)
    return ",".join(map(str,box)), marked


def reset(data):
    return ("", data[0] if data else None)


def apply_label(data, coords, shape):
    if not data or not data[1]:
        raise gr.Error("请先换景或载入历史样例。")
    src, raw, info = data
    start = time.perf_counter()
    try:
        restored, _, match = protect(src, raw, coords, shape)
    except AlignmentError:
        return (src,raw), download(raw,"qwen.png"), info+" · 标签匹配不可靠，已回退原生图。", None
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    ms = round(1000*(time.perf_counter()-start))
    zoom = Image.new("RGB", (900, 450), "white")
    for i, frame in enumerate((raw, restored)):
        part = ImageOps.contain(frame.crop(match.box).convert("RGB"), (448,448), Image.Resampling.LANCZOS)
        zoom.paste(part, (450*i + (450-part.width)//2, (450-part.height)//2))
    return ((raw,restored), download(restored,"restored.png"),
            f"{info} · 左为原生，右为恢复 · 匹配 {match.score:.2f} · CPU {ms} ms", zoom)


def original(data):
    if not data or not data[1]:
        raise gr.Error("暂无生成图。")
    src, raw, info = data
    return (src,raw), download(raw,"qwen.png"), info+" · 左为原图，右为原生换景", None


def generate(data, target, remove, scene, permit, progress=gr.Progress()):
    if not data:
        raise gr.Error("请先上传商品照片。")
    try:
        prompt = instruction(target, remove, scene)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    src = data[0]
    folder = JOBS / uuid4().hex
    folder.mkdir(parents=True, mode=0o700)
    src.save(folder/"source.png")
    (folder/"request.json").write_text(json.dumps(dict(prompt=prompt, seed=2026121805), ensure_ascii=False))
    env = dict(os.environ)
    if not permit:
        env.pop("PG_IDLE_CONTAINER_ID", None)
    with (folder/"worker.log").open("w") as log:
        proc = subprocess.Popen([sys.executable, str(HERE/"gpu_job.py"), str(folder)],
                                stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    progress(.02, desc="检查可用显存")
    last = None
    while True:
        path = folder/"status.json"
        if path.exists():
            event = json.loads(path.read_text())
            if event["state"] == "failed":
                raise gr.Error(event["message"])
            if event["state"] == "ready":
                break
            if last != event["state"]:
                last = event["state"]
                progress(dict(verify=.10, release=.25, render=.40)[last], desc=event["message"])
        if proc.poll() is not None:
            if path.exists() and json.loads(path.read_text())["state"] in ("failed","ready"):
                continue
            raise gr.Error("任务中断，请查看服务器上的 worker.log。")
        time.sleep(.6)
    rec = json.loads((folder/"native/record.json").read_text())
    raw = open_png(folder/"native/raw.png")
    info = (f"实时生成 · {folder.name[:8]} · 推理 {rec['inference_s']:.1f} 秒 · "
            f"峰值分配 {rec['peak_allocated_mib']/1024:.1f} GiB")
    return (src,raw,info), (src,raw), download(raw,"qwen.png"), info+" · 左为原图，右为原生换景", None


def build():
    with gr.Blocks(title="ProductGuard · 商品换景", delete_cache=(3600,86400)) as demo:
        state = gr.State(time_to_live=3600)
        gr.Markdown("# ProductGuard　商品换景\nQwen-Image 2.1　·　单次编辑　·　印字恢复可独立重试")
        with gr.Row():
            with gr.Column(scale=4):
                image = gr.Image(label="原图 · 点选两个对角可框定标签", height=315,
                                 interactive=False, format="png", buttons=["fullscreen"], elem_id="photo")
                with gr.Row():
                    add = gr.UploadButton("上传商品照", file_types=[".jpg",".jpeg",".png",".webp"])
                    sample = gr.Button("回放圆盒样例", visible=PREVIEW)
                with gr.Row():
                    target = gr.Textbox(label="保留商品", placeholder="单件可留空", max_lines=1)
                    remove = gr.Textbox(label="移除物体", placeholder="如右侧的桌子", max_lines=1)
                preset = gr.Radio(list(SCENES), value="暖灰棚拍", label="场景预设")
                scene = gr.Textbox(label="换景指令 · 可直接修改", value=SCENES["暖灰棚拍"], lines=2)
                permit = gr.Checkbox(label=NOTICE, value=False, visible=SWITCH)
                start = gr.Button("生成一张", variant="primary")
            with gr.Column(scale=5):
                compare = gr.ImageSlider(label="拖动查看差异", height=425, interactive=False,
                                         format="png", buttons=["fullscreen"], elem_id="compare")
                status = gr.Markdown("上传商品照或回放已有案例。")
                with gr.Row():
                    back = gr.Button("查看原生换景")
                    save = gr.DownloadButton("下载右图 PNG")
                with gr.Accordion("印字保护 · 可选，无需重新生成", open=True):
                    shape = gr.Radio([("圆形","round"),("矩形","rectangle")], label="标签形状", value="round")
                    coords = gr.Textbox(label="原图区域 · 左、上、右、下", placeholder="在左图点选左上角和右下角")
                    with gr.Row():
                        clear = gr.Button("清除选框")
                        fix = gr.Button("恢复印字", variant="primary")
                    zoom = gr.Image(label="印字局部 · 左原生 / 右恢复", format="png", interactive=False,
                                    buttons=["fullscreen"], height=260, elem_id="zoom")
        gr.Markdown("仅供本地研究。实时上传与生成记录保存在服务器。标签仅适用于清晰、正面、浅底深字的区域。")
        outputs = [state, image, coords, compare, save, status, zoom]
        example_outputs = outputs + [target, remove, preset, scene, shape]
        edits = [compare, save, status, zoom]
        event = dict(api_visibility="private", show_progress="hidden", concurrency_id="editor", concurrency_limit=1)
        if PREVIEW:
            demo.load(load_example, outputs=example_outputs, **event)
            sample.click(load_example, outputs=example_outputs, **event)
        add.upload(upload, add, outputs+[target, remove], **event)
        image.select(point, [state,coords,shape], [coords,image], **event)
        preset.input(lambda name: SCENES[name], preset, scene, **event)
        shape.input(reset, state, [coords,image], **event)
        clear.click(reset, state, [coords,image], **event)
        fix.click(apply_label, [state,coords,shape], edits, **event)
        back.click(original, state, edits, **event)
        start.click(generate, [state,target,remove,scene,permit], [state]+edits,
                    concurrency_id="editor", concurrency_limit=1, trigger_mode="once", api_visibility="private",
                    show_progress_on=[compare]).then(lambda: False, outputs=permit, **event)
    return demo


if __name__ == "__main__":
    os.umask(0o077)
    build().queue(max_size=6, api_open=False).launch(
        server_name="127.0.0.1", server_port=7860, share=False, max_file_size="20mb",
        enable_monitoring=False, footer_links=[], theme=gr.themes.Soft(primary_hue="teal",
        font=["system-ui", "Microsoft YaHei", "sans-serif"]), css=".gradio-container{max-width:1230px!important;margin:auto!important} #zoom:not(:has(img)){display:none}")
