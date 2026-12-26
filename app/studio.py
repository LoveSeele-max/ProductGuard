"""ProductGuard web presentation. Keep all v1 image operations and request handlers intact."""
import os

# demo.py is a hash-pinned historical component. Import its handlers without
# executing its legacy UI or changing the original upload and GPU path.
from demo import (
    NOTICE, PREVIEW, SCENES, SWITCH, apply_label, generate, gr, load_example,
    original, point, reset, upload,
)


def choose_corner(data, previous, shape, evt: gr.SelectData):
    """Serialize clicks on the server even when the second precedes the first repaint."""
    value, marked = point(data, previous or "", shape, evt)
    return value, marked, value if value.count(",") == 1 else ""


def fresh_photo(path):
    return (*upload(path), "")


def replay():
    return (*load_example(), "")


def clear_region(data):
    return (*reset(data), "")


def build():
    from presentation import bar, view_buttons

    def markup(content, name):
        return gr.HTML(content, elem_id=name, apply_default_css=False, padding=False, container=False)

    with gr.Blocks(title="换景工作台 ｜ ProductGuard", delete_cache=(3600,86400)) as demo:
        state = gr.State(time_to_live=3600)
        pending_corner = gr.State(value="", time_to_live=3600)
        markup(bar(), "studio-header")
        with gr.Row(elem_id="pg-main"):
            with gr.Column(scale=4, min_width=320, elem_id="controls"):
                with gr.Row(elem_id="controls-title"):
                    markup("<h1>商品换景</h1>", "edit-heading")
                    sample = gr.Button("回放圆盒样例", visible=PREVIEW, elem_id="show-sample",
                                       size="sm", min_width=122)
                with gr.Row(elem_id="source-row"):
                    image = gr.Image(label="原图", show_label=False, height=162,
                                     interactive=False, format="png", buttons=["fullscreen"],
                                     min_width=128, elem_id="photo")
                    with gr.Column(min_width=140, elem_id="source-actions"):
                        add = gr.UploadButton("上传商品照", file_types=[".jpg",".jpeg",".png",".webp"],
                                              elem_id="pick-file")
                        markup('<p>JPG、PNG 或 WebP<br>最大 20 MB</p>'
                               '<button type="button" id="photo-size" aria-pressed="false">放大选区</button>',
                               "photo-help")
                with gr.Row(elem_id="object-pair"):
                    target = gr.Textbox(label="保留商品", placeholder="单件可留空", max_lines=2,
                                        min_width=125, elem_id="target")
                    remove = gr.Textbox(label="移除物体", placeholder="如右侧的桌子", max_lines=2,
                                        min_width=125, elem_id="remove")
                preset = gr.Radio(list(SCENES), value="暖灰棚拍", label="场景预设", elem_id="presets")
                scene = gr.Textbox(label="换景指令", value=SCENES["暖灰棚拍"], lines=3, elem_id="prompt")
                permit = gr.Checkbox(label=NOTICE, value=False, visible=SWITCH, elem_id="permission")
                start = gr.Button("生成一张", variant="primary", elem_id="render")
            with gr.Column(scale=7, min_width=340, elem_id="results"):
                with gr.Row(elem_id="results-title"):
                    markup(view_buttons(), "preview-toolbar")
                    save = gr.DownloadButton("下载右图 PNG", min_width=135, elem_id="save-png")
                with gr.Group(elem_id="canvas"):
                    compare = gr.ImageSlider(label="拖动查看差异", show_label=False, height=540, max_height=1400,
                                             interactive=False, format="png", buttons=["fullscreen"],
                                             elem_id="compare", slider_position=24)
                    markup('<div id="empty-hint" hidden>生成后的对照图会显示在这里</div>', "placeholder")
                status = gr.Markdown("上传商品照或回放已有案例。", elem_id="result-state")
                with gr.Accordion("恢复印字", open=False, elem_id="protection"):
                    markup("<p>在原图上点选标签的两个对角，或填写坐标。恢复只使用当前成片，无需再次生成。</p>",
                           "restore-tip")
                    with gr.Row(elem_id="selection-fields"):
                        shape = gr.Radio([("圆形","round"),("矩形","rectangle")], label="标签形状",
                                         value="round", min_width=148, scale=2, elem_id="shape")
                        coords = gr.Textbox(label="原图区域（左、上、右、下）", min_width=178, scale=3,
                                            placeholder="在原图上点选两个对角", elem_id="coords")
                    with gr.Row(elem_id="restore-actions"):
                        clear = gr.Button("清除选框", elem_id="clear-box", min_width=100)
                        back = gr.Button("查看原生换景", elem_id="original-edit", min_width=110)
                        fix = gr.Button("恢复印字", variant="primary", elem_id="fix", min_width=105)
                    zoom = gr.Image(label="印字局部 · 左原生 / 右恢复", format="png", interactive=False,
                                    buttons=["fullscreen"], height=280, elem_id="zoom")
        markup("<p><strong>Qwen-Image 2.1</strong>仅供本地研究。上传与生成记录保存在服务器。"
               "印字恢复适用于清晰、正面、浅底深字的标签。</p>", "local-note")
        outputs = [state, image, coords, compare, save, status, zoom]
        example_outputs = outputs + [target, remove, preset, scene, shape]
        edits = [compare, save, status, zoom]
        event = dict(api_visibility="private", show_progress="hidden", concurrency_id="editor", concurrency_limit=1)
        if PREVIEW:
            demo.load(replay, outputs=example_outputs+[pending_corner], **event)
            sample.click(replay, outputs=example_outputs+[pending_corner], **event)
        add.upload(fresh_photo, add, outputs+[target, remove, pending_corner], **event)
        # A second click must see the previous corner, not the textbox snapshot
        # at the time the browser queued it. Keep manual edits in sync as well.
        image.select(choose_corner, [state,pending_corner,shape], [coords,image,pending_corner],
                     trigger_mode="multiple", **event)
        coords.input(lambda value: value, coords, pending_corner, trigger_mode="always_last", **event)
        preset.input(lambda name: SCENES[name], preset, scene, **event)
        shape.input(clear_region, state, [coords,image,pending_corner], **event)
        clear.click(clear_region, state, [coords,image,pending_corner], **event)
        fix.click(apply_label, [state,coords,shape], edits, **event)
        back.click(original, state, edits, **event)
        start.click(generate, [state,target,remove,scene,permit], [state]+edits,
                    concurrency_id="editor", concurrency_limit=1, trigger_mode="once", api_visibility="private",
                    show_progress_on=[compare]).then(lambda: False, outputs=permit, **event)
    return demo


if __name__ == "__main__":
    import uvicorn
    from presentation import app

    os.umask(0o077)
    port = int(os.environ.get("PG_UI_PORT", "7860"))
    uvicorn.run(app(build(), port), host="127.0.0.1", port=port, access_log=False)
