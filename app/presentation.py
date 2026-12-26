"""Optional local-only presentation bundle alongside the Gradio editor."""
from pathlib import Path
import sys
from urllib.parse import quote

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from web.build import css, icon, nav, read, template

WORKSPACE = PROJECT.parent / "productguard-workspace"
SITE = WORKSPACE / "presentations" / "v2"
SAMPLES = {
    "studio": ("暖灰棚拍", WORKSPACE/"reports/qwen21-scenes-v1/studio/008/qwen.png"),
    "bath": ("浴室窗光", WORKSPACE/"reports/qwen21-scenes-v1/bath/008/qwen.png"),
    "navy": ("深蓝展台", WORKSPACE/"reports/qwen21-label-v1/T2.png"),
}


def installed():
    return (SITE / ".pg-site-v2").is_file() and (SITE / "index.html").is_file()


def bar():
    header = nav("studio", "/show/")
    if not installed():
        # The editor is also usable on a clean checkout with no presentation media.
        header = header[:header.index('<div class="pg-links"')] + header[header.index('<div class="pg-actions"'):]
        header = header.replace('/show/index.html', '/')
        header = header[:header.index('<button type="button" class="pg-menu"')] + '</div></div></div>'
    start = header.index('<a class="pg-studio"')
    end = header.index('</a>', start) + 4
    return (header[:start] + '<span class="pg-studio" aria-current="page">' +
            icon('sliders') + '换景工作台</span>' + header[end:])


def view_buttons():
    return """<div class="preview-head">
      <h2 id="compare-title">换景对照</h2>
      <div class="pg-views" role="group" aria-label="预览方式">
        <button type="button" data-pg-side="left" aria-pressed="false">原图</button>
        <button type="button" data-pg-side="both" aria-pressed="true">滑动对比</button>
        <button type="button" data-pg-side="right" aria-pressed="false">成片</button>
      </div></div>"""


def image_url(name, stroke="#12213b"):
    svg = icon(name).replace('<svg ', '<svg xmlns="http://www.w3.org/2000/svg" '
        f'fill="none" stroke="{stroke}" stroke-width="1.9" stroke-linejoin="round" stroke-linecap="round" ')
    return 'url("data:image/svg+xml,' + quote(svg) + '")'


def app(blocks, port):
    import gradio as gr
    from fastapi import FastAPI
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles

    server = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    if installed():
        # Serve only the prepared copy of the showcase. No parent directories or upload paths.
        server.mount("/show", StaticFiles(directory=str(SITE), html=True), name="showcase")

    def sample_route(path):
        def sample():
            return FileResponse(path, media_type='image/png')
        return sample

    styles = css("font", "base", "studio")
    for key, (label, path) in SAMPLES.items():
        if not path.is_file():
            continue
        url = "/pg-scenes/" + key + ".png"
        server.add_api_route(url, sample_route(path), methods=["GET"])
        styles += f'\n#presets label:has(input[value="{label}"])::before{{background-image:url("{url}")}}'

    if all(path.is_file() for _, path in SAMPLES.values()):
        styles += '\n#presets{--scene-preview:block}'
    for el, graphic in (("pick-file","upload"), ("save-png","download"), ("show-sample","replay")):
        styles += f"\n#{el}{{--pg-button-icon:{image_url(graphic)}}}"
    styles += "\n#pg-main{--pg-swipe:" + image_url("swipe") + ";--pg-check:" + image_url("check","#fff") + "}"
    script = template(read('studio.js'))
    return gr.mount_gradio_app(
        server, blocks.queue(max_size=6, api_open=False), path="/", server_name="127.0.0.1",
        server_port=port, max_file_size="20mb", footer_links=[], enable_monitoring=False,
        show_error=False, ssr_mode=False, theme=gr.themes.Base(primary_hue="blue", font=[
            "Public Sans", "Noto Sans SC", "PingFang SC", "Microsoft YaHei", "sans-serif"
        ]), head="<style data-pg-studio>\n"+styles+"\n</style>", js=script,
    )
