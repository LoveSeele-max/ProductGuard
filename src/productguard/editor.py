"""Prepare user photographs and reapply a selected print to one native edit."""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .compositing.label import restore

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT.parent / "productguard-workspace"
JOBS = WORK / "outputs" / "ui-v1"
SCENES = {
    "暖灰棚拍": json.loads((ROOT / "configs/qwen21-scenes.json").read_text())["scenes"]["studio"],
    "浴室窗光": json.loads((ROOT / "configs/qwen21-scenes.json").read_text())["scenes"]["bath"],
    "深蓝展台": json.loads((ROOT / "configs/qwen21.json").read_text())["prompt"],
}


def prepare_image(path):
    try:
        with Image.open(path, formats=("JPEG", "PNG", "WEBP")) as img:
            w, h = img.size
            if w*h > 32_000_000 or min(w, h) < 64 or max(w, h) > 4*min(w, h):
                raise ValueError("请选择短边至少 64 像素、长宽比不超过 4:1、总像素不超过 3200 万的图片。")
            if getattr(img, "is_animated", False):
                raise ValueError("请使用静态图片。")
            rgba = ImageOps.exif_transpose(img).convert("RGBA")
            image = Image.new("RGB", rgba.size, "white")
            image.paste(rgba, mask=rgba.getchannel("A"))
    except (OSError, Image.DecompressionBombError, SyntaxError) as exc:
        raise ValueError("图片无法读取，请重新上传 PNG、JPEG 或 WebP。") from exc
    size = tuple(round(d * 1024 / max(image.size)) for d in image.size)
    return image.resize(size, Image.Resampling.LANCZOS)


def padded(image):
    w, h = image.size
    dw, dh = -w % 32, -h % 32
    x, y = dw//2, dh//2
    pixels = np.pad(np.asarray(image), ((y, dh-y), (x, dw-x), (0, 0)), mode="edge")
    return Image.fromarray(pixels), [x, y, x+w, y+h]


def instruction(target, remove, scene):
    target, remove, scene = (s.strip().strip("。，") for s in (target, remove, scene))
    if not scene or (remove and not target):
        raise ValueError("请填写换景指令。指定要移除的物体时也请填写保留商品。")
    parts = []
    if target:
        parts.append("只保留"+target)
    if remove:
        parts.append("移除"+remove)
    prompt = ("，".join(parts)+"。" if parts else "") + scene + "。"
    if len(prompt) > 400:
        raise ValueError("请将商品和场景描述合计控制在 400 字以内。")
    return prompt


def label_box(size, coords, shape):
    try:
        a, b, c, d = map(int, coords.replace("，", " ").replace(",", " ").split())
    except (TypeError, ValueError) as exc:
        raise ValueError("请在原图依次点选标签的两个对角。") from exc
    x, y, r, t = min(a,c), min(b,d), max(a,c), max(b,d)
    if shape == "round":
        side = max(r-x, t-y)
        x, y = (x+r-side)//2, (y+t-side)//2
        r, t = x+side, y+side
    if not (0 <= x < r <= size[0] and 0 <= y < t <= size[1] and min(r-x, t-y) >= 64):
        raise ValueError("请选择图内至少 64 × 64 像素的区域。圆形标签会自动扩成正方形。")
    return x, y, r, t


def protect(source, native, coords, shape):
    box = label_box(source.size, coords, shape)
    return restore(source.crop(box), native, shape=shape)
