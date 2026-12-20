"""Reduce a cast shadow on a selected, light, nominally uniform printable surface."""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def polygon_mask(size, polygons):
    mask = Image.new("L", size)
    draw = ImageDraw.Draw(mask)
    for polygon in polygons:
        if len(polygon) < 3 or any(not (0 <= x < size[0] and 0 <= y < size[1]) for x, y in polygon):
            raise ValueError("Invalid polygon")
        draw.polygon([tuple(p) for p in polygon], fill=255)
    return mask


def lift_shadow(ref, matte, *, panel, swatch, feather, mix, max_gain):
    """Use a lit swatch from the same material to cap a local per-channel gain."""
    if (ref.mode != "RGB" or matte.mode != "L" or ref.size != matte.size
            or not 0 < mix <= 1 or not 1 <= max_gain <= 3 or feather < 1):
        raise ValueError("Invalid reference or gain")
    x, y, x1, y1 = swatch
    if not (0 <= x < x1 <= ref.width and 0 <= y < y1 <= ref.height
            and matte.crop(swatch).getextrema()[0] >= 250):
        raise ValueError("Choose a lit sample within the foreground")
    paper = np.asarray(ref.crop(swatch), np.float32).reshape(-1, 3)
    level = np.median(paper, axis=0)
    if level.min() < 100 or np.max(np.std(paper, axis=0)) > 20:
        raise ValueError("Swatch too dark or nonuniform")
    mask = polygon_mask(ref.size, [panel]).filter(ImageFilter.GaussianBlur(feather))
    bounds = mask.getbbox()
    rgb = ref.crop(bounds)
    # Close narrow ink strokes before estimating the shadow, retaining abrupt changes of light.
    base = rgb.filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.MinFilter(9))
    base = np.asarray(base.filter(ImageFilter.GaussianBlur(1.25)), np.float32)
    alpha = np.asarray(mask.crop(bounds), np.float32)/255
    alpha *= np.asarray(matte.crop(bounds), np.float32)/255
    gain = ((level + 1) / (base + 1)).clip(1, max_gain)
    gain = 1 + (gain - 1) * (alpha * mix)[..., None]
    new = np.asarray(rgb, np.float32) * gain
    out = ref.copy()
    out.paste(Image.fromarray(new.round().clip(0, 255).astype("uint8")), bounds)
    return out
