"""Recover dark type on an aligned, light printed surface without copying broad source lighting."""
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .label import AlignmentError


@dataclass(frozen=True)
class PrintFit:
    score: float
    shift: tuple[int, int]
    pixels: int


def _paper(im):
    # Channel-wise morphological closing removes narrow dark strokes on a colored surface.
    clean = im.filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.MinFilter(9))
    return np.asarray(clean.filter(ImageFilter.GaussianBlur(1)), dtype=np.float32)


def _ink(im, paper):
    return (paper - np.asarray(im, np.float32)).mean(axis=-1).clip(0, 128)


def recover_print(reference, edited, matte, polygon, radius=4):
    """A translation-only check, restricted to the interior of a selected print panel."""
    if (reference.size != edited.size or reference.size != matte.size or matte.mode != "L"
            or edited.mode not in ("RGB", "RGBA") or len(polygon) < 3 or not 1 <= radius <= 12):
        raise ValueError("Expected paired RGB(A) canvases and an aligned L matte")
    area = Image.new("L", reference.size)
    ImageDraw.Draw(area).polygon([tuple(p) for p in polygon], fill=255)
    if not area.getbbox():
        raise AlignmentError("Empty region")
    x, y, u, v = area.getbbox()
    pad = radius+12
    if min(x, y, reference.width-u, reference.height-v) < pad:
        raise AlignmentError("Panel too close to the canvas edge")
    box = (x-pad, y-pad, u+pad, v+pad)
    src, dst = (im.crop(box).convert("RGB") for im in (reference, edited))
    a, b = _paper(src), _paper(dst)
    ink, seen = _ink(src, a), _ink(dst, b)
    roi = np.asarray(area.crop(box)) > 0
    roi &= np.asarray(matte.crop(box).filter(ImageFilter.MinFilter(13))) >= 250
    pattern = ink[roi]
    norm = np.linalg.norm(pattern)
    if (pattern > 18).sum() < 80:
        raise AlignmentError("Too few dark strokes")
    # The padded border is larger than any shift. Rolled wraparound never enters the ROI.
    scores = []
    for dy in range(-radius, radius+1):
        for dx in range(-radius, radius+1):
            candidate = np.roll(seen, (-dy, -dx), axis=(0, 1))[roi]
            scores.append((float(pattern @ candidate / max(1., norm*np.linalg.norm(candidate))), dx, dy))
    score, dx, dy = max(scores)
    if score < .52 or max(abs(dx), abs(dy)) == radius:
        raise AlignmentError(f"Insufficient print alignment ({score:.3f}, {dx}, {dy})")
    if any(s > score-.035 and max(abs(i-dx), abs(j-dy)) > 2 for s, i, j in scores):
        raise AlignmentError("Ambiguous alignment")

    def align(array):
        return np.roll(array, (dy, dx), axis=(0, 1))

    # Carry local ink transmittance onto the target's own illumination. Include
    # the union of both stroke supports to also erase displaced synthetic type.
    transmission = ((np.asarray(src, np.float32)+1) / (a+1)).clip(0., 1.)
    new = (b+1)*align(transmission)-1
    support = (np.maximum(align(ink), seen) > 13) & align(roi)
    spread = Image.fromarray(support.astype("uint8")*255).filter(ImageFilter.MaxFilter(5))
    alpha = np.asarray(spread.filter(ImageFilter.GaussianBlur(1)), np.float32) / 255
    alpha *= align(roi)
    if not alpha.any():
        raise AlignmentError("No supported strokes")
    rgb = np.asarray(dst, np.float32)
    restored = Image.fromarray(np.rint(rgb+alpha[..., None]*(new-rgb)).clip(0, 255).astype("uint8"))
    out = edited.copy()
    if edited.mode == "RGBA":
        restored.putalpha(edited.crop(box).getchannel("A"))
    out.paste(restored, box)
    mask = Image.new("L", edited.size)
    mask.paste(Image.fromarray(np.rint(255*alpha).astype("uint8")), box)
    return out, mask, PrintFit(score, (dx, dy), int((alpha > 0).sum()))
