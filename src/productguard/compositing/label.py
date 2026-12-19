"""Register and restore an upright round or rectangular printed label. Only NumPy and Pillow."""
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter


class AlignmentError(ValueError):
    """Skip restoration when no unique, well supported match exists."""


@dataclass(frozen=True)
class Match:
    box: tuple[int, int, int, int]
    score: float
    runner_up: float


def _ink(image, width):
    # A high-pass filter emphasizing dark strokes on a light label.
    gray = image.convert("L")
    blur = gray.filter(ImageFilter.GaussianBlur(max(1.0, width / 45)))
    return np.maximum(np.asarray(blur, np.float32) - np.asarray(gray, np.float32), 0)


def _circle(n):
    y, x = np.ogrid[:n, :n]
    return np.hypot((x + .5) * 2/n - 1, (y + .5) * 2/n - 1)


def _scores(canvas, pattern, shape):
    """Cosine similarity over the interior, computed at all fully visible translations."""
    h, w = canvas.shape
    ph, pw = pattern.shape
    if shape == "round":
        weights = (_circle(pw) < .88).astype(np.float32)
    else:
        # Ignore the box rim so a strong bottle edge cannot dominate the print.
        weights = np.zeros_like(pattern)
        margin = max(1, round(min(ph, pw)*.04))
        weights[margin:-margin, margin:-margin] = 1
    pattern = pattern * weights
    norm = np.linalg.norm(pattern)
    if norm < 1:
        raise AlignmentError("No visible lettering")

    def corr(x, y):
        # On valid positions cyclic correlation has no wraparound.
        fy = np.fft.rfft2(y, s=(h, w), axes=(0, 1))
        z = np.fft.irfft2(np.fft.rfft2(x)*fy.conj(), s=(h, w), axes=(0, 1))
        return z[:h-ph+1, :w-pw+1]

    energy = corr(canvas**2, weights)
    return corr(canvas, pattern) / (norm * np.sqrt(np.maximum(energy, weights.sum()*4)))


def locate(patch, image, *, shape="round"):
    """Search scale and translation, without using an edited-image box."""
    if shape not in ("round", "rectangle") or min(patch.size) < 64:
        raise AlignmentError("Expected a round or rectangular label at least 64 px per side")
    if shape == "round" and patch.width != patch.height:
        raise AlignmentError("Provide a square crop around a visible round label")
    factor = 4
    if min(image.size) < factor:
        raise AlignmentError("Target too small")
    small = image.resize((image.width//factor, image.height//factor), Image.Resampling.LANCZOS)
    candidates = []
    for scale in np.arange(.7, 2.21, .05):
        w, h = (round(d * scale / factor) for d in patch.size)
        if w > small.width or h > small.height:
            continue
        template = patch.resize((w, h), Image.Resampling.LANCZOS)
        scores = _scores(_ink(small, w), _ink(template, w), shape)
        for _ in range(2):
            y, x = np.unravel_index(scores.argmax(), scores.shape)
            if scores[y, x] <= 0:
                break
            candidates.append((float(scores[y, x]), int(x), int(y), w, h))
            yy, xx = np.ogrid[:scores.shape[0], :scores.shape[1]]
            scores[(xx-x)**2+(yy-y)**2 < (min(w,h)/2)**2] = -1
    if not candidates:
        raise AlignmentError("No label match")
    best, x, y, w, h = max(candidates)
    other = max((v for v, i, j, a, b in candidates
                 if np.hypot(i+a/2-x-w/2, j+b/2-y-h/2) > min(w,h)*.45), default=0.)
    if best < .53 or best-other < .09:
        raise AlignmentError(f"Weak or ambiguous match: {best:.3f}, {other:.3f}")
    x, y, w, h = (v*factor for v in (x, y, w, h))
    # Fit by the longer edge with the original aspect ratio, no free stretching.
    left, top = max(0, x-14), max(0, y-14)
    view = image.crop((left, top, min(image.width, x+w+14), min(image.height, y+h+14)))
    options = []
    for d in range(max(w,h)-8, max(w,h)+9):
        dw, dh = (round(t*d/max(patch.size)) for t in patch.size)
        if dw > view.width or dh > view.height:
            continue
        template = patch.resize((dw, dh), Image.Resampling.LANCZOS)
        scores = _scores(_ink(view, dw), _ink(template, dw), shape)
        j, i = np.unravel_index(scores.argmax(), scores.shape)
        options.append((float(scores[j, i]), left+int(i), top+int(j), dw, dh))
    if not options:
        raise AlignmentError("Label clipped")
    score, x, y, w, h = max(options)
    if score < .38:
        raise AlignmentError(f"Inconsistent full-resolution print: {score:.3f}")
    return Match((x, y, x+w, y+h), best, other)


def _paper(image):
    # Suppress printed strokes before estimating the broad color/lighting field.
    clean = image.filter(ImageFilter.MaxFilter(9))
    return np.asarray(clean.filter(ImageFilter.GaussianBlur(image.width*.06)), np.float32)


def restore(patch, image, *, shape="round"):
    """Transfer observed print with low-frequency light adaptation, keeping alpha."""
    match = locate(patch, image, shape=shape)
    target = image.crop(match.box).convert("RGB")
    src = patch.convert("RGB").resize(target.size, Image.Resampling.LANCZOS)
    rgb = np.asarray(src, np.float32)
    gain = np.clip((_paper(target)+1)/(_paper(src)+1), .65, 1.35)
    adapted = Image.fromarray(np.clip(np.rint(rgb*gain), 0, 255).astype(np.uint8))
    if shape == "round":
        t = np.clip((.965-_circle(target.width))/.075, 0, 1)
    else:
        w, h = target.size
        yy, xx = np.ogrid[:h, :w]
        edge = np.minimum(np.minimum(xx, w-1-xx), np.minimum(yy, h-1-yy))
        t = np.clip(edge / max(3, round(min(w,h)*.035)), 0, 1)
    alpha = Image.fromarray(np.rint(255*t*t*(3-2*t)).astype(np.uint8))
    if image.mode == "RGBA":
        adapted.putalpha(image.getchannel("A").crop(match.box))
    out = image.copy()
    out.paste(adapted, match.box, alpha)
    mask = Image.new("L", image.size)
    mask.paste(alpha, match.box)
    return out, mask, match
