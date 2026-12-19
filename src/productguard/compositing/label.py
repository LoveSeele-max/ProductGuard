"""Register and restore an upright, round printed label. Only NumPy and Pillow."""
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


def _scores(canvas, pattern):
    """Cosine similarity over a disk, computed at all fully visible translations."""
    h, w = canvas.shape
    n = len(pattern)
    weights = (_circle(n) < .88).astype(np.float32)
    pattern = pattern * weights
    norm = np.linalg.norm(pattern)
    if norm < 1:
        raise AlignmentError("No visible lettering")

    def corr(x, y):
        # On valid positions cyclic correlation has no wraparound.
        fy = np.fft.rfft2(y, s=(h, w), axes=(0, 1))
        z = np.fft.irfft2(np.fft.rfft2(x)*fy.conj(), s=(h, w), axes=(0, 1))
        return z[:h-n+1, :w-n+1]

    energy = corr(canvas**2, weights)
    return corr(canvas, pattern) / (norm * np.sqrt(np.maximum(energy, weights.sum()*4)))


def locate(patch, image):
    """Search scale and translation, without using an edited-image box."""
    if patch.width != patch.height or patch.width < 64:
        raise AlignmentError("Provide a square crop around a visible round label")
    factor = 4
    small = image.resize((image.width//factor, image.height//factor), Image.Resampling.LANCZOS)
    candidates = []
    for scale in np.arange(.7, 2.21, .05):
        n = round(patch.width * scale / factor)
        if n > min(small.size):
            continue
        template = patch.resize((n, n), Image.Resampling.LANCZOS)
        scores = _scores(_ink(small, n), _ink(template, n))
        # Keep the strongest spatially distinct alternative at this scale.
        for _ in range(2):
            y, x = np.unravel_index(scores.argmax(), scores.shape)
            if scores[y, x] <= 0:
                break
            candidates.append((float(scores[y, x]), int(x), int(y), n))
            yy, xx = np.ogrid[:scores.shape[0], :scores.shape[1]]
            scores[(xx-x)**2+(yy-y)**2 < (n/2)**2] = -1
    if not candidates:
        raise AlignmentError("No label match")
    best, x, y, n = max(candidates)
    other = max((v for v, i, j, m in candidates
                 if np.hypot(i+m/2-x-n/2, j+m/2-y-n/2) > n*.45), default=0.)
    if best < .53 or best-other < .09:
        raise AlignmentError(f"Weak or ambiguous match: {best:.3f}, {other:.3f}")
    x, y, n = x*factor, y*factor, n*factor
    # Refine on the original image grid in a small search window.
    left, top = max(0, x-14), max(0, y-14)
    view = image.crop((left, top, min(image.width, x+n+14), min(image.height, y+n+14)))
    options = []
    for d in range(n-8, min(n+8, *view.size)+1):
        scores = _scores(_ink(view, d), _ink(patch.resize((d, d), Image.Resampling.LANCZOS), d))
        j, i = np.unravel_index(scores.argmax(), scores.shape)
        options.append((float(scores[j, i]), left+int(i), top+int(j), d))
    score, x, y, n = max(options)
    if score < .38:
        raise AlignmentError(f"Inconsistent full-resolution print: {score:.3f}")
    return Match((x, y, x+n, y+n), best, other)


def _paper(image):
    # Suppress printed strokes before estimating the broad color/lighting field.
    clean = image.filter(ImageFilter.MaxFilter(9))
    return np.asarray(clean.filter(ImageFilter.GaussianBlur(image.width*.06)), np.float32)


def restore(patch, image):
    """Transfer observed print with low-frequency light adaptation, keeping alpha."""
    match = locate(patch, image)
    target = image.crop(match.box).convert("RGB")
    src = patch.convert("RGB").resize(target.size, Image.Resampling.LANCZOS)
    rgb = np.asarray(src, np.float32)
    gain = np.clip((_paper(target)+1)/(_paper(src)+1), .65, 1.35)
    adapted = Image.fromarray(np.clip(np.rint(rgb*gain), 0, 255).astype(np.uint8))
    t = np.clip((.965-_circle(target.width))/.075, 0, 1)
    alpha = Image.fromarray(np.rint(255*t*t*(3-2*t)).astype(np.uint8))
    if image.mode == "RGBA":
        adapted.putalpha(image.getchannel("A").crop(match.box))
    out = image.copy()
    out.paste(adapted, match.box, alpha)
    mask = Image.new("L", image.size)
    mask.paste(alpha, match.box)
    return out, mask, match
