"""Estimate independent panel poses on denoising previews, without looking at final outputs."""
from dataclasses import dataclass
from math import hypot

import numpy as np
from PIL import Image, ImageFilter


@dataclass(frozen=True)
class Pose:
    scale: float
    dx: float  # displacement of the panel centre, not of the canvas origin
    dy: float
    peak: float
    other: float
    score: float


def _signal(im, radius):
    gray = im.convert("L")
    low = gray.filter(ImageFilter.GaussianBlur(radius))
    # Keep both polarities, including reversed white lettering on dark packaging.
    return (np.asarray(gray, np.float32)-np.asarray(low, np.float32)).clip(-70, 70)


def _scores(scene, patch, mask):
    h, w = scene.shape
    a, b = patch.shape
    if h < a or w < b or mask.sum() < 10:
        return None
    p = patch*mask
    norm = np.sqrt(np.sum(p*patch))
    if norm < 2*np.sqrt(mask.sum()):
        return None

    def corr(x, y):
        fy = np.fft.rfft2(y, s=(h, w), axes=(0, 1))
        ans = np.fft.irfft2(np.fft.rfft2(x)*fy.conj(), s=(h, w), axes=(0, 1))
        return ans[:h-a+1, :w-b+1]

    energy = np.maximum(corr(scene**2, mask), mask.sum()*4)
    return corr(scene, p) / (norm*np.sqrt(energy))


def estimate(ref, preview, panel):
    """Search scale/translation globally at 1/4 size, then refine locally at full resolution."""
    if ref.size != panel.size or ref.size != preview.size or panel.mode != "L":
        raise ValueError("Expected aligned source and L mask on a shared canvas")
    if not panel.getbbox():
        return None
    x, y, u, v = panel.getbbox()
    w, h = u-x, v-y
    if min(w, h) < 64:
        return None
    patch = ref.crop((x,y,u,v))
    mask = panel.crop((x,y,u,v))
    scene = _signal(preview.resize((ref.width//4,ref.height//4), Image.Resampling.LANCZOS), 1.6)
    options = []
    for percent in range(70, 131, 2):
        shape = round(w*percent/400), round(h*percent/400)
        p = _signal(patch.resize(shape, Image.Resampling.LANCZOS), 1.6)
        m = np.asarray(mask.resize(shape, Image.Resampling.BOX), np.float32)/255
        sc = _scores(scene, p, m)
        if sc is None:
            continue
        a, b = shape
        cy, cx = np.ogrid[:sc.shape[0], :sc.shape[1]]
        for _ in range(2):
            j, i = np.unravel_index(sc.argmax(), sc.shape)
            options.append((float(sc[j, i]), float(4*i+2*a), float(4*j+2*b), percent/100))
            sc[(cx-i)**2+(cy-j)**2 < (min(a,b)*.28)**2] = -2
    if not options:
        return None
    peak, cx, cy, scale = max(options)
    other = max((s for s,i,j,_ in options if hypot(i-cx, j-cy) > .28*min(w,h)*scale), default=0.)
    margin = 12
    left, top = max(0, int(cx-w*scale/2)-margin), max(0, int(cy-h*scale/2)-margin)
    view = preview.crop((left, top, min(ref.width, int(cx+w*scale/2)+margin),
                         min(ref.height, int(cy+h*scale/2)+margin)))
    scene = _signal(view, 3)
    fine = []
    span = max(w,h)
    for n in range(round(span*scale)-round(.03*span), round(span*scale)+round(.03*span)+1):
        shape = round(w*n/span), round(h*n/span)
        p = _signal(patch.resize(shape, Image.Resampling.LANCZOS), 3)
        m = np.asarray(mask.resize(shape, Image.Resampling.BILINEAR), np.float32)/255
        sc = _scores(scene, p, m)
        if sc is None:
            continue
        j, i = np.unravel_index(sc.argmax(), sc.shape)
        dx = left+int(i)+shape[0]/2-(x+u)/2
        dy = top+int(j)+shape[1]/2-(y+v)/2
        fine.append((float(sc[j, i]), n/span, dx, dy))
    if not fine:
        return None
    score, scale, dx, dy = max(fine)
    return Pose(scale, dx, dy, peak, other, score)


def warp(im, panel, pose):
    """Inverse PIL map. Source centre c goes to c+(dx,dy) and all offsets scale uniformly."""
    x, y, u, v = panel.getbbox()
    cx, cy = (x+u)/2, (y+v)/2
    k = 1/pose.scale
    affine = (k, 0, cx-k*(cx+pose.dx), 0, k, cy-k*(cy+pose.dy))
    return im.transform(im.size, Image.Transform.AFFINE, affine, resample=Image.Resampling.BICUBIC,
                        fillcolor=0 if im.mode == "L" else (180,180,180))

def action(first, last, cfg):
    """Fail closed when motion is ambiguous. A very close print also needs no new injection."""
    if first is None or last is None:
        return "missing"
    for p in (first, last):
        if not all(np.isfinite(z) for z in vars(p).values()):
            return "invalid"
        if not .72 <= p.scale <= 1.28 or p.peak < cfg["min_peak"]:
            return "weak"
        if p.peak-p.other < cfg["min_margin"]:
            return "ambiguous"
    if (abs(first.scale-last.scale) > cfg["max_scale_change"]
            or hypot(first.dx-last.dx, first.dy-last.dy) > cfg["max_shift_change"]):
        return "unstable"
    if last.score < cfg["min_score"]:
        return "poor_fit"
    if last.score >= cfg["already_close"]:
        return "already_close"
    return "follow"
