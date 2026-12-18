"""Shared image geometry and distance-based compositing. White in M means repaint."""
from dataclasses import dataclass
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, maximum_filter


@dataclass
class Canvas:
    rgb: np.ndarray
    fg: np.ndarray
    box: tuple[int, int, int, int]

    def crop(self, a):
        if a.shape[:2] != self.fg.shape:
            raise ValueError("Output dimensions differ from input canvas")
        l, t, r, b = self.box
        return a[t:b, l:r]


def canvas(image, mask, long_edge=1024, multiple=16):
    if image.size != mask.size or mask.mode != "L":
        raise ValueError("Input size mismatch or non-grayscale mask")
    if set(np.unique(mask)) != {0, 255}:
        raise ValueError("Expected a nonempty binary product mask with background")
    size = tuple(max(1, round(n * long_edge / max(image.size))) for n in image.size)
    rgb = np.array(image.convert("RGB").resize(size, Image.Resampling.LANCZOS))
    fg = np.array(mask.resize(size, Image.Resampling.NEAREST)) == 255
    if not fg.any() or fg.all():
        raise ValueError("Degenerate mask after resize")
    w, h = size
    dw, dh = -w % multiple, -h % multiple
    l, t = dw // 2, dh // 2
    pad = ((t, dh-t), (l, dw-l))
    return Canvas(np.pad(rgb, (*pad, (0, 0)), mode="edge"),
                  np.pad(fg, pad), (l, t, l+w, t+h))


@dataclass
class Regions:
    distance: np.ndarray
    width: np.ndarray
    core: np.ndarray
    band: np.ndarray
    alpha: np.ndarray
    weight: np.ndarray


def regions(fg, radius=16, thin_fraction=0.65):
    """Limit erosion around narrow parts by local foreground thickness."""
    if radius < 1 or not 0 < thin_fraction < 1 or fg.dtype != bool or not fg.any():
        raise ValueError("Invalid width, fraction or foreground")
    d = distance_transform_edt(fg).astype(np.float32)
    local_radius = maximum_filter(d, size=2*radius+1, mode="constant")
    width = np.minimum(radius, thin_fraction * local_radius)
    core = fg & (d > width)
    band = fg & ~core
    alpha = np.divide(d, width, out=np.zeros_like(d), where=band)
    alpha[core] = 1
    # Maximum spatial weight before time scheduling, not applied to baseline A.
    return Regions(d, width, core, band, alpha, 0.5 * alpha * band)


def composite(original, generated, reg):
    if original.shape != generated.shape or original.shape[:2] != reg.alpha.shape:
        raise ValueError("Geometry mismatch")
    if original.dtype != np.uint8 or generated.dtype != np.uint8:
        raise ValueError("Expected 8-bit RGB inputs")
    out = generated.copy()
    out[reg.core] = original[reg.core]
    b = reg.band
    a = reg.alpha[b, None]
    out[b] = np.rint(a * original[b] + (1-a) * generated[b]).astype(np.uint8)
    return out
