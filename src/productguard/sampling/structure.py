"""Candidate mask and extra spatial prior. Never expand P into original background."""
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt, label

from .sdxl import EdgeInjection


def protected(fg, reg, opening_radius, min_pixels, guard_radius):
    """Thin residual after opening by a Euclidean disk, followed by a local guard."""
    if fg.dtype != bool or not fg.any() or fg.shape != reg.core.shape:
        raise ValueError("Expected nonempty binary foreground and matching region maps")
    if min(opening_radius, min_pixels) <= 0 or guard_radius < 0:
        raise ValueError("Invalid guard parameters")
    deep = reg.distance > opening_radius
    if deep.any():
        residual = fg & (distance_transform_edt(~deep) > opening_radius)
    else:
        residual = fg.copy()
    labels, _ = label(residual, np.ones((3, 3), dtype=bool))
    keep = np.bincount(labels.ravel()) >= min_pixels
    keep[0] = False
    thin = keep[labels]
    guard = fg & (distance_transform_edt(~thin) <= guard_radius) if thin.any() else thin
    return thin, reg.core | guard


class ThinInjection(EdgeInjection):
    """Max pool only the narrow residual. Keep the native SDXL mask unchanged."""
    def __init__(self, pixels, pivot, thin, cap):
        super().__init__(pixels, "late", pivot)
        if thin.shape != pixels.shape or thin.dtype != bool or not 0 < cap <= 1:
            raise ValueError("Invalid thin mask or cap")
        self.thin, self.cap = thin, cap

    def latent_weight(self, z):
        base = super().latent_weight(z)
        t = torch.as_tensor(self.thin, device=z.device, dtype=torch.float32)[None,None]
        return torch.maximum(base, self.cap * F.max_pool2d(t, kernel_size=8, stride=8))
