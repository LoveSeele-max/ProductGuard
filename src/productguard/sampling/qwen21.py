"""Single-image Qwen 2.1 interventions on a square canvas. Requires a foreground mask."""
from dataclasses import dataclass
import hashlib

import numpy as np
from PIL import Image


@dataclass
class Control:
    reference: Image.Image
    mask: Image.Image
    meta: dict


def compose(image, mask, layout):
    """Resize a premultiplied foreground into the requested composition, retaining its alpha."""
    n = image.width
    if image.size != mask.size or image.height != n or n % 32 or mask.mode != "L":
        raise ValueError("Expected aligned square canvas and L mask")
    bounds = mask.getbbox()
    if not bounds or mask.getextrema() != (0, 255):
        raise ValueError("Expected nonempty, non-full foreground")
    rgba = image.crop(bounds).convert("RGBA")
    rgba.putalpha(mask.crop(bounds))
    scale = min(layout["max_scale"], n * layout["long_edge"] / max(rgba.size))
    w, h = (round(v*scale) for v in rgba.size)
    x, y = (n-w)//2, round(n*layout["center_y"]-h/2)
    if min(x, y, n-x-w, n-y-h) < 0 or min(w, h) < 32:
        raise ValueError("Product does not fit")
    obj = rgba.resize((w, h), Image.Resampling.LANCZOS)
    ref = Image.new("RGB", (n, n), (layout["gray"],)*3)
    ref.paste(obj, (x, y), obj)
    matte = Image.new("L", ref.size)
    matte.paste(obj.getchannel("A"), (x, y))
    return ref, matte, [x, y, x+w, y+h]


def weights(mask, stride=16):
    """Coverage in packed row-major order. Release boundary cells and their immediate vicinity."""
    import torch
    import torch.nn.functional as F

    if mask.mode != "L" or any(d % stride for d in mask.size):
        raise ValueError("Misaligned matte")
    pixels = torch.from_numpy(np.array(mask, dtype=np.float32))[None, None] / 255
    coverage = F.avg_pool2d(pixels, stride)
    inner = F.avg_pool2d(coverage, 3, stride=1, padding=1)
    return (coverage * inner.square()).reshape(1, -1, 1)


def strength(sigma, cfg):
    """A flat middle window and two linear ramps in post-step noise level."""
    low, a, b, high = cfg["window"]
    if not (0 <= low < a <= b < high <= 1 and 0 < cfg["gain"] <= 1):
        raise ValueError("Invalid flow schedule")
    return cfg["gain"] * max(0., min(1., (sigma-low)/(a-low), (high-sigma)/(high-b)))


def protect(z, ref, noise, weight, sigma, amount):
    """Mix in the same-noise straight flow path at sigma AFTER the Euler step."""
    import torch

    if not 0 <= sigma <= 1 or not 0 <= amount <= 1:
        raise ValueError("Invalid interpolation")
    if ref.shape != z.shape or noise.shape != z.shape or weight.shape != z.shape[:2]+(1,):
        raise ValueError("Unaligned token grids")
    if not amount:
        return z
    anchor = torch.lerp(ref.float(), noise.float(), sigma)
    return torch.lerp(z.float(), anchor, weight * amount).to(z.dtype)


def fingerprint(tensor):
    import torch
    data = tensor.detach().contiguous().view(torch.uint8).cpu().numpy()
    return hashlib.sha256(data.tobytes()).hexdigest()


class SubjectMixin:
    """Scope all per-image state to a single serial call, including failures."""

    _active = None

    def controlled(self, control, trace, *, image, callback_on_step_end, **kwargs):
        if self._active is not None:
            raise RuntimeError("Control is already active")
        variant = control.meta["method"]
        if (variant not in ("both", "vae", "flow") or kwargs["output_resolution"] != image.width
                or image.size != control.reference.size or image.size != control.mask.size
                or image.width != image.height or self.vae_scale_factor != 16):
            raise ValueError("Unexpected input or method")
        state = self._active = dict(control=control, trace=trace)
        trace["steps"] = []

        def callback(pipe, index, timestep, tensors):
            callback_on_step_end(pipe, index, timestep, tensors)
            if variant != "flow":
                return {}
            if pipe.scheduler.step_index != index+1:
                raise ValueError("Expected exactly one Euler update per step")
            sigma = float(pipe.scheduler.sigmas[index+1])
            amount = strength(sigma, control.meta["flow"])
            z = tensors["latents"]
            out = protect(z, state["ref"], state["noise"], state["w"], sigma, amount)
            trace["steps"].append([index+1, sigma, amount])
            return {"latents": out}

        try:
            return super().__call__(image=control.reference if variant == "both" else image,
                                    callback_on_step_end=callback, **kwargs)
        finally:
            self._active = None

    def prepare_latents(self, images, *args, **kwargs):
        state = self._active
        if state is None:
            return super().prepare_latents(images, *args, **kwargs)
        control, trace = state["control"], state["trace"]
        n = control.reference.width
        if len(images) != 1 or tuple(images[0].shape) != (1, 4, 1, n, n):
            raise ValueError("Expected a single RGBA reference")
        # encode_prompt has already seen the original for vae/flow. Use the regular VAE exactly once.
        if control.meta["method"] != "both":
            images = [self.image_processor.preprocess(
                control.reference.convert("RGBA"), width=n, height=n).unsqueeze(2)]
        noise, ref = super().prepare_latents(images, *args, **kwargs)
        w = weights(control.mask).to(noise.device)
        if noise.shape != ref.shape or noise.shape != (1, w.shape[1], 64) or not w.any():
            raise ValueError("Expected matching Qwen 2.1 packed grids")
        state.update(noise=noise.clone(), ref=ref, w=w)
        trace.update(noise_sha256=fingerprint(noise), reference_latents_sha256=fingerprint(ref),
                     grid=list(noise.shape), active_tokens=int((w>0).sum()), core_tokens=int((w>.95).sum()))
        return noise, ref
