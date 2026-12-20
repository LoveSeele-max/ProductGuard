"""Single-pass Qwen 2.1 study: vary the support and spatial frequency of a flow correction."""
from dataclasses import dataclass
from math import isqrt

from PIL import Image

from .qwen21 import Control, SubjectMixin, fingerprint, protect, strength, weights


def detail_residual(delta, w):
    """Remove the local weighted DC component per latent channel. Never sample background."""
    import torch.nn.functional as F

    side = isqrt(delta.shape[1])
    if (side**2 != delta.shape[1] or delta.shape[0] != 1
            or w.shape != (*delta.shape[:2], 1)):
        raise ValueError("Expected a single square grid of packed tokens")

    def box(t):
        grid = t.transpose(1, 2).reshape(1, -1, side, side)
        return F.avg_pool2d(grid, 3, 1, 1).flatten(2).transpose(1, 2)

    smooth = box(delta * w) / box(w).clamp_min(1e-8)
    return (delta - smooth) * w


def update(z, ref, noise, w, sigma, amount, mode):
    import torch

    if mode in ("full", "local"):
        return protect(z, ref, noise, w, sigma, amount)
    if mode != "detail" or not 0 <= sigma <= 1 or not 0 <= amount <= 1:
        raise ValueError("Unexpected intervention")
    if not amount:
        return z
    delta = torch.lerp(ref.float(), noise.float(), sigma) - z.float()
    return (z.float() + amount * detail_residual(delta, w)).to(z.dtype)


class RelightMixin(SubjectMixin):
    """Use the original prepared latents and noise, changing only the step-end rule."""

    def controlled(self, control, trace, *, image, callback_on_step_end, **kwargs):
        cfg = control.meta
        if (self._active is not None or cfg["method"] != "both" or self.vae_scale_factor != 16
                or image.width != image.height or image.size != control.reference.size
                or kwargs["output_resolution"] != image.width or image.size != control.mask.size
                or control.focus.size != image.size):
            raise ValueError("Unexpected control layout or concurrent inference")
        mode = cfg["rule"]
        if mode not in ("none", "full", "local", "detail"):
            raise ValueError("Unknown flow rule")
        trace["steps"] = []

        def callback(pipe, index, timestep, tensors):
            callback_on_step_end(pipe, index, timestep, tensors)
            if mode == "none":
                return {}
            if pipe.scheduler.step_index != index + 1:
                raise ValueError("Expected one Euler update per step")
            sigma = float(pipe.scheduler.sigmas[index+1])
            amount = strength(sigma, cfg["flow"])
            out = update(tensors["latents"], state["ref"], state["noise"], state["w"],
                         sigma, amount, mode)
            trace["steps"].append([index + 1, sigma, amount])
            return {"latents": out}

        state = self._active = dict(control=control, trace=trace)
        try:
            return self(image=control.reference, callback_on_step_end=callback, **kwargs)
        finally:
            self._active = None

    def prepare_latents(self, *args, **kwargs):
        noise, ref = super().prepare_latents(*args, **kwargs)
        state = self._active
        if state is not None:
            control = state["control"]
            w = state["w"]
            if control.meta["rule"] in ("local", "detail"):
                w = w.minimum(weights(control.focus).to(w.device))
                if not w.any():
                    raise ValueError("No protected foreground")
            if control.meta["rule"] == "none":
                w = w * 0
            state["w"] = w
            state["trace"].update(protected_tokens=int((w>0).sum()), weights_sha256=fingerprint(w))
        return noise, ref


@dataclass
class RelightControl(Control):
    focus: Image.Image
    pipeline_mixin = RelightMixin
