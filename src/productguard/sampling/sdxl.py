"""Reference injection for Diffusers 0.34 SDXL Inpaint (9 channels, Euler, batch 1)."""
import torch
import torch.nn.functional as F
from diffusers import EulerDiscreteScheduler, StableDiffusionXLInpaintPipeline


class TracedInpaint(StableDiffusionXLInpaintPipeline):
    """Expose z0 and epsilon already drawn by prepare_latents; no extra VAE call."""
    def prepare_latents(self, *args, **kwargs):
        if (self.unet.config.in_channels != 9 or not kwargs.get("return_noise")
                or kwargs.get("is_strength_max") or kwargs.get("return_image_latents")
                or not kwargs.get("add_noise") or not isinstance(self.scheduler, EulerDiscreteScheduler)):
            raise ValueError("Expected 9-channel SDXL Euler with 0 < strength < 1")
        kwargs["return_image_latents"] = True
        z, eps, ref = super().prepare_latents(*args, **kwargs)
        if z.shape[0] != 1 or z.shape[1] != 4:
            raise ValueError("Expected one unpacked SDXL latent")
        check = self.scheduler.add_noise(ref, eps, kwargs["timestep"])
        torch.testing.assert_close(check, z, rtol=0, atol=0)
        self.start = {"initial": z.clone(), "noise": eps, "reference": ref}
        return z, eps


def coefficients(scheduler, mode, pivot):
    # For x = z0 + sigma * eps, sigma/(1+sigma) is the relative noise
    # coefficient. Only the strength schedule uses it, never the reference.
    start = scheduler.begin_index
    if start is None or scheduler.order != 1 or not 0 < pivot <= 1:
        raise ValueError("Expected initialized Euler scheduler and a positive pivot")
    sigmas = scheduler.sigmas[start+1:].float()
    if len(sigmas) != len(scheduler.timesteps)-start or sigmas[-1].item()!=0:
        raise ValueError("Unexpected post-step sigma sequence")
    early = (sigmas / (1 + sigmas) / pivot).clamp(0,1)
    if mode == "early":
        return early
    if mode == "late":
        return early.flip(0)
    if mode == "zero":
        return torch.zeros_like(early)
    raise ValueError(mode)


def spatial(weight, z):
    pixels = torch.as_tensor(weight, dtype=torch.float32, device=z.device)
    if pixels.ndim != 2 or tuple(pixels.shape) != tuple(n*8 for n in z.shape[-2:]):
        raise ValueError("Mask and SDXL latent sizes disagree")
    return F.interpolate(pixels[None,None], size=z.shape[-2:], mode="area")


def mix(z, ref, w):
    if z.shape!=ref.shape or w.shape!=(1,1,*z.shape[-2:]):
        raise ValueError("Shape mismatch")
    return torch.where(w>0, torch.lerp(z.float(), ref.float(), w).to(z.dtype), z)


class EdgeInjection:
    """Keep the full step trace and three small snapshots in memory until decoding."""
    def __init__(self, weight, mode, pivot=0.35):
        self.pixels, self.mode, self.pivot = weight, mode, pivot
        self.trace, self.snapshots = [], {}

    def latent_weight(self, z):
        return spatial(self.pixels, z)

    def __call__(self, pipe, i, timestep, kwargs):
        s, z = pipe.scheduler, kwargs["latents"]
        if i == 0:
            self.schedule = coefficients(s, self.mode, self.pivot).tolist()
            self.spatial = self.latent_weight(z)
            self.support = self.spatial > 0
            if not self.support.any():
                raise ValueError("Empty latent band")
        j = s.step_index
        n = len(self.schedule)
        if i!=len(self.trace) or j!=s.begin_index+i+1 or not torch.equal(timestep,s.timesteps[j-1]):
            raise RuntimeError("Step and noise index are out of sync")
        ref, eps = pipe.start["reference"], pipe.start["noise"]
        target = ref if i==n-1 else s.add_noise(ref, eps, s.timesteps[j:j+1])
        w = self.spatial * self.schedule[i]
        out = mix(z, target, w)
        delta = (out.float()-z.float()).abs()
        inside = self.support.expand_as(z)
        if not torch.isfinite(out).all() or torch.any(delta[~inside]):
            raise RuntimeError("Invalid latent or write outside the latent support")
        self.trace.append(dict(step=i+1, index=j, t=float(timestep),
                               next_t=None if i==n-1 else float(s.timesteps[j]),
                               sigma_after=float(s.sigmas[j]), coefficient=self.schedule[i],
                               coverage=float((w>0).float().mean()), mean_w=float(w[self.support].mean()),
                               mean_abs_delta=float(delta[inside].mean()), max_delta=float(delta.max())))
        if i in (0,n//2,n-1):
            for name,value in (("before",z),("after",out),("ref",target),("weight",w)):
                self.snapshots[f"{i+1:02}_{name}"] = value.detach().clone()
        return {"latents":out}

    def validate(self):
        if len(self.trace)!=len(self.schedule):
            raise RuntimeError("Incomplete trace")
        mid = self.trace[len(self.trace)//2]
        if self.mode=="zero":
            if any(row["max_delta"] for row in self.trace):
                raise RuntimeError("Zero injection changed the latent")
        elif mid["mean_abs_delta"]<=0:
            raise RuntimeError("No middle step effect")
