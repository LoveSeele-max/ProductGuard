"""Register print panels from predicted clean previews inside a single Qwen 2.1 trajectory."""
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from PIL import Image, ImageChops

from .qwen21 import Control, SubjectMixin, fingerprint, strength, weights
from .registration import action, estimate, warp
from .relight import update


def predict(sample, velocity, sigma):
    if sample.shape != velocity.shape or not 0 <= sigma <= 1:
        raise ValueError("Unexpected flow inputs")
    return sample.float() - sigma*velocity.float()


def decode(pipe, clean):
    """Reproduce the model's latent normalization and RGBA decode for a diagnostic preview."""
    z = pipe._unpack_latents(clean, 1024, 1024, pipe.vae_scale_factor).to(pipe.vae.dtype)
    mean = z.new_tensor(pipe.vae.config.latents_mean).view(1, 64, 1, 1, 1)
    std = z.new_tensor(pipe.vae.config.latents_std).view_as(mean)
    rgba = pipe.vae.decode(z*std + mean, return_dict=False)[0][:, :, 0]
    if not torch.isfinite(rgba).all():
        raise ValueError("Nonfinite preview")
    return pipe.image_processor.postprocess(rgba, output_type="pil")[0].convert("RGB")


def encode(pipe, image, ref):
    """VAE patch phase depends on the warp. Encode the registered pixels, not a resized token grid."""
    rgba = pipe.image_processor.preprocess(image.convert("RGBA"), width=1024, height=1024)
    z = pipe._encode_vae_image(rgba.unsqueeze(2).to(ref), generator=None)
    return pipe._pack_latents(z, 1, 64, 64, 64).to(ref)


def register(pipe, state, previews):
    ctl, trace = state["control"], state["trace"]
    mode = ctl.meta["arm"]
    pieces = []
    coverage = torch.zeros_like(state["w"])
    for i, mask in enumerate(ctl.panels):
        poses = [estimate(ctl.reference, frame, mask) for frame in previews]
        choice = action(*poses, ctl.meta["limits"])
        latest = poses[-1]
        apply = latest is not None and (mode == "follow" or (mode == "adaptive" and choice == "follow"))
        row = dict(index=i, bbox=list(mask.getbbox()), poses=[asdict(p) if p else None for p in poses],
                   decision=choice, applied=False)
        trace["panels"].append(row)
        if not apply:
            continue
        shifted = warp(mask, mask, latest)
        fg = warp(ctl.mask, mask, latest)
        w = weights(shifted).minimum(weights(fg)).to(coverage.device)
        if not w.any() or ((w > 0) & (coverage > 0)).any():
            row["decision"] = "invalid_support"
            continue
        registered = warp(ctl.reference, mask, latest)
        aligned = encode(pipe, registered, state["ref"])
        coverage = coverage+w
        pieces.append((aligned, w))
        row.update(applied=True, tokens=int((w>0).sum()), destination=list(shifted.getbbox()))
        shifted.save(ctl.folder/f"region-{i}.png")
    return pieces


class AlignMixin(SubjectMixin):
    def controlled(self, control, trace, *, image, callback_on_step_end, **kwargs):
        cfg = control.meta
        mode = cfg["arm"]
        if (self._active is not None or cfg["method"] != "both" or self.vae_scale_factor != 16
                or image.size != (1024, 1024) or control.reference.size != image.size
                or kwargs["true_cfg_scale"] != 1 or kwargs["output_resolution"] != 1024
                or mode not in ("simple", "fixed", "late", "follow", "adaptive")
                or type(self.scheduler).__name__ != "FlowMatchEulerDiscreteScheduler"):
            raise ValueError("Expected one 1024 square Qwen edit, no CFG")
        checks = cfg["previews"]
        if len(checks) != 2 or not (1 <= checks[0] < checks[1] < kwargs["num_inference_steps"]):
            raise ValueError("Need two ordered preview steps")
        trace.update(steps=[], panels=[], previews=[])
        state = dict(control=control, trace=trace, calls=0, pieces=[])
        previews = []

        def capture(module, args, kw, outputs):
            # The transformer input ends with the 4096 noisy target tokens after the reference.
            state["calls"] += 1
            step = state["calls"]
            if step in checks:
                z = kw["hidden_states"][:, -4096:]
                v = outputs[0][:, -4096:]
                sigma = float(self.scheduler.sigmas[step-1])
                state["clean"] = predict(z, v, sigma)

        def callback(pipe, index, timestep, tensors):
            callback_on_step_end(pipe, index, timestep, tensors)
            step = index+1
            if pipe.scheduler.step_index != step or state["calls"] != step:
                raise ValueError("Expected one forward and one Euler update per step")
            if step == 1 and mode in ("fixed", "late"):
                merged = Image.new("L", image.size)
                for mask in control.panels:
                    merged = ImageChops.lighter(merged, mask)
                w = weights(merged).to(state["w"].device).minimum(state["w"])
                state["pieces"] = [(state["ref"], w)]
            if step in checks:
                clean = state.pop("clean")
                preview = decode(pipe, clean)
                previews.append(preview)
                preview.save(control.folder/f"preview-{step}.png")
                trace["previews"].append(dict(step=step, sigma=float(pipe.scheduler.sigmas[index]),
                                              clean_sha256=fingerprint(clean)))
                if step == checks[1] and mode in ("follow", "adaptive", "simple"):
                    state["pieces"] = register(pipe, state, previews)
            active = mode == "fixed" or step >= checks[1]
            sigma = float(pipe.scheduler.sigmas[step])
            pieces = state["pieces"]
            amount = strength(sigma, cfg["flow"]) if active and pieces else 0.
            trace["steps"].append([step, sigma, amount])
            if not amount:
                return {}
            z = tensors["latents"]
            for ref, w in pieces:
                z = update(z, ref, state["noise"], w, sigma, amount, "detail")
            return {"latents": z}

        handle = self.transformer.register_forward_hook(capture, with_kwargs=True)
        self._active = state
        try:
            return self(image=control.reference, callback_on_step_end=callback, **kwargs)
        finally:
            handle.remove()
            self._active = None


@dataclass
class AlignControl(Control):
    panels: list[Image.Image]
    folder: Path
    pipeline_mixin = AlignMixin
