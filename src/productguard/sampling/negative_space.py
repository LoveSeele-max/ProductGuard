"""Background initialization and gap-aware Euler guidance for SDXL."""
import numpy as np
import torch
from scipy import ndimage as ndi

from .sdxl import TracedInpaint, spatial
from .structure import ThinInjection


def substantial(mask, minimum):
    ids,_ = ndi.label(mask, np.ones((3,3),bool))
    keep = np.bincount(ids.ravel()) >= minimum
    keep[0] = False
    return keep[ids]


def geometry(p, cfg):
    """Negative space = closed holes plus narrow open gaps. Keep contact strip free."""
    if p.dtype != bool or not p.any() or p.all():
        raise ValueError("Non-degenerate binary mask required")
    r = cfg["close_radius"]
    border = 2*r+2
    padded = np.pad(p, border)
    d = ndi.distance_transform_edt(~padded)
    closing = ndi.distance_transform_edt(d <= r) > r
    closed = closing[border:-border,border:-border]
    holes = ndi.binary_fill_holes(p) & ~p
    gap = substantial(holes | (closed & ~p), cfg["min_gap"])
    y = np.nonzero(p)[0]
    foot = y.max()+1-round(cfg["contact_height"]*(y.max()-y.min()+1))
    dist = d[border:-border,border:-border]
    outer = np.maximum(0, 1 - (dist-1)/cfg["outer_radius"])
    outer[p | gap] = 0
    outer[foot:] = 0
    return gap, outer.astype(np.float32)


def navy_plate(p):
    """A smooth, empty navy studio reference, no object pixels or model calls."""
    h,w = p.shape
    y,x = np.ogrid[:h,:w]
    x = x/(w-1)
    horizon = int(np.nonzero(p)[0].max()*0.84)
    yy = (y-horizon)/h
    glow = np.exp(-((x-0.81)/0.49)**2 - ((yy+0.08)/0.56)**2)
    deck = 0.5+0.5*np.tanh(yy/0.012)
    brightness = glow + deck*0.32*np.exp(-np.maximum(yy,0)/0.20)
    rgb = np.array([9.,16.,33.]) + brightness[...,None]*[32.,48.,72.]
    return np.rint(rgb).astype(np.uint8)


class PlateInpaint(TracedInpaint):
    """Only swap the initial image latent. Retain the original image as foreground reference."""
    def prepare_latents(self, *args, **kwargs):
        # Diffusers 0.34 SDXL passes generator as the 7th positional argument.
        generator = kwargs.get("generator") if len(args)<7 else args[6]
        rng = generator.get_state()
        original, eps = super().prepare_latents(*args, **kwargs)
        ref = self.start["reference"]
        img = kwargs["image"].to(ref)
        plate = self.image_processor.preprocess(self.plate, height=img.shape[-2],
                                                width=img.shape[-1]).to(ref)
        p = torch.as_tensor(self.foreground,device=img.device)[None,None]
        def encode(x):
            clone = torch.Generator(device=generator.device)
            clone.set_state(rng)
            return self._encode_vae_image(x, generator=clone)
        initref = encode(torch.where(p,img,plate))
        bg = encode(plate)
        new = self.scheduler.add_noise(initref,eps,kwargs["timestep"])
        self.start.update(initial=new.clone(),initial_before=original,background=bg,initref=initref)
        return new, eps


def background_weight(fg_w, gap, outer, fraction, cfg):
    # Gap and outer are disjoint before area pooling. Give priority to foreground.
    g = cfg["gap_end"]+(cfg["gap_start"]-cfg["gap_end"])*(1-fraction)
    return (1-fg_w)*(gap*g+outer*cfg["outer_start"]*(1-fraction))


class DualReference(ThinInjection):
    def __init__(self, pixels, pivot, thin, cap, gap, outer, cfg):
        super().__init__(pixels,pivot,thin,cap)
        self.gap, self.outer, self.cfg = gap, outer, cfg

    def __call__(self,pipe,i,timestep,kwargs):
        z = kwargs["latents"]
        fg_out = super().__call__(pipe,i,timestep,kwargs)["latents"]
        if i==0:
            self.gap_w = spatial(self.gap,z)
            self.outer_w = spatial(self.outer,z)
        last = len(self.schedule)-1
        fg_w = self.spatial*self.schedule[i]
        bg_w = background_weight(fg_w,self.gap_w,self.outer_w,i/last,self.cfg)
        if torch.any(fg_w+bg_w>1.000001) or torch.any(bg_w<0):
            raise ValueError("Invalid joint weight")
        s = pipe.scheduler
        bg = pipe.start["background"]
        if i!=last:
            bg = s.add_noise(bg,pipe.start["noise"],s.timesteps[s.step_index:s.step_index+1])
        # Add the background correction relative to the unmodified step. This
        # preserves I's foreground contribution, including FP16 rounding.
        updated = (fg_out.float() + bg_w*(bg.float()-z.float())).to(z.dtype)
        out = torch.where(bg_w>0,updated,fg_out)
        if not torch.isfinite(out).all():
            raise ValueError("Nonfinite latent")
        self.trace[-1].update(bg_max=float(bg_w.max()),bg_cells=int((bg_w>0).sum()),
                              bg_delta=float((out.float()-fg_out.float()).abs().sum()),
                              joint_max=float((fg_w+bg_w).max()))
        if i in (0,last//2,last):
            self.snapshots[f"{i+1:02}_bg_weight"] = bg_w.clone()
            self.snapshots[f"{i+1:02}_joint"] = out.clone()
        return {"latents":out}
