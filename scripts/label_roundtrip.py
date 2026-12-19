"""Isolate VAE reconstruction of development item 008. No denoising or sampling."""
import json
from time import perf_counter

from PIL import Image
import torch
from diffusers import AutoencoderKLQwenImage21
from diffusers.image_processor import VaeImageProcessor

from prepare_models import matches
from run_qwen21 import MODEL, WEIGHTS, digest, read_input
from run_label import CFG, ITEM, OUT

DETAIL = tuple(CFG["vae_context_box"])


@torch.inference_mode()
def main():
    for name, meta in MODEL["files"].items():
        if name.startswith("vae/") and not matches(WEIGHTS / name, meta):
            raise ValueError(name)
    image, row = read_input(ITEM)
    dest = OUT / "vae"
    dest.mkdir(parents=True, exist_ok=False)
    model = AutoencoderKLQwenImage21.from_pretrained(
        str(WEIGHTS / "vae"), local_files_only=True, dtype=torch.float32
    ).eval()
    processor = VaeImageProcessor(vae_scale_factor=16, vae_latent_channels=64)
    mean = torch.tensor(model.config.latents_mean).view(1, 64, 1, 1, 1)
    std = torch.tensor(model.config.latents_std).view_as(mean)
    results = {}
    for tag, ref in [("full", image), ("detail", image.crop(DETAIL))]:
        start = perf_counter()
        x = processor.preprocess(ref.convert("RGBA"), width=1024, height=1024).unsqueeze(2)
        z = (model.encode(x).latent_dist.mode() - mean) / std
        out = model.decode(z * std + mean, return_dict=False)[0][:, :, 0]
        if not torch.isfinite(out).all() or out.shape != (1, 4, 1024, 1024):
            raise RuntimeError("Invalid VAE output")
        decoded = processor.postprocess(out, output_type="pil")[0]
        path = dest / f"{tag}.png"
        decoded.save(path)
        roi = decoded.crop(DETAIL) if tag == "full" else decoded.resize(ref.size, Image.Resampling.LANCZOS)
        roi.convert("RGB").save(dest / f"{tag}-roi.png")
        results[tag] = dict(seconds=round(perf_counter()-start, 3), shape=list(z.shape), sha256=digest(path))
        print(tag, results[tag], flush=True)
    rec = dict(revision=MODEL["revision"], image_sha256=row["image_sha256"], detail=DETAIL,
               dtype="CPU fp32", torch=torch.__version__, results=results)
    (dest / "record.json").write_text(json.dumps(rec, indent=2)+"\n")


if __name__ == "__main__":
    main()
