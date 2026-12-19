"""CPU reading lab. No CUDA, downloads, generation, or writes to experiment folders."""
import argparse
import json
import os
from types import SimpleNamespace

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import torch
from PIL import Image
from transformers import Qwen3VLProcessor
from diffusers import FlowMatchEulerDiscreteScheduler, QwenImage21Pipeline, QwenImage21Transformer2DModel
from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_dimensions, calculate_shift
from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21KVCache

from run_qwen21 import WEIGHTS, digest, read_input
from target_qwen21 import location


class StopBeforeEncoder(Exception):
    pass


class Capture:
    """Stop after the actual processor. No text encoder is loaded or simulated."""
    def __init__(self):
        self.model = SimpleNamespace(norm=torch.nn.Identity())

    def __call__(self, **kwargs):
        self.inputs = kwargs
        raise StopBeforeEncoder


def layout(pipe, capture, item, tag):
    src, row = read_input(item)
    rec = json.loads((location(item, tag) / "record.json").read_text())
    assert rec["image_sha256"] == row["image_sha256"] and rec["status"] == "ok"
    refs = [src]
    if tag == "Q3":
        plate = location(item, tag).parent / "plate.png"
        assert digest(plate) == rec["plate_sha256"]
        with Image.open(plate) as im:
            refs.append(im.convert("RGB"))
    sizes, images, vae_inputs = [], [], []
    for im in refs:
        w, h, _ = calculate_dimensions(rec["config"]["output_resolution"]**2, im.width / im.height)
        sizes.append((w, h))
        rgba = im.convert("RGBA")
        images.append(pipe.image_processor.resize(rgba, width=w, height=h))
        vae_inputs.append(pipe.image_processor.preprocess(rgba, width=w, height=h).unsqueeze(2))
    try:
        pipe.encode_prompt(rec["prompt"], image=images, device=torch.device("cpu"))
    except StopBeforeEncoder:
        inputs = capture.inputs
    else:
        raise RuntimeError("Unexpected text encoder invocation")
    ids = inputs["input_ids"][0][inputs["attention_mask"][0].bool()][pipe._drop_idx:]
    cond = ids == pipe._img_token_id
    shapes = [(1, h//16, w//16) for w, h in sizes + [src.size]]
    n = shapes[-1][1] * shapes[-1][2]
    mask = torch.cat([cond, cond.new_ones(n//4)])
    expanded = torch.repeat_interleave(mask, torch.where(mask, 4, 1))
    _, target = QwenImage21Transformer2DModel.build_token_metadata(expanded, shapes)
    assert target.sum().item() == n
    print(item, tag, "ref_wh", sizes, "target_wh", src.size, "vae_input", tuple(vae_inputs[0].shape))
    print("  pixels", tuple(inputs["pixel_values"].shape), "grid", inputs["image_grid_thw"].tolist(),
          "ids", tuple(inputs["input_ids"].shape), "drop", pipe._drop_idx, "kept", ids.numel())
    print("  ref_slots", int(cond.sum()), "other", int((~cond).sum()), "slots_total", mask.numel(),
          "prefix", int((~target).sum()), "target", n, "joint", expanded.numel())
    return vae_inputs


def scheduler_lab(scheduler):
    cfg = scheduler.config
    mu = calculate_shift(4096, cfg.base_image_seq_len, cfg.max_image_seq_len, cfg.base_shift, cfg.max_shift)
    scheduler.set_timesteps(sigmas=np.linspace(1, 1/40, 40), mu=mu, device="cpu")
    scheduler.set_begin_index(0)
    print("mu", mu, "steps", len(scheduler.timesteps), "sigmas", len(scheduler.sigmas))
    for i in (0, 1, 19, 38, 39):
        a, b = scheduler.sigmas[i:i+2].tolist()
        print(f"  i={i:2} t={scheduler.timesteps[i].item():.6f} sigma={a:.8f} next={b:.8f} dt={b-a:.8f}")
    x, v = torch.tensor([0.80]), torch.tensor([0.30])
    y = scheduler.step(v, scheduler.timesteps[0], x, return_dict=False)[0]
    torch.testing.assert_close(y, x + (scheduler.sigmas[1] - scheduler.sigmas[0]) * v)
    print("  scalar example", y.item())


def cache_lab():
    # Toy model with random weights. Two 2x2 image grids and two non-image tokens.
    torch.manual_seed(7)
    net = QwenImage21Transformer2DModel(num_layers=1, num_attention_heads=1, context_in_dim=128).eval()
    cache = QwenImage21KVCache(1)
    args = dict(encoder_hidden_states=torch.randn(1, 3, 128), img_shapes=[[(1, 2, 2), (1, 2, 2)]],
                img_mask=torch.tensor([[False, True, False, True]]))
    ref = torch.randn(1, 4, 64)
    first = torch.cat([ref, torch.randn_like(ref)], dim=1)
    second = torch.cat([ref, torch.randn_like(ref)], dim=1)
    y0 = net(first, timestep=torch.tensor([1.]), kv_cache=cache, kv_cache_mode="extract", **args).sample
    y1 = net(second, timestep=torch.tensor([.8]), kv_cache=cache, kv_cache_mode="cached", **args).sample
    full = net(second, timestep=torch.tensor([.8]), **args).sample
    torch.testing.assert_close(y1, full[:, -4:], atol=1e-5, rtol=1e-5)
    print("toy only: full, cached, prefix K, max diff", tuple(y0.shape), tuple(y1.shape),
          tuple(cache.get_layer(0).get()[0].shape), float((y1 - full[:, -4:]).abs().max()))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vae", action="store_true", help="Also encode the 072 reference with actual VAE weights, CPU FP32")
    args = parser.parse_args()
    processor = Qwen3VLProcessor.from_pretrained(str(WEIGHTS / "processor"), local_files_only=True)
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(str(WEIGHTS / "scheduler"), local_files_only=True)
    capture = Capture()
    pipe = QwenImage21Pipeline(scheduler=scheduler, vae=None, text_encoder=capture,
                              processor=processor, transformer=None)
    for item, tag in [("072", "Q1"), ("072", "T2"), ("072", "Q3"), ("043", "T2")]:
        inputs = layout(pipe, capture, item, tag)
        if (item, tag) == ("072", "T2"):
            chair = inputs
    x = torch.arange(4096*64).view(1, 64, 1, 64, 64)
    packed = pipe._pack_latents(x, 1, 64, 64, 64)
    assert torch.equal(pipe._unpack_latents(packed, 1024, 1024, 16), x)
    print("pack/unpack OK", tuple(packed.shape))
    scheduler_lab(scheduler)
    cache_lab()
    if args.vae:
        from diffusers import AutoencoderKLQwenImage21
        pipe.vae = AutoencoderKLQwenImage21.from_pretrained(str(WEIGHTS / "vae"), local_files_only=True,
                                                            dtype=torch.float32).eval()
        gen = torch.Generator("cpu").manual_seed(2026121807)
        noise, ref = pipe.prepare_latents(chair, 1, 64, 1024, 1024, torch.float32, "cpu", gen)
        assert torch.isfinite(ref).all() and noise.shape == ref.shape == (1, 4096, 64)
        print("072 CPU FP32 noise, reference", tuple(noise.shape), tuple(ref.shape))


if __name__ == "__main__":
    main()
