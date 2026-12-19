"""Check local pipeline load and sampling hooks without generating images."""
import argparse
import inspect
import json
import torch
from diffusers import FluxFillPipeline, StableDiffusionXLInpaintPipeline
from PIL import Image
from prepare_models import LOCK, MODELS


def inspect_hooks(pipeline):
    call = inspect.signature(pipeline.__call__).parameters
    source = inspect.getsource(pipeline.__call__)
    assert {'mask_image', 'callback_on_step_end', 'callback_on_step_end_tensor_inputs'} <= call.keys()
    assert 'latents' in pipeline._callback_tensor_inputs
    assert source.index("self.scheduler.step(") < source.index("callback_outputs = callback_on_step_end(")
    assert 'latents = callback_outputs.pop("latents"' in source
    prepare = inspect.getsource(pipeline.prepare_latents)
    assert "noise = randn_tensor" in prepare
    if pipeline is FluxFillPipeline:
        assert "self.scheduler.scale_noise" in prepare and "_pack_latents" in prepare
    else:
        assert "return_noise" in prepare
    print(pipeline.__name__, "mask / noise / post-step latent writeback present in source")


@torch.inference_mode()
def probe(model):
    folder = MODELS / LOCK[model]['repo_id'].split('/')[-1]
    cls = FluxFillPipeline if model == 'fill' else StableDiffusionXLInpaintPipeline
    options = dict(torch_dtype=torch.bfloat16) if model == 'fill' else dict(torch_dtype=torch.float16, variant="fp16")
    pipe = cls.from_pretrained(str(folder), local_files_only=True, use_safetensors=True, **options)
    report = dict(pipeline=cls.__name__, scheduler=type(pipe.scheduler).__name__, device=str(pipe.device),
                  dtype=str(pipe.dtype), revision=LOCK[model]['revision'])
    for level in (0, 255):
        mask = pipe.mask_processor.preprocess(Image.new('L',(128,128),level),height=128,width=128)
        assert torch.all(mask == level//255)
    report['mask_black_white'] = [0,1]
    if model == "sdxl":
        assert pipe.unet.config.in_channels == 9
        pipe.scheduler.set_timesteps(20, device="cpu")
        ts, count = pipe.get_timesteps(20, 0.99, "cpu")
        z0 = torch.full((1,4,16,16), 0.125)
        z, eps, ref = pipe.prepare_latents(
            1,4,128,128,torch.float32,"cpu",torch.Generator().manual_seed(79),
            image=z0,timestep=ts[:1],is_strength_max=False,return_noise=True,return_image_latents=True,
        )
        torch.testing.assert_close(z, pipe.scheduler.add_noise(ref,eps,ts[:1]),rtol=0,atol=0)
        assert torch.equal(ref,z0)
        report.update(requested_steps=20, strength=0.99, effective_steps=int(count),
                      timesteps=len(ts), noise_roundtrip="exact on synthetic latent", unet_channels=9)
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--load", choices=("sdxl", "fill"))
    args=parser.parse_args()
    for cls in (StableDiffusionXLInpaintPipeline,FluxFillPipeline):
        inspect_hooks(cls)
    if args.load:
        probe(args.load)
