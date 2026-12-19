"""One native sample per frozen development item. No seed search, no holdout data."""
import argparse
import json
import platform
import subprocess
import time
import traceback
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import diffusers
import numpy as np
import torch
import transformers
from diffusers import FluxFillPipeline, StableDiffusionXLInpaintPipeline
from PIL import Image
from safetensors.torch import save_file

from prepare_models import LOCK, MODELS, matches
from prepare_trial import CFG, OUT, digest, read_csv, save_image
from productguard.geometry import Canvas, regions, composite


def dump(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


@contextmanager
def capture_noise(pipe, state):
    # Single-threaded process. Intercept only the initial random draw inside
    # prepare_latents and return the original tensor without advancing RNG.
    prepare = pipe.prepare_latents
    module = prepare.__func__.__globals__
    randn = module["randn_tensor"]

    def observe(*args, **kwargs):
        noise = randn(*args, **kwargs)
        if "noise" in state:
            raise RuntimeError("Ambiguous initial noise")
        state["noise"] = noise.detach().clone()
        return noise

    def wrapped(*args, **kwargs):
        with patch.dict(module, randn_tensor=observe):
            result = prepare(*args, **kwargs)
        state["initial"] = result[0].detach().clone()
        return result

    with patch.object(pipe, "prepare_latents", wrapped):
        yield


def sample(pipe, model, row, directory, common):
    key = row["id"]
    folder = OUT/"inputs"/key
    for name in ["image","M","K"]:
        if digest(folder/(name+".png")) != row[name+"_sha256"]:
            raise ValueError(f"Changed input {key}/{name}")
    image = Image.open(folder/"image.png").convert("RGB")
    m = Image.open(folder/"M.png").convert("L")
    width, height = image.size
    c = Canvas(np.asarray(image), np.asarray(m)==0, tuple(json.loads(row["crop"])))
    r = regions(c.fg,CFG["radius"],CFG["thin_fraction"])
    if not np.array_equal(r.core,np.array(Image.open(folder/"K.png"))==255):
        raise ValueError("Core has changed")
    mm = pipe.mask_processor.preprocess(m,height=height,width=width)
    if not np.array_equal(mm.numpy()[0,0],~c.fg):
        raise ValueError("Mask changed in pipeline")
    seed = CFG["seeds"][key]
    if int(row["seed"]) != seed:
        raise ValueError("Seed changed")
    gen = torch.Generator(device="cpu").manual_seed(seed)
    state, steps = {}, []

    def step_end(pipeline,i,t,kwargs):
        steps.append(i)
        return kwargs

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    with torch.inference_mode(), capture_noise(pipe,state):
        sample_image = pipe(prompt=CFG["prompt"],image=image,mask_image=m,
                            width=width,height=height,generator=gen,
                            callback_on_step_end=step_end, output_type="pil",
                            **CFG[model]).images[0]
    torch.cuda.synchronize()
    seconds = time.perf_counter()-start
    peak = torch.cuda.max_memory_allocated()/2**20
    reserved = torch.cuda.max_memory_reserved()/2**20
    if not steps or steps != list(range(len(steps))) or "noise" not in state:
        raise RuntimeError("Failed to capture sampling state")
    save_file({k:v.cpu().contiguous() for k,v in state.items()},directory/"initial.safetensors")
    a = np.asarray(sample_image.convert("RGB"))
    save_image(a, directory/"A_canvas.png")
    if a.shape != c.rgb.shape or a.max()==a.min():
        raise ValueError("Invalid decoded image")
    b = composite(c.rgb,a,r)
    save_image(b, directory/"B_canvas.png")
    b = np.asarray(Image.open(directory/"B_canvas.png"))
    diff = np.abs(b.astype(np.int16)-c.rgb)[r.core]
    if diff.max() or not np.array_equal(a[~c.fg], b[~c.fg]):
        raise ValueError("Core or background changed")
    save_image(c.crop(a),directory/"A.png")
    save_image(c.crop(b),directory/"B.png")
    record = dict(**common, id=key, seed=seed, prompt=CFG["prompt"], config=CFG[model],
                  width=width,height=height,crop=list(c.box),steps=len(steps),seconds=round(seconds,3),
                  peak_allocated_mib=round(peak,1),peak_reserved_mib=round(reserved,1),
                  core_max=int(diff.max()),core_changed_pixels=int((diff!=0).any(axis=1).sum()),
                  core_pixels=int(r.core.sum()),foreground_pixels=int(c.fg.sum()),
                  noise_shape=list(state["noise"].shape),initial_shape=list(state["initial"].shape),
                  image_sha256=row["image_sha256"],mask_sha256=row["M_sha256"],
                  files={p.name:digest(p) for p in sorted(directory.iterdir())
                         if p.suffix in (".png",".safetensors")})
    dump(directory/"record.json",record)
    print(key,seconds,peak,"MiB",len(steps),"steps",flush=True)


def main(model):
    if json.loads((OUT/"trial.json").read_text()) != CFG:
        raise ValueError("Frozen trial configuration mismatch")
    rows = [r for r in read_csv(OUT/"geometry.csv") if r["seed"]]
    if len(rows)!=4 or {r["id"] for r in rows}!=set(CFG["seeds"]):
        raise ValueError("Trial inputs differ from the plan")
    lock = LOCK[model]
    base = MODELS/lock["repo_id"].split("/")[-1]
    for name, meta in lock["files"].items():
        if not matches(base/name,meta):
            raise ValueError(f"Missing or invalid file: {name}")
    dest = OUT/model
    dest.mkdir(exist_ok=True)
    config_hash = digest(OUT/"trial.json")
    pending = []
    for row in rows:
        directory = dest/row["id"]
        if (directory/"record.json").exists():
            prev = json.loads((directory/"record.json").read_text())
            if (prev["trial_sha256"]!=config_hash or prev["revision"]!=lock["revision"]
                or prev["image_sha256"]!=row["image_sha256"] or prev["mask_sha256"]!=row["M_sha256"]
                or any(digest(directory/k)!=v for k,v in prev["files"].items())):
                raise ValueError(f"Existing result mismatch: {directory}")
            print("Verified existing", row["id"])
        elif directory.exists():
            raise FileExistsError(f"Archive incomplete attempt first: {directory}")
        else:
            pending.append(row)
    if not pending:
        return
    cls = FluxFillPipeline if model=="fill" else StableDiffusionXLInpaintPipeline
    options = dict(torch_dtype=torch.bfloat16) if model=="fill" else dict(torch_dtype=torch.float16,variant="fp16")
    start=time.perf_counter()
    pipe = cls.from_pretrained(str(base),local_files_only=True,use_safetensors=True,**options).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    torch.cuda.synchronize()
    load_seconds=round(time.perf_counter()-start,3)
    common=dict(model=model,revision=lock["revision"],trial_sha256=config_hash,
                python=platform.python_version(),torch=str(torch.__version__),cuda=torch.version.cuda,
                diffusers=diffusers.__version__,transformers=transformers.__version__,
                gpu=torch.cuda.get_device_name(),dtype=str(pipe.dtype),offload=False,
                scheduler=type(pipe.scheduler).__name__,load_seconds=load_seconds,
                commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip())
    dump(dest/"scheduler.json",dict(pipe.scheduler.config))
    print(common,flush=True)
    for index,row in enumerate(pending):
        directory = dest/row["id"]
        directory.mkdir()
        try:
            sample(pipe,model,row,directory,dict(common,cold=index==0))
        except Exception:
            (directory/"error.txt").write_text(traceback.format_exc())
            raise


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",choices=("sdxl", "fill"))
    main(parser.parse_args().model)
