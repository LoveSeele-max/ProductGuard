"""J/K/L: replace initialization, guide gaps, then guide the outer band."""
import argparse
import json
import subprocess
import numpy as np
import torch
import diffusers
from PIL import Image
from safetensors.torch import load_file

from prepare_models import ROOT, matches
from prepare_trial import W, CFG, digest, save_image
from run_dev import generate, DEV, PLAN, BASE, MODEL, dump, inputs, ROWS, SEEDS
from run_structure import (RUN as OLD, CONFIG, EXP, SCENE, check as verify_old,
                           directory, geometry as guard, injection, preflight)
from productguard.sampling.negative_space import PlateInpaint, DualReference, geometry, navy_plate

SETTINGS = ROOT/"configs/negative-space.json"
C = json.loads(SETTINGS.read_text())
RUN = W/"outputs"/C["run"]
REPORT = W/"reports"/C["run"]


def path_for(key,tag):
    return directory(key,tag) if tag in ("B","I") else RUN/key/tag


def compare_start(key,tag,state):
    base=load_file(directory(key,"I")/"initial.safetensors")
    for k in ["noise","initial","reference"]:
        torch.testing.assert_close(state["initial_before" if k=="initial" else k],base[k],atol=0,rtol=0)
    if torch.equal(state["initial"],base["initial"]):
        raise ValueError("No initialization change")
    if tag!="J":
        other=load_file(path_for(key,"J")/"initial.safetensors")
        for k in state:
            torch.testing.assert_close(state[k],other[k],atol=0,rtol=0)


def verify(key,tag):
    if tag=="I":
        return verify_old(key,tag)
    folder=path_for(key,tag)
    rec=json.loads((folder/"record.json").read_text())
    for k,v in dict(id=key,mode=tag,seed=SEEDS[key],steps=19,core_max=0,
                    scene=SCENE,prompt=CFG["prompt"],config=CFG["sdxl"],revision=MODEL["revision"],
                    structure_sha256=digest(CONFIG),negative_sha256=digest(SETTINGS),
                    image_sha256=ROWS[key]["image_sha256"],mask_sha256=digest(OLD/key/"repaint.png"),
                    plan_sha256=digest(PLAN),trial_sha256=DEV["trial_sha256"]).items():
        if rec[k]!=v:
            raise ValueError(f"{key} {tag} drift in {k}")
    for f,sha in rec["files"].items():
        if digest(folder/f)!=sha:
            raise ValueError(f"Corrupt output: {folder/f}")
    compare_start(key,tag,load_file(folder/"initial.safetensors"))
    old=load_file(directory(key,"I")/"steps.safetensors")
    snap=load_file(folder/"steps.safetensors")
    for step in ("01","10","19"):
        name=step+"_weight"
        torch.testing.assert_close(old[name],snap[name],atol=0,rtol=0)
    trace=json.loads((folder/"trace.json").read_text())
    if len(trace)!=19 or trace[9]["mean_abs_delta"]<=0:
        raise ValueError("Missing foreground injection")
    if tag!="J" and not any(row["bg_delta"]>0 for row in trace):
        raise ValueError("No background contribution")
    return rec


def run(infer):
    if C["ids"]!=EXP["ids"] or C["structure_sha256"]!=digest(CONFIG):
        raise ValueError("Structure trial drift")
    preflight()
    if infer and not all(matches(BASE/name,meta) for name,meta in MODEL["files"].items()):
        raise ValueError("Invalid model files")
    RUN.mkdir(exist_ok=True,parents=True)
    if (RUN/"settings.json").exists() and json.loads((RUN/"settings.json").read_text())!=C:
        raise ValueError("Use a new run name")
    dump(RUN/"settings.json",C)
    common=dict(revision=MODEL["revision"],trial_sha256=DEV["trial_sha256"],
                plan_sha256=digest(PLAN),structure_sha256=digest(CONFIG),negative_sha256=digest(SETTINGS),
                torch=str(torch.__version__),diffusers=diffusers.__version__,
                commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip())
    pipe=None
    for key in C["ids"]:
        verify_old(key,"I")
        prepared=inputs(key)
        _,c,reg=prepared
        thin,k=guard(c,reg)
        mask_file=OLD/key/"repaint.png"
        mask=Image.fromarray((~k).astype(np.uint8)*255)
        gap,outer=geometry(c.fg,C)
        plate=navy_plate(c.fg)
        out=RUN/key
        out.mkdir(exist_ok=True)
        print(key,"gap",gap.sum(),"outer",(outer>0).sum(),flush=True)
        if not gap.any() or not outer.any() or np.any((outer>0) & (gap|c.fg)):
            raise ValueError("Invalid regions")
        for name,arr in [("plate",plate),("gap",gap),("outer",outer)]:
            file=out/f"{name}.png"
            if not file.exists():
                save_image(arr,file)
            expected=arr if arr.dtype==np.uint8 else np.rint(arr.astype(np.float32)*255).astype(np.uint8)
            np.testing.assert_array_equal(expected,np.asarray(Image.open(file)))
        if not infer:
            continue
        for tag in "JKL":
            path=path_for(key,tag)
            if not (path/"record.json").exists():
                if pipe is None:
                    pipe=PlateInpaint.from_pretrained(str(BASE),torch_dtype=torch.float16,
                        variant="fp16",local_files_only=True,use_safetensors=True).to("cuda")
                    pipe.set_progress_bar_config(disable=True)
                pipe.plate=Image.fromarray(plate)
                pipe.foreground=c.fg
                cb=injection("I",reg,thin) if tag=="J" else DualReference(
                    reg.weight,DEV["pivot"],thin,EXP["max_weight"],gap,
                    outer if tag=="L" else np.zeros_like(outer),C)
                generate(pipe,SCENE,key,tag,common,path,prepared,mask,mask_file,cb,
                         state_check=lambda _,state:compare_start(key,tag,state))
            verify(key,tag)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--run",action="store_true")
    run(parser.parse_args().run)
