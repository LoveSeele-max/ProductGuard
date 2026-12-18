"""Four preselected development items, three new matched samples per item."""
import argparse
import json
import subprocess

import diffusers
import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file
from scipy.ndimage import label

from prepare_models import ROOT, matches
from prepare_trial import CFG, OUT, W, digest, save_image
from run_dev import (BASE, DEV, MODEL, PLAN, ROWS, SEEDS, check_state, dump, folder,
                     generate, inputs, prompt, verify)
from productguard.sampling.sdxl import EdgeInjection, TracedInpaint
from productguard.sampling.structure import ThinInjection, protected

CONFIG = ROOT / "configs/structure.json"
EXP = json.loads(CONFIG.read_text())
RUN = W / "outputs" / EXP["run"]
REPORT = W / "reports" / EXP["run"]
BASELINES = {"B":"standard", "F":"open", "D":"late"}
SCENE = EXP["scene"]


def directory(key, tag):
    if tag in BASELINES:
        return folder(SCENE, key, BASELINES[tag])
    return RUN/key/tag


def geometry(c, reg):
    return protected(c.fg, reg, EXP["opening_radius"], EXP["min_pixels"], EXP["guard_radius"])


def injection(tag, reg, thin):
    if tag == "I":
        return ThinInjection(reg.weight,DEV["pivot"],thin,EXP["max_weight"])
    if tag in ("H","D"):
        return EdgeInjection(reg.weight,"late",DEV["pivot"])
    if tag not in ("G","F","B"):
        raise ValueError(tag)
    return None


def components(mask):
    return int(label(mask, np.ones((3,3),bool))[1])


def preflight():
    if (SCENE!="navy" or len(set(EXP["ids"]))!=4 or len(EXP["ids"])!=4
            or not set(EXP["ids"])<=ROWS.keys() or digest(PLAN)!=EXP["dev_sha256"]
            or digest(OUT/"trial.json")!=DEV["trial_sha256"]
            or CFG!=json.loads((OUT/"trial.json").read_text())):
        raise ValueError("Input or configuration drift")
    for key in EXP["ids"]:
        for mode in BASELINES.values():
            verify(SCENE,key,mode)
        _,c,reg=inputs(key)
        thin,k=geometry(c,reg)
        h,w=c.fg.shape
        z=torch.zeros((1,4,h//8,w//8))
        base=injection("H",reg,thin).latent_weight(z)
        plus=injection("I",reg,thin).latent_weight(z)
        if np.any(k & ~c.fg) or np.any(reg.core & ~k) or not torch.any(plus>base):
            raise ValueError(f"Invalid or inactive intervention: {key}")
        prev=load_file(directory(key,"D")/"steps.safetensors")
        torch.testing.assert_close(prev["19_weight"],base,rtol=0,atol=1e-6)
        print(key,"components",components(reg.core),"->",components(k),
              "core fraction",round(k.sum()/c.fg.sum(),4),"boosted cells",int((plus>base).sum()))


def check(key, tag):
    path=directory(key,tag)
    rec=json.loads((path/"record.json").read_text())
    expected=dict(id=key, mode=tag, scene=SCENE, seed=SEEDS[key], prompt=prompt(SCENE),
                  config=CFG["sdxl"], revision=MODEL["revision"], steps=19, core_max=0,
                  structure_sha256=digest(CONFIG), trial_sha256=DEV["trial_sha256"],
                  plan_sha256=digest(PLAN), image_sha256=ROWS[key]["image_sha256"],
                  mask_sha256=digest(RUN/key/"repaint.png"))
    for field,value in expected.items():
        if rec[field]!=value:
            raise ValueError(f"Drift in {key} {tag}: {field}")
    for name,sha in rec["files"].items():
        if digest(path/name)!=sha:
            raise ValueError(f"Corrupt file: {path/name}")
    state=load_file(path/"initial.safetensors")
    check_state(directory(key,"B"),state)
    ref=load_file(directory(key,"D")/"initial.safetensors")["reference"]
    torch.testing.assert_close(state["reference"],ref,atol=0,rtol=0)
    return rec


def run():
    if not all(matches(BASE/name,meta) for name,meta in MODEL["files"].items()):
        raise ValueError("Checkpoint mismatch")
    RUN.mkdir(parents=True,exist_ok=True)
    if (RUN/"config.json").exists() and json.loads((RUN/"config.json").read_text())!=EXP:
        raise ValueError("Use a fresh run name")
    dump(RUN/"config.json",EXP)
    common=dict(revision=MODEL["revision"],trial_sha256=DEV["trial_sha256"],
                plan_sha256=digest(PLAN),structure_sha256=digest(CONFIG),
                torch=str(torch.__version__),diffusers=diffusers.__version__,
                commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip())
    pipe=None
    for key in EXP["ids"]:
        prepared=inputs(key)
        _,c,reg=prepared
        thin,k=geometry(c,reg)
        root=RUN/key
        root.mkdir(exist_ok=True)
        for name,data in (("thin",thin),("core",k),("repaint",~k)):
            file=root/(name+".png")
            if not file.exists():
                save_image(data,file)
            if not np.array_equal(np.array(Image.open(file)),data.astype(np.uint8)*255):
                raise ValueError(f"Guard changed: {file}")
        for tag in ("G","H","I"):
            target=directory(key,tag)
            if not (target/"record.json").exists():
                if pipe is None:
                    pipe=TracedInpaint.from_pretrained(str(BASE), torch_dtype=torch.float16,
                        variant="fp16",use_safetensors=True,local_files_only=True).to("cuda")
                    pipe.set_progress_bar_config(disable=True)
                mask=Image.fromarray((~k).astype(np.uint8)*255)
                generate(pipe,SCENE,key,tag,common,target,prepared,mask,root/"repaint.png",
                         injection(tag,reg,thin))
            check(key,tag)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--run",action="store_true",help="Generate missing G/H/I pairs")
    args=parser.parse_args()
    preflight()
    if args.run:
        run()
