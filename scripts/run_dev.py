"""SDXL controlled development runs. Stage one verifies the callback on item 079."""
import argparse
import json
import subprocess
import time
import traceback
import numpy as np
import torch
import diffusers
from PIL import Image
from safetensors.torch import load_file, save_file

from prepare_models import LOCK, MODELS, ROOT, matches
from prepare_trial import CFG, OUT, W, digest, read_csv, save_image
from run_trial import dump
from productguard.geometry import Canvas, regions, composite
from productguard.sampling.sdxl import TracedInpaint, EdgeInjection, mix

PLAN = ROOT/"configs/dev-sdxl.json"
DEV = json.loads(PLAN.read_text())
RUN = W/"outputs"/DEV["run"]
REPORT = W/"reports"/DEV["run"]
SEEDS = {**CFG["seeds"], **DEV["extra_seeds"]}
ROWS = {r["id"]: r for r in read_csv(OUT/"geometry.csv")}
MODEL = LOCK["sdxl"]
BASE = MODELS/MODEL["repo_id"].split("/")[-1]


def folder(scene,key,mode):
    if scene=="navy" and key in CFG["seeds"] and mode=="standard":
        return OUT/"sdxl"/key
    return RUN/scene/key/mode


def inputs(key):
    row=ROWS[key]
    src=OUT/"inputs"/key
    for name in ("image","M","K"):
        if digest(src/f"{name}.png")!=row[name+"_sha256"]:
            raise ValueError("Input drift: "+key)
    original=Image.open(src/"image.png").convert("RGB")
    fg=np.array(Image.open(src/"M.png"))==0
    c=Canvas(np.asarray(original),fg,tuple(json.loads(row["crop"])))
    r=regions(fg,CFG["radius"],CFG["thin_fraction"])
    if not np.array_equal(r.core,np.array(Image.open(src/"K.png"))==255):
        raise ValueError("Core drift")
    return original,c,r


def prompt(scene):
    return CFG["prompt"] if scene=="navy" else DEV["studio"]


def verify(scene,key,mode):
    path=folder(scene,key,mode)
    rec=json.loads((path/"record.json").read_text())
    expected=dict(seed=SEEDS[key],id=key,config=CFG["sdxl"],revision=MODEL["revision"],
                  prompt=prompt(scene),image_sha256=ROWS[key]["image_sha256"],
                  trial_sha256=DEV["trial_sha256"],steps=19,core_max=0)
    if mode=="standard":
        expected["mask_sha256"]=ROWS[key]["M_sha256"]
    if path.is_relative_to(RUN):
        expected.update(mode=mode,scene=scene,plan_sha256=digest(PLAN))
    for field,value in expected.items():
        if rec[field]!=value:
            raise ValueError(f"{key}: drift in {field}")
    for name,sha in rec["files"].items():
        if digest(path/name)!=sha:
            raise ValueError(f"File mismatch: {path/name}")
    if mode!="standard":
        check_state(folder(scene,key,"standard"),load_file(path/"initial.safetensors"))
    return rec


def check_state(standard,state):
    baseline=load_file(standard/"initial.safetensors")
    for k in ("noise","initial"):
        torch.testing.assert_close(state[k].cpu(),baseline[k],rtol=0,atol=0)


def sample(pipe,scene,key,mode,common):
    path=folder(scene,key,mode)
    if (path/"record.json").exists():
        verify(scene,key,mode)
        print("Verified existing",scene,key,mode,flush=True)
        return
    if not path.is_relative_to(RUN):
        raise ValueError("Missing trial record, refusing to replace")
    image,c,r=inputs(key)
    mask=Image.fromarray((~(c.fg if mode=="standard" else r.core)).astype(np.uint8)*255)
    cb=EdgeInjection(r.weight,mode,DEV["pivot"]) if mode in ("early","late","zero") else None
    mask_file=OUT/"inputs"/key/("M.png" if mode=="standard" else "M_open.png")
    generate(pipe,scene,key,mode,common,path,(image,c,r),mask,mask_file,cb)


def generate(pipe,scene,key,mode,common,path,prepared,mask,mask_file,cb,state_check=check_state):
    """Run a single matched sample; keep pixel compositing independent of the inpaint mask."""
    image,c,r=prepared
    if not np.array_equal(np.asarray(mask),np.asarray(Image.open(mask_file))):
        raise ValueError("Mask does not match recorded input")
    generator=torch.Generator(device="cpu").manual_seed(SEEDS[key])
    path.mkdir(parents=True,exist_ok=False)
    try:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        with torch.inference_mode():
            out=pipe(prompt=prompt(scene), image=image, mask_image=mask, height=image.height,
                     width=image.width, generator=generator, callback_on_step_end=cb,
                     output_type="pil",**CFG["sdxl"]).images[0]
        torch.cuda.synchronize()
        seconds=time.perf_counter()-start
        peak=torch.cuda.max_memory_allocated()/2**20
        state={k:v.detach().cpu().contiguous() for k,v in pipe.start.items()}
        if mode!="standard":
            state_check(folder(scene,key,"standard"),state)
        save_file(state,path/"initial.safetensors")
        if cb:
            cb.validate()
            dump(path/"trace.json",cb.trace)
            save_file({k:v.cpu().contiguous() for k,v in cb.snapshots.items()},path/"steps.safetensors")
            save_image(cb.spatial[0,0].cpu().numpy()*2,path/"weight_x2.png")
        a=np.asarray(out.convert("RGB"))
        if a.max()==a.min():
            raise ValueError("Degenerate output")
        b=composite(c.rgb,a,r)
        for name,arr in (("A",a),("B",b)):
            save_image(arr,path/f"{name}_canvas.png")
            save_image(c.crop(arr),path/f"{name}.png")
        b=np.asarray(Image.open(path/"B_canvas.png"))
        if not np.array_equal(c.rgb[r.core],b[r.core]) or not np.array_equal(b[~c.fg],a[~c.fg]):
            raise ValueError("Composite drift")
        rec=dict(**common,id=key,mode=mode,scene=scene,seed=SEEDS[key],prompt=prompt(scene),
                 config=CFG["sdxl"],width=image.width,height=image.height,crop=list(c.box),
                 steps=pipe.scheduler.step_index-pipe.scheduler.begin_index,seconds=round(seconds,4),
                 peak_allocated_mib=round(peak,1),core_max=0,image_sha256=ROWS[key]["image_sha256"],
                 mask_sha256=digest(mask_file),
                 files={p.name:digest(p) for p in sorted(path.iterdir()) if p.is_file()})
        dump(path/"record.json",rec)
        print(scene,key,mode,rec["steps"],rec["seconds"],rec["peak_allocated_mib"],flush=True)
    except Exception:
        (path/"error.txt").write_text(traceback.format_exc())
        raise


def pilot_check():
    records={m:verify("navy","079",m) for m in ("standard","open","zero","early","late")}
    for name in ("A_canvas.png","B_canvas.png"):
        if records["open"]["files"][name]!=records["zero"]["files"][name]:
            raise ValueError("GPU zero regression differs from disabled callback")
    schedules=[]
    for mode in ("early","late"):
        path=folder("navy","079",mode)
        trace=json.loads((path/"trace.json").read_text())
        schedules.append([r["coefficient"] for r in trace])
        snaps=load_file(path/"steps.safetensors")
        for i in ("01","10","19"):
            z,ref,w,after=[snaps[i+"_"+k] for k in ("before","ref","weight","after")]
            torch.testing.assert_close(mix(z,ref,torch.zeros_like(w)),z,rtol=0,atol=0)
            torch.testing.assert_close(mix(z,ref,w),after,rtol=0,atol=0)
        if trace[9]["mean_abs_delta"]<=0 or trace[9]["coverage"]<=0:
            raise ValueError("Inactive middle step")
        print(mode,"middle",trace[9],flush=True)
    if schedules[0]!=schedules[1][::-1]:
        raise ValueError("Schedule mismatch")
    print("Pilot passed: identical zero regression, replay, reversed coefficients",flush=True)


def run(stage,choice=None):
    if (CFG!=json.loads((OUT/"trial.json").read_text()) or digest(OUT/"trial.json")!=DEV["trial_sha256"]
            or set(ROWS)!=set(SEEDS) or len(SEEDS)!=8 or set(DEV["studio_ids"])!=set(CFG["seeds"])):
        raise ValueError("Unexpected development inputs")
    if stage=="check":
        pilot_check()
        return
    if stage!="pilot":
        pilot_check()
    if stage=="studio" and choice not in ("early","late"):
        raise ValueError("Select schedule before studio run")
    if not all(matches(BASE/name,meta) for name,meta in MODEL["files"].items()):
        raise ValueError("Checkpoint mismatch")
    RUN.mkdir(parents=True,exist_ok=True)
    if (RUN/"plan.json").exists() and DEV!=json.loads((RUN/"plan.json").read_text()):
        raise ValueError("Change run name instead of changing a frozen plan")
    dump(RUN/"plan.json",DEV)
    common=dict(revision=MODEL["revision"],trial_sha256=DEV["trial_sha256"],plan_sha256=digest(PLAN),
                torch=str(torch.__version__),diffusers=diffusers.__version__,
                commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip())
    pipe=TracedInpaint.from_pretrained(str(BASE),torch_dtype=torch.float16,variant="fp16",
                                      use_safetensors=True,local_files_only=True).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    scene="studio" if stage=="studio" else "navy"
    keys=DEV["studio_ids"] if stage=="studio" else (["079"] if stage=="pilot" else list(ROWS))
    modes=["standard","open",choice] if stage=="studio" else ["standard","open","early","late"]
    if stage=="pilot":
        modes.insert(2,"zero")
    for key in keys:
        for mode in modes:
            sample(pipe,scene,key,mode,common)
    if stage=="pilot":
        pilot_check()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["pilot","navy","studio","check"])
    p.add_argument("--choice",choices=["early","late"])
    args=p.parse_args()
    run(args.stage,args.choice)
