"""Offline Qwen-Image 2.1 edit on frozen ProductGuard development canvases."""
import argparse
import csv
import hashlib
import json
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from PIL import Image

from prepare_models import LOCK, MODELS, ROOT, matches

WORK = MODELS.parent
MODEL = LOCK["qwen21"]
WEIGHTS = MODELS / MODEL["repo_id"].split("/")[-1]
TRIAL = json.loads((ROOT / "configs/trial.json").read_text())
DEV = json.loads((ROOT / "configs/dev-sdxl.json").read_text())
CONFIG = json.loads((ROOT / "configs/qwen21.json").read_text())


TARGET = json.loads((ROOT / "configs/qwen21-target.json").read_text())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_input(key):
    path = WORK / "outputs" / TRIAL["run"] / "inputs" / key / "image.png"
    with (ROOT / "docs/runs/geometry.csv").open(encoding="utf-8-sig") as f:
        row = next(row for row in csv.DictReader(f) if row["id"] == key)
    if digest(path) != row["image_sha256"]:
        raise ValueError(f"Input hash mismatch for {key}")
    with Image.open(path) as original:
        image = original.convert("RGB")
    if image.size != (int(row["width"]), int(row["height"])) or any(n % 32 for n in image.size):
        raise ValueError("Expected frozen canvas with dimensions divisible by 32")
    return image, row


def load_model(pipeline_cls=None):
    from diffusers import QwenImage21Pipeline
    import torch

    return (pipeline_cls or QwenImage21Pipeline).from_pretrained(
        str(WEIGHTS), local_files_only=True, dtype=torch.bfloat16
    )


def specification(args, image, row):
    key = args.variant
    if key == "scene":
        seed, prompt = args.seed, args.prompt
    else:
        seed = (TRIAL["seeds"] | DEV["extra_seeds"])[args.item]
        prompt = CONFIG["prompt"]
    if key in ("T1", "T2", "T3", "D1"):
        keep, remove = TARGET["targets"][args.item]
        prefix = keep + ("" if key == "T1" else "，" + remove) + "。"
        if key == "T3":
            if args.item not in TARGET["geometry"]["items"]:
                raise ValueError("Not in T3 geometry pilot")
            prefix += TARGET["geometry"]["instruction"]
        prompt = prefix + prompt
    if key == "target":
        if args.item != "072":
            raise ValueError("Target diagnostic is specific to 072")
        prompt = CONFIG["target_072"] + prompt
    if key in ("Q2", "Q3"):
        prompt += CONFIG["constraint"]
    if key == "Q3":
        with Image.open(args.plate) as plate:
            if plate.size != image.size:
                raise ValueError("Plate and product canvas sizes differ")
            plate.load()
    extra = {}
    if key == "D1":
        if args.plate or not getattr(args, "detail", None):
            raise ValueError("D1 requires a detail input only")
        x0, y0, x1, y1 = args.box
        if not (0 <= x0 < x1 <= image.width and 0 <= y0 < y1 <= image.height):
            raise ValueError("Invalid detail box")
        with Image.open(args.detail) as detail:
            if detail.mode != "RGB" or detail.size != (x1-x0, y1-y0) or detail.tobytes() != image.crop(args.box).tobytes():
                raise ValueError("Detail differs from frozen source")
        extra = dict(detail_sha256=digest(args.detail), detail_box=list(args.box))
    return dict(
        **extra,
        item=args.item, variant=key, prompt=prompt, seed=seed,
        model=MODEL["repo_id"], revision=MODEL["revision"],
        image_sha256=row["image_sha256"], crop=json.loads(row["crop"]),
        plate_sha256=digest(args.plate) if args.plate else None,
        config=CONFIG["settings"], input_size=list(image.size), dtype="bfloat16",

        packages={p: version(p) for p in ("torch", "torchvision", "diffusers", "transformers",
                                          "accelerate", "Pillow", "huggingface-hub")},
        cpu_offload=args.offload,
    )


def run(args, image, row, out, pipe=None, *, control=None):
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A BF16 GPU is required")
    record = specification(args, image, row)
    if control is not None:
        if args.variant != "scene" or args.plate:
            raise ValueError("Subject control needs a single scene input")
        record.update(control=control.meta, trace={})
    conditions = [image]
    if args.plate:
        with Image.open(args.plate) as plate:
            conditions.append(plate.convert("RGB"))
    if args.variant == "D1":
        conditions.append(image.crop(record["detail_box"]))
    first = pipe is None
    if control is not None and not first and not isinstance(pipe, getattr(control, "pipeline_mixin", object)):
        raise ValueError("Incompatible pipeline for this control")
    record.update(
        started_at=datetime.now(timezone.utc).isoformat(),
        gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
        runner_sha256=digest(Path(__file__)), first_in_process=first,
    )
    out.mkdir(parents=True, exist_ok=False)

    def save_record(state, **extra):
        tmp = out / "record.tmp"
        tmp.write_text(json.dumps(dict(record, status=state, **extra),
                                  ensure_ascii=False, indent=2) + "\n")
        tmp.replace(out / "record.json")

    save_record("running")
    try:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        if first:
            start = time.perf_counter()
            if control is None:
                pipe = load_model()
            else:
                from diffusers import QwenImage21Pipeline
                from productguard.sampling.qwen21 import SubjectMixin

                mixin = getattr(control, "pipeline_mixin", SubjectMixin)

                class SubjectPipeline(mixin, QwenImage21Pipeline):
                    pass

                pipe = load_model(SubjectPipeline)
            if args.offload:
                pipe.enable_model_cpu_offload()
            else:
                pipe.to("cuda")
            torch.cuda.synchronize()
            record["load_s"] = round(time.perf_counter() - start, 3)
        record["scheduler"] = type(pipe.scheduler).__name__
        steps = []

        def count_step(_pipe, index, _t, tensors):
            steps.append(index)
            return {}

        generator = torch.Generator("cuda").manual_seed(record["seed"])
        start = time.perf_counter()
        invoke = pipe if control is None else pipe.controlled
        extra = {} if control is None else dict(control=control, trace=record["trace"])
        edited = invoke(
            image=conditions if len(conditions) > 1 else image,
            prompt=record["prompt"], generator=generator, width=image.width, height=image.height,
            callback_on_step_end=count_step, **extra, **record["config"],
        ).images[0]
        torch.cuda.synchronize()
        record.update(
            inference_s=round(time.perf_counter() - start, 3), steps=len(steps),
            output_size=edited.size, mode=edited.mode,
            peak_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1),
            peak_reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20, 1),
        )
        start = time.perf_counter()
        canvas = out / "raw_canvas.png"
        edited.save(canvas)
        if steps != list(range(record["config"]["num_inference_steps"])) or edited.size != image.size:
            raise RuntimeError("Unexpected step count or canvas size")
        with Image.open(canvas) as check:
            check.load()
            if all(lo == hi for lo, hi in check.convert("RGB").getextrema()):
                raise RuntimeError("Constant image")
            check.crop(record["crop"]).save(out / "raw.png")
        record["save_s"] = round(time.perf_counter() - start, 3)
        save_record("ok", canvas_sha256=digest(canvas), output_sha256=digest(out / "raw.png"))
        print(out, record["inference_s"], "s", flush=True)
        return pipe
    except BaseException as exc:
        save_record("failed", error=repr(exc))
        raise


def verify_weights():
    bad = [name for name, meta in MODEL["files"].items() if not matches(WEIGHTS / name, meta)]
    if bad:
        raise SystemExit(f"Missing or invalid files: {bad}")
    print("Verified", MODEL["revision"], len(MODEL["files"]), "files")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--item", choices=CONFIG["items"], default="072")
    p.add_argument("--variant", choices=("Q1", "Q2", "Q3", "target"), default="Q1")
    p.add_argument("--plate", type=Path, help="Empty same-size studio plate for Q3")
    p.add_argument("--offload", action="store_true", help="Enable model CPU offload")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="Perform one GPU edit")
    mode.add_argument("--load", action="store_true", help="Load all components on CPU only")
    args = p.parse_args()
    if (args.variant == "Q3") != bool(args.plate):
        p.error("Supply --plate only and always for Q3")
    image, row = read_input(args.item)
    specification(args, image, row)
    verify_weights()
    if args.load:
        pipe = load_model()
        print(type(pipe).__name__, sorted(pipe.components))
    elif args.run:
        target = WORK / "outputs" / CONFIG["run"] / args.item / args.variant
        run(args, image, row, target)


if __name__ == "__main__":
    main()
