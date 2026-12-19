"""Test naming vs naming plus explicit removal. Reuse the existing 072 diagnostic."""
import argparse
from types import SimpleNamespace

from batch_qwen21 import OUT, validate
from run_qwen21 import TARGET, WORK, read_input, run, specification, verify_weights

DEST = WORK / "outputs" / TARGET["run"]


def location(item, variant):
    if variant in ("Q1", "Q3"):
        return OUT / item / variant
    if (item, variant) == ("072", "T2"):
        return OUT / item / "target"
    return DEST / item / variant


def plan():
    if set(TARGET["targets"]) != {"072", "043", "079", "008"}:
        raise ValueError("Unexpected target set")
    pending = []
    for item in TARGET["targets"]:
        image, row = read_input(item)
        for variant in ("Q1", "Q3", "T1", "T2"):
            args = SimpleNamespace(item=item, variant=variant, offload=False,
                                   plate=OUT / item / "plate.png" if variant == "Q3" else None)
            out = location(item, variant)
            spec = specification(args, image, row)
            if out.name == "target":
                spec["variant"] = "target"  # All other fields, including prompt, must match.
            if out.exists() or out.is_relative_to(OUT):
                validate(out, spec)
                print("Reuse", item, variant, out.name)
            else:
                pending.append((args, image, row, out))
                print("Pending", item, variant, spec["seed"], spec["prompt"])
    return pending


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Generate missing T samples")
    opts = parser.parse_args()
    tasks = plan()
    verify_weights()
    print(len(tasks), "pending")
    if opts.run:
        pipe = None
        for task in tasks:
            pipe = run(*task, pipe=pipe)
