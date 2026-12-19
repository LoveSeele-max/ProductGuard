"""Make a local-only target ablation report after both JudgeGate passes."""
import csv
import json
from report_qwen21 import sheet
from target_qwen21 import TARGET, WORK, location
from run_qwen21 import ROOT, digest

REPORT = WORK / "reports" / TARGET["run"]
TAGS = ["Q1", "T1", "T2", "Q3"]


def load(name):
    with (REPORT / name).open() as f:
        rows = list(csv.DictReader(f))
    indexed = {(r["item"], r["tag"]): r for r in rows}
    if len(rows) != 16 or len(indexed) != len(rows):
        raise ValueError(f"Incomplete results: {name}")
    return indexed


def build():
    records = load("evidence.csv")
    judgments = load("identity.csv")
    archive = ROOT / "docs/runs/qwen21-target.csv"
    with archive.open() as f:
        reviewed = {(r["item"], r["tag"]): r["output_sha256"] for r in csv.DictReader(f)}
    notes = json.loads((ROOT / "configs/qwen21-target-review.json").read_text())
    cases = {}
    overview = []
    for item in TARGET["targets"]:
        base = REPORT / item
        overview.append((item+"   Original", base / "source.png"))
        cases[item] = {}
        for tag in TAGS:
            row = records[item, tag]
            meta = json.loads((location(item, tag) / "record.json").read_text())
            reply = json.loads((base / f"{tag}-judgment.json").read_text())
            if (row["output_sha256"] != meta["output_sha256"]
                    or reply["request"]["images"][1]["source_sha256"] != digest(base / f"{tag}.png")):
                raise ValueError("Image changed since evaluation")
            cases[item][tag] = {**row, **judgments[item, tag], "prompt": meta["prompt"]}
            if reviewed.get((item, tag)) == row["output_sha256"]:
                cases[item][tag].update(note=notes[item]["note"], clear=tag in notes[item]["clear"],
                                        merged=(item == "008" and tag != "T2"))
            overview.append((item+"   "+tag, base / f"{tag}.png"))
    sheet(overview, 350, 5, REPORT / "overview.png")
    template = (ROOT / "scripts/targets.html").read_text()
    data = json.dumps(cases, ensure_ascii=False).replace("<", "\\u003c")
    (REPORT / "index.html").write_text(template.replace("__CASES__", data))


if __name__ == "__main__":
    build()
