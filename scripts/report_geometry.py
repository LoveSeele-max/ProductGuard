"""Render the same-coordinate T2/T3 comparison with optional reference silhouettes."""
import base64
import csv
import json
import shutil

from report_qwen21 import sheet
from run_qwen21 import TARGET, WORK, ROOT, digest
from target_qwen21 import location, plan

REPORT = WORK / "reports" / TARGET["geometry"]["run"]


def build():
    if plan(geometry=True):
        raise ValueError("Missing T3 results")
    with (REPORT / "evidence.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    with (ROOT / "docs/runs/qwen21-target.csv").open() as stream:
        previous = {r["item"]: r for r in csv.DictReader(stream) if r["tag"] == "T2"}
    indexed = {(r["item"], r["tag"]): r for r in rows}
    if len(indexed) != 4 or len(rows) != 4:
        raise ValueError("Expected exactly four measurements")
    cases = {}
    paths = []
    for item in TARGET["geometry"]["items"]:
        folder = REPORT / item
        cases[item] = {"mask": base64.b64encode((folder / "P.png").read_bytes()).decode("ascii")}
        paths.append((item+"   Original", folder / "source.png"))
        for tag in ("T2", "T3"):
            metrics = indexed[item, tag]
            src = location(item, tag)
            if digest(src / "raw.png") != metrics["output_sha256"]:
                raise ValueError("Output changed since measurement")
            if tag == "T2" and metrics != previous[item]:
                raise ValueError("Historical T2 control or evidence changed")
            shutil.copyfile(src / "record.json", folder / f"{tag}.json")
            record = json.loads((src / "record.json").read_text())
            cases[item][tag] = {**metrics, "prompt": record["prompt"]}
            paths.append((item+"   "+tag, folder / f"{tag}.png"))
    sheet(paths, 460, 3, REPORT / "overview.png")
    template = (ROOT / "scripts/geometry.html").read_text()
    (REPORT / "index.html").write_text(template.replace("__DATA__", json.dumps(cases, ensure_ascii=False)))


if __name__ == "__main__":
    build()
