"""Offline checks for the delivery manifest and interrupted runs. No dataset or GPU needed."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import run_delivery as d


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(d.TASKS.read_text())
        self.tasks = self.data["tasks"]

    def test_protocol(self):
        self.assertEqual(self.data["protocol_sha256"], d.digest(d.FILE))
        self.assertEqual(self.data["targets_sha256"], d.digest(d.TARGETS))
        for name, sha in d.CFG["frozen"].items():
            self.assertEqual(d.digest(d.ROOT/name), sha)
        self.assertEqual(len(self.tasks), 32)
        self.assertEqual(len({t["path"] for t in self.tasks}), 32)
        for task in self.tasks:
            self.assertEqual(task["prompt"], d.instruction(task["target"], task["remove"],
                                                           d.CFG["scenes"][task["scene"]]))
            self.assertEqual(task["seed"], d.CFG["seed"])
        for key in {t["item"] for t in self.tasks}:
            pair = [t for t in self.tasks if t["item"]==key]
            self.assertEqual({t["scene"] for t in pair}, {"kitchen","navy"})
            for field in ("seed","image_sha256","source_sha256","target","remove","shard"):
                self.assertEqual(pair[0][field], pair[1][field])

    def test_split_and_duplicate(self):
        rows = [dict(row_idx=i, split="holdout", rgb_sha256=str(i)) for i in range(16)]
        targets = {f"{i:03}":[] for i in range(16)}
        self.assertEqual(len(d.validate_split(rows, rows, targets)), 16)
        for bad in [rows[1:], rows+[rows[0]], rows[1:]+[dict(rows[0], rgb_sha256="1")],
                    rows[1:]+[dict(rows[0],split="dev")]]:
            with self.assertRaises(ValueError):
                d.validate_split(bad, rows, targets)

    def test_disjoint_recovery(self):
        completed = {self.tasks[0]["path"]}
        with patch.object(d, "check_task", side_effect=lambda t: None if t["path"] in completed else t["path"]):
            left, right = (set(d.pending(self.data, i)) for i in [0,1])
            self.assertFalse(left & right)
            self.assertEqual(len(left | right), 31)
            with self.assertRaises(ValueError):
                d.pending(dict(self.data, tasks=self.tasks[1:]))

    def test_corrupt_and_interrupted_results_not_reused(self):
        with TemporaryDirectory() as tmp, patch.object(d, "OUT", Path(tmp)), patch("run_qwen21.version",return_value="x"):
            folder = Path(tmp)/"inputs"/"023"
            folder.mkdir(parents=True)
            img = Image.new("RGB",(64,64),"red")
            img.save(folder/"input.png")
            task = dict(self.tasks[0], image_sha256=d.digest(folder/"input.png"), size=[64,64], crop=[0,0,64,64])
            args, im, row, out = d.check_task(task)
            out.mkdir(parents=True)
            (out/"record.json").write_text('{"status":"failed"}')
            with self.assertRaises((ValueError, FileNotFoundError)):
                d.check_task(task)
            self.assertEqual(json.loads((out/"record.json").read_text())["status"],"failed")
            for name in ("raw_canvas","raw"):
                img.convert("RGBA").save(out/(name+".png"))
            rec = dict(d.specification(args, im, row), status="ok", steps=40, output_size=[64,64],
                       output_sha256=d.digest(out/"raw.png"), canvas_sha256=d.digest(out/"raw_canvas.png"),
                       runner_sha256=d.CFG["frozen"]["scripts/run_qwen21.py"])
            (out/"record.json").write_text(json.dumps(rec))
            self.assertIsNone(d.check_task(task))
            (out/"raw.png").write_bytes(b"damaged")
            with self.assertRaises(ValueError):
                d.check_task(task)
