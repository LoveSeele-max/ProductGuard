"""CPU-only contract tests, no weights or development photos needed."""
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from batch_qwen21 import CONFIG, digest, jobs, specification, validate


class QwenBatchTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("run_qwen21.version", return_value="test"))
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.image = Image.new("RGB", (64, 32))
        self.plate = self.out / "plate.png"
        self.image.save(self.plate)

    def spec(self, variant, item="072"):
        args = SimpleNamespace(item=item, variant=variant, offload=False,
                               plate=self.plate if variant == "Q3" else None)
        return specification(args, self.image, dict(image_sha256="test", crop="[0,0,64,32]"))

    def test_independent_diagnostic_and_matrix(self):
        diagnostic, *matrix = jobs()
        self.assertEqual(diagnostic, ("072", "target"))
        self.assertEqual(len(matrix), 18)
        self.assertEqual(set(matrix), {(k, v) for k in ("072", "039", "043", "040", "079", "008")
                                       for v in ("Q1", "Q2", "Q3")})

    def test_single_factor_comparisons(self):
        q1, q2, q3, target = map(self.spec, ("Q1", "Q2", "Q3", "target"))
        self.assertEqual(q2, dict(q1, variant="Q2", prompt=q1["prompt"] + CONFIG["constraint"]))
        self.assertEqual(q3, dict(q2, variant="Q3", plate_sha256=digest(self.plate)))
        self.assertEqual(target, dict(q1, variant="target", prompt=CONFIG["target_072"] + q1["prompt"]))
        with self.assertRaises(ValueError):
            self.spec("target", "039")
        Image.new("RGB", (32, 32)).save(self.plate)
        with self.assertRaises(ValueError):
            self.spec("Q3")

    def test_target_ablation(self):
        from target_qwen21 import TARGET, OUT, DEST, location

        self.assertEqual(self.spec("T2"), dict(self.spec("target"), variant="T2"))
        for item, (keep, remove) in TARGET["targets"].items():
            base = self.spec("Q1", item)
            self.assertEqual(self.spec("T1", item),
                             dict(base, variant="T1", prompt=keep+"。"+base["prompt"]))
            self.assertEqual(self.spec("T2", item),
                             dict(base, variant="T2", prompt=keep+"，"+remove+"。"+base["prompt"]))
        paths = {location(i, v) for i in TARGET["targets"] for v in ("T1", "T2")}
        self.assertEqual(len(paths), 8)
        self.assertEqual({p for p in paths if not p.is_relative_to(DEST)}, {OUT / "072/target"})

    def test_geometry_is_a_single_insertion(self):
        from target_qwen21 import TARGET, DEST, location

        for item in ("079", "008"):
            control = self.spec("T2", item)
            cue = TARGET["geometry"]["instruction"]
            expected = control["prompt"].removesuffix(CONFIG["prompt"]) + cue + CONFIG["prompt"]
            self.assertEqual(self.spec("T3", item), dict(control, variant="T3", prompt=expected))
            self.assertFalse(location(item, "T3").is_relative_to(DEST))
        with self.assertRaises(ValueError):
            self.spec("T3", "043")

    def test_label_reference(self):
        args = SimpleNamespace(item="008", variant="D1", offload=False, plate=None,
                               box=[0, 0, 64, 32], detail=self.plate)
        row = dict(image_sha256="test", crop="[0,0,64,32]")
        spec = specification(args, self.image, row)
        self.assertEqual(spec, dict(self.spec("T2", "008"), variant="D1", detail_box=args.box,
                                    detail_sha256=digest(args.detail)))
        Image.new("RGB", self.image.size, "red").save(self.plate)
        with self.assertRaises(ValueError):
            specification(args, self.image, row)

    def test_no_silent_reuse(self):
        spec = self.spec("Q1")
        for name in ("raw_canvas.png", "raw.png"):
            self.image.save(self.out / name)
        record = dict(spec, status="ok", steps=40, output_size=[64, 32],
                      output_sha256=digest(self.plate), canvas_sha256=digest(self.plate))
        path = self.out / "record.json"
        path.write_text(json.dumps(record))
        self.assertEqual(validate(self.out, spec), record)
        for key, value in (("seed", 13), ("prompt", ""), ("revision", "other"), ("steps", 39),
                           ("status", "failed"), ("status", "running"), ("plate_sha256", "extra"),
                           ("image_sha256", ""), ("output_size", [32, 32]), ("config", {})):
            with self.subTest(key=key), self.assertRaises(ValueError):
                path.write_text(json.dumps({**record, key: value}))
                validate(self.out, spec)
        path.write_text(json.dumps(record))
        (self.out / "raw.png").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            validate(self.out, spec)
