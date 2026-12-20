"""Transfer protocol integrity, using synthetic inputs only."""
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import run_transfer as tx


class TransferTests(TestCase):
    def test_locked_design(self):
        tx.check_config()
        self.assertEqual(tx.FLOW, {"gain": .32, "window": [.07, .24, .85, 1.]})
        self.assertEqual(tx.RULES, {"simple": "none", "detail": "detail"})
        self.assertEqual(len(tx.CFG["items"])*len(tx.PROMPTS)*len(tx.RULES), 24)

    def test_no_read_on_duplicate_or_held_image(self):
        key = "031"
        row = dict(row_idx="31", rgb_sha256="duplicate",
                   revision="17c618f809f87091e35533e0c4dacda065448d7d")
        with patch.object(tx.Image, "open") as read:
            for other in ["31", "90"]:
                selected = [dict(row_idx=other, split="holdout", rgb_sha256="duplicate")]
                for group in ["dev", "extra"]:
                    with patch.object(tx, "rows", side_effect=[selected, [row]]):
                        with self.assertRaises(ValueError):
                            tx.input_canvas(key, group)
            read.assert_not_called()

    def test_no_change_to_other_arm(self):
        canvas = Image.new("RGB", (64, 64))
        matte = Image.new("L", canvas.size, 255)
        row = dict(rgb_sha256="source", mask_sha256="mask")
        with patch.object(tx, "inputs", return_value=(canvas, row, canvas, matte, matte, [0,0,64,64])):
            jobs = list(tx.jobs())
        for a, b in zip(jobs[::2], jobs[1::2]):
            self.assertEqual(a[:3], b[:3])
            self.assertEqual(a[4].reference.tobytes(), b[4].reference.tobytes())
            self.assertEqual(a[4].meta, dict(b[4].meta, rule="none", arm="simple"))
            self.assertEqual((b[4].meta["arm"], b[4].meta["rule"]), ("detail", "detail"))

    def test_reject_mismatched_noise_or_schedule(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        with patch.object(tx, "OUT", root):
            for key in tx.CFG["items"]:
                for scene in tx.PROMPTS:
                    for arm in tx.RULES:
                        folder = root/key/scene/arm
                        folder.mkdir(parents=True)
                        t = dict(noise_sha256=key, reference_latents_sha256=key, weights_sha256=key,
                                 grid=[1,4096,64], protected_tokens=0, active_tokens=10, steps=[])
                        if arm == "detail":
                            t.update(protected_tokens=5, steps=[
                                [i, 1-i/40, tx.qwen21.strength(1-i/40, tx.FLOW)]
                                for i in range(1,41)])
                        (folder/"record.json").write_text(json.dumps(dict(trace=t)))
            tx.verify()
            target = root/"040"/"navy"/"detail"/"record.json"
            obj = json.loads(target.read_text())
            obj["trace"]["noise_sha256"] = "different"
            target.write_text(json.dumps(obj))
            with self.assertRaises(ValueError):
                tx.verify()
            obj["trace"]["noise_sha256"] = "040"
            obj["trace"]["steps"][2][2] = 0
            target.write_text(json.dumps(obj))
            with self.assertRaises(ValueError):
                tx.verify()
