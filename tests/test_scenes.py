import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
from run_scenes import jobs, request, CFG, TARGET, DEV
from productguard.compositing.label import restore, AlignmentError


class SceneTests(unittest.TestCase):
    def test_pairing(self):
        tasks = list(jobs())
        self.assertEqual(len(tasks), len(set(tasks)))
        self.assertEqual(tasks[:4], [("studio", k) for k in DEV["studio_ids"]])
        self.assertEqual(set(tasks[4:]), {(s, k) for s in ("studio", "bath") for k in ("008", "030")})
        for key in ("008", "030"):
            first, second = (request(s, key) for s in ("studio", "bath"))
            self.assertEqual(first.seed, second.seed)
            self.assertEqual(first.prompt.removesuffix(CFG["scenes"]["studio"]),
                             second.prompt.removesuffix(CFG["scenes"]["bath"]))

    def test_target_prefix(self):
        for key in ("079", "043", "008"):
            self.assertEqual(request("studio", key).prompt,
                             "，".join(TARGET["targets"][key])+"。"+CFG["scenes"]["studio"])


class RectTests(unittest.TestCase):
    def setUp(self):
        self.label = Image.new("RGB", (96, 160), "white")
        draw = ImageDraw.Draw(self.label)
        for i, line in enumerate(["STUDIO", "LIME", "008-21", "SUN", "32ML"]):
            draw.text((9, 8+29*i), line, fill="#282535", font_size=18)
        self.canvas = Image.new("RGBA", (512, 384), "#382412")
        self.mark = self.label.resize((144, 240))
        self.canvas.paste(self.mark, (268, 50))

    def test_rectangle_moves_and_grows(self):
        ImageDraw.Draw(self.canvas).rectangle((286, 82, 294, 88), fill="black")
        self.canvas.putalpha(236)
        out, mask, fit = restore(self.label, self.canvas, shape="rectangle")
        np.testing.assert_allclose(fit.box, (268, 50, 412, 290), atol=2)
        changed = (np.asarray(out) != np.asarray(self.canvas)).any(axis=2)
        self.assertTrue(changed.any())
        self.assertFalse(changed[np.asarray(mask) == 0].any())
        self.assertEqual(out.getchannel("A").getextrema(), (236,236))

    def test_duplicates_and_empty(self):
        self.canvas.paste(self.mark, (28,50))
        for frame in (self.canvas, Image.new("RGB", self.canvas.size)):
            with self.assertRaises(AlignmentError):
                restore(self.label, frame, shape="rectangle")
