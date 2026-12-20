"""Synthetic geometry and fail-closed checks. No model weights or sample images."""
from dataclasses import replace
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from productguard.sampling.registration import Pose, action, estimate, warp
from productguard.sampling.alignment import AlignControl, AlignMixin, predict, register

CFG = json.loads((ROOT/"configs/qwen21-alignment.json").read_text())


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.ref = Image.new("RGB", (512, 512), "#c13017")
        d = ImageDraw.Draw(self.ref)
        d.text((102, 204), "EDEN 507", font_size=37, fill="white")
        d.text((115, 254), "paper / 63", font_size=21, fill="white")
        self.mask = Image.new("L", self.ref.size)
        ImageDraw.Draw(self.mask).rectangle((90, 185, 309, 294), fill=255)

    def test_scaled_bright_lettering_displaced(self):
        # Build a known target independently of the affine warp implementation.
        dst = Image.new("RGB", self.ref.size, "#731a09")
        patch = self.ref.crop((90, 185, 310, 295)).resize((198, 99))
        dst.paste(patch, (146, 152))
        pose = estimate(self.ref, dst, self.mask)
        self.assertAlmostEqual(pose.scale, .9, delta=.025)
        self.assertAlmostEqual(pose.dx, 45, delta=2)
        self.assertAlmostEqual(pose.dy, -38.5, delta=2)
        self.assertGreater(pose.score, .7)
        actual = warp(self.mask, self.mask, pose).getbbox()
        np.testing.assert_allclose(actual, [146,152,344,251], atol=3)

    def test_empty_and_duplicate(self):
        blank = Image.new("RGB", self.ref.size, "white")
        self.assertIsNone(estimate(blank, blank, self.mask))
        dst = blank.copy()
        for y in (73, 273):
            dst.paste(self.ref.crop((90,185,310,295)), (92, y))
        match = estimate(self.ref, dst, self.mask)
        self.assertEqual(action(match, match, CFG["limits"]), "ambiguous")

    def test_decisions(self):
        p = Pose(1., 0., 1., .65, .14, .62)
        for other, reason in [(p, "follow"), (None, "missing"), (replace(p, score=.23), "poor_fit"),
                              (replace(p, dx=25), "unstable"), (replace(p, scale=.8), "unstable"),
                              (replace(p, score=.93), "already_close"), (replace(p, peak=.1), "weak"),
                              (replace(p, peak=float("nan")), "invalid")]:
            self.assertEqual(action(p, other, CFG["limits"]), reason)

    def test_unmatched_never_encodes(self):
        ctl = AlignControl(self.ref, self.mask, dict(arm="adaptive", limits=CFG["limits"]),
                           [self.mask], Path("."))
        state = dict(control=ctl, trace=dict(panels=[]), w=torch.ones(1, 1024, 1))
        blank = Image.new("RGB", self.ref.size, "black")
        with patch("productguard.sampling.alignment.encode") as encode:
            self.assertEqual(register(None, state, [blank, blank]), [])
            encode.assert_not_called()
        self.assertFalse(state["trace"]["panels"][0]["applied"])


class FlowTests(unittest.TestCase):
    def test_clean_endpoint(self):
        target, noise = torch.tensor([1., -4.]), torch.tensor([-7., 2.])
        for sigma in [0., .2, .67, 1.]:
            z = torch.lerp(target, noise, sigma)
            torch.testing.assert_close(predict(z, noise-target, sigma), target)
        with self.assertRaises(ValueError):
            predict(target, noise, 1.1)

    def test_hook_lifetime(self):
        class FlowMatchEulerDiscreteScheduler:
            pass

        class FailingPipe(AlignMixin):
            vae_scale_factor = 16
            scheduler = FlowMatchEulerDiscreteScheduler()
            transformer = torch.nn.Identity()

            def __call__(self, **kwargs):
                raise RuntimeError("interrupted")

        pipe = FailingPipe()
        image = Image.new("RGB", (1024,1024))
        ctl = AlignControl(image, image.convert("L"), dict(method="both", arm="late",
                           previews=CFG["previews"]), [], Path("."))
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            pipe.controlled(ctl, {}, image=image, callback_on_step_end=None, true_cfg_scale=1,
                            output_resolution=1024, num_inference_steps=40)
        self.assertIsNone(pipe._active)
        self.assertFalse(pipe.transformer._forward_hooks)


if __name__ == "__main__":
    unittest.main()
