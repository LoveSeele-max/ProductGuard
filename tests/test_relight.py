"""Control behavior and a synthetic cast shadow. No weights or dataset required."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from productguard.sampling.relight import RelightControl, RelightMixin, detail_residual, update
from productguard.sampling.qwen21 import protect
from productguard.compositing.paper import lift_shadow, polygon_mask


class LatentTests(unittest.TestCase):
    def test_constant_offset_and_exterior_leakage(self):
        # Constant offset inside arbitrary soft masks is not injected, including at their boundary.
        w = torch.tensor([0., 0., .2, 0., 1., .8, .3, .4, 0.]).reshape(1, 9, 1)
        delta = torch.tensor([.5, 1., -2.]).expand(1, 9, 3).clone()
        delta[w.squeeze(-1)==0] = 1000
        self.assertTrue(torch.allclose(detail_residual(delta, w), torch.zeros_like(delta), atol=1e-6))

    def test_impulse_preserved_and_mask_applied(self):
        w = torch.ones(1, 25, 1)
        w[:, 11, :] = 0
        delta = torch.zeros(1, 25, 2)
        delta[:, 12, 0] = 1
        corr = detail_residual(delta, w)
        self.assertAlmostEqual(float(corr[0, 12, 0]), 7/8)
        self.assertEqual(float(corr[0, 11, 0]), 0.)
        self.assertEqual(float(corr[..., 1].abs().sum()), 0.)
        with self.assertRaises(ValueError):
            detail_residual(delta[:, :-1], w[:, :-1])

    def test_same_reference_rule_and_zero_gain(self):
        z = torch.arange(18, dtype=torch.bfloat16).reshape(1, 9, 2)
        ref, noise = z.flip(1), torch.zeros_like(z)
        w = torch.ones(1, 9, 1)
        for mode in ("full", "local"):
            self.assertTrue(torch.equal(update(z, ref, noise, w, .4, .2, mode),
                                        protect(z, ref, noise, w, .4, .2)))
        self.assertIs(update(z, ref, noise, w, .4, 0, "detail"), z)
        self.assertEqual(update(z, ref, noise, w, .4, .2, "detail").dtype, z.dtype)

    def test_forwarding_and_cleanup(self):
        class Stub:
            vae_scale_factor = 16

            def prepare_latents(self, images):
                return torch.ones(1, 64, 64), torch.zeros(1, 64, 64)

            def __call__(self, image, callback_on_step_end, **kw):
                self.seen = image
                self.prepare_latents([torch.ones(1, 4, 1, 128, 128)])
                self.scheduler = SimpleNamespace(step_index=1, sigmas=[1., .5])
                return callback_on_step_end(self, 0, 1., {"latents": torch.zeros(1, 64, 64)})

        class Pipe(RelightMixin, Stub):
            pass

        pipe = Pipe()
        orig = Image.new("RGB", (128, 128))
        matte = Image.new("L", orig.size, 255)
        focus = polygon_mask(orig.size, [[[32, 32], [95, 32], [95, 95], [32, 95]]])
        for mode in ("local", "full", "detail", "none"):
            meta = dict(method="both", rule=mode, flow=dict(gain=.32, window=[0,.1,.8,1]))
            control = RelightControl(orig.copy(), matte, meta, focus)
            trace = {}
            out = pipe.controlled(control, trace, image=orig, output_resolution=128,
                                  callback_on_step_end=lambda *args: {})
            self.assertIs(pipe.seen, control.reference)
            self.assertIsNone(pipe._active)
            if mode == "none":
                self.assertEqual(out, {})
                self.assertEqual(trace["protected_tokens"], 0)
            else:
                self.assertEqual(trace["protected_tokens"], 64 if mode == "full" else 16)
                self.assertEqual(trace["steps"], [[1, .5, .32]])
        with self.assertRaises(ZeroDivisionError):
            pipe.controlled(control, {}, image=orig, output_resolution=128,
                            callback_on_step_end=lambda *args: 1/0)
        self.assertIsNone(pipe._active)


class PaperTests(unittest.TestCase):
    def setUp(self):
        self.ref = Image.new("RGB", (160, 120), (210, 200, 190))
        pen = ImageDraw.Draw(self.ref)
        pen.rectangle((40, 20, 114, 78), (126, 120, 114))
        pen.rectangle((60, 27, 62, 68), (21, 20, 19))
        self.matte = Image.new("L", self.ref.size, 255)
        self.cfg = dict(panel=[[30,10],[130,10],[130,92],[30,92]],swatch=[40,95,75,110],
                        mix=.9, feather=3, max_gain=1.8)

    def test_old_shadow_reduced_and_ink_ratio_kept(self):
        ImageDraw.Draw(self.matte).rectangle((75, 30, 80, 50), fill=0)
        out = lift_shadow(self.ref, self.matte, **self.cfg)
        self.assertEqual(out.getpixel((77, 36)), self.ref.getpixel((77, 36)))
        self.assertEqual(out.getpixel((145, 90)), self.ref.getpixel((145, 90)))
        self.assertGreater(out.getpixel((50, 40))[0], 185)
        self.assertAlmostEqual(out.getpixel((61, 40))[0]/out.getpixel((50, 40))[0], 1/6, delta=.02)

    def test_reject_bad_swatches_and_polygons(self):
        for swatch in ([60, 31, 63, 51], [125, 90, 162, 92], [20, 25, 65, 66]):
            with self.assertRaises(ValueError):
                lift_shadow(self.ref, self.matte, **dict(self.cfg, swatch=swatch))
        with self.assertRaises(ValueError):
            polygon_mask(self.ref.size, [[[3,5],[160,50],[79,10]]])


if __name__ == "__main__":
    unittest.main()
