import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from productguard.sampling.qwen21 import Control, SubjectMixin, compose, protect, strength, weights

CFG = json.loads((ROOT / "configs/qwen21-control.json").read_text())


class FakePipe:
    vae_scale_factor = 16
    image_processor = SimpleNamespace(preprocess=lambda im, **kw: torch.full((1, 4, 128, 128), im.getpixel((0, 0))[0]))

    def prepare_latents(self, images):
        self.vae = images[0].flatten()[0].item()
        return torch.ones((1, 64, 64)), torch.full((1, 64, 64), 4.)

    def __call__(self, image, callback_on_step_end, **kw):
        self.vlm = image.getpixel((0, 0))[0]
        self.prepare_latents([self.image_processor.preprocess(image).unsqueeze(2)])
        self.scheduler = SimpleNamespace(step_index=1, sigmas=[1., .5, 0.])
        return callback_on_step_end(self, 0, 1, {"latents": torch.zeros((1, 64, 64))})


class DemoPipe(SubjectMixin, FakePipe):
    pass


class ControlTests(unittest.TestCase):
    def test_matte_and_packed_order(self):
        fg = Image.new("L", (128, 128))
        ImageDraw.Draw(fg).rectangle((16, 32, 95, 111), fill=255)
        w = weights(fg)
        self.assertEqual(w.shape, (1, 64, 1))
        self.assertEqual(w[0, 4*8+2, 0], 1)
        self.assertEqual(w[0, 1*8+3, 0], 0)
        self.assertTrue(0 < w[0, 2*8+1, 0] < 1)
        ref, matte, box = compose(Image.new("RGB", fg.size, "red"), fg, CFG["layout"])
        self.assertEqual(ref.getpixel((0, 0)), (180,)*3)
        self.assertEqual(ref.getpixel((64, 64)), (255, 0, 0))
        self.assertEqual(list(matte.getbbox()), box)
        with self.assertRaises(ValueError):
            compose(ref, Image.new("L", fg.size), CFG["layout"])

    def test_flow_endpoints_and_locality(self):
        z = torch.tensor([[[1.], [-2.]]], dtype=torch.bfloat16)
        ref, noise = torch.zeros_like(z), torch.full_like(z, 8.)
        w = torch.tensor([[[1.], [0.]]])
        out = protect(z, ref, noise, w, .25, .5)
        self.assertEqual(out.tolist(), [[[1.5], [-2.]]])
        self.assertEqual(out.dtype, z.dtype)
        self.assertIs(protect(z, ref, noise, w, .1, 0), z)
        for sigma in (0, .07, 1):
            self.assertEqual(strength(sigma, CFG["flow"]), 0)
        self.assertAlmostEqual(strength(.5, CFG["flow"]), .32)
        with self.assertRaises(ValueError):
            protect(z, ref, noise, w[:, :1], .1, .5)

    def test_condition_routing_and_reset(self):
        pipe = DemoPipe()
        src = Image.new("RGB", (128, 128), "red")
        ref = Image.new("RGB", src.size, "black")
        seen = []
        for method in ("both", "vae", "flow"):
            cfg = Control(ref, Image.new("L", src.size, 255), dict(method=method, flow=CFG["flow"]))
            trace = {}
            result = pipe.controlled(cfg, trace, image=src, output_resolution=128,
                                     callback_on_step_end=lambda *a: seen.append(a[1]))
            self.assertEqual((pipe.vlm, pipe.vae), (0 if method == "both" else 255, 0))
            self.assertIsNone(pipe._active)
            if method == "flow":
                self.assertAlmostEqual(result["latents"][0, 20, 5].item(), .8, places=6)
                self.assertEqual(trace["steps"], [[1, .5, .32]])
            else:
                self.assertEqual(result, {})
        self.assertEqual(seen, [0]*3)
        with self.assertRaises(ZeroDivisionError):
            pipe.controlled(cfg, {}, image=src, output_resolution=128, callback_on_step_end=lambda *a: 1/0)
        self.assertIsNone(pipe._active)


if __name__ == "__main__":
    unittest.main()
