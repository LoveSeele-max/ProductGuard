import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
import torch
from diffusers import EulerDiscreteScheduler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from productguard.sampling.sdxl import EdgeInjection, coefficients, mix, spatial


def scheduler():
    s = EulerDiscreteScheduler(timestep_spacing="leading", steps_offset=1,
                               beta_start=0.00085,beta_end=0.012,beta_schedule="scaled_linear")
    s.set_timesteps(20)
    s.set_begin_index(1)
    return s


class TestSDXL(unittest.TestCase):
    def test_reverse(self):
        s = scheduler()
        a = coefficients(s,"early",0.35)
        b = coefficients(s,"late",0.35)
        self.assertEqual(len(a),19)
        self.assertEqual(float(a[-1]),0)
        self.assertTrue(torch.equal(a,b.flip(0)))
        self.assertAlmostEqual(a.double().sum().item(),b.double().sum().item())
        self.assertGreater(a[0],a[-1])

    def test_width_and_zero(self):
        z=torch.ones(1,4,128,88,dtype=torch.float16)
        p=torch.zeros(1024,704)
        p[2:6,4:8]=0.5
        w=spatial(p,z)
        self.assertEqual(w.shape,(1,1,128,88))
        self.assertEqual(float(w.sum()),0.125)
        self.assertTrue(torch.equal(mix(z,2*z,0*w),z))
        out=mix(z,2*z,w)
        self.assertEqual(int((out!=z).sum()),4)
        with self.assertRaises(ValueError):
            spatial(p.T,z)

    def test_euler_steps(self):
        for mode in ("early","late","zero"):
            s = scheduler()
            z0 = torch.full((1,4,8,8),0.25)
            eps = torch.full_like(z0,0.75)
            pipe = SimpleNamespace(scheduler=s,start={"reference":z0,"noise":eps})
            z = s.add_noise(z0,eps,s.timesteps[1:2])
            pixels = torch.zeros(64,64)
            pixels[11:20,15:22]=0.5
            cb = EdgeInjection(pixels,mode)
            for i,t in enumerate(s.timesteps[1:]):
                s.scale_model_input(z,t)
                z=s.step(torch.zeros_like(z),t,z).prev_sample
                pre=z.clone()
                z=cb(pipe,i,t,dict(latents=z))["latents"]
                target=z0+eps*s.sigmas[i+2]
                torch.testing.assert_close(z,mix(pre,target,cb.spatial*cb.schedule[i]))
                if mode=="zero":
                    self.assertTrue(torch.equal(pre,z))
            cb.validate()
            self.assertTrue(torch.equal(cb.snapshots["19_ref"],z0))
            self.assertEqual(cb.trace[0]["index"],2)
            self.assertIsNone(cb.trace[-1]["next_t"])
            self.assertEqual(cb.trace[-1]["sigma_after"],0)
