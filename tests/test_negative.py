import sys
from pathlib import Path
import unittest
import json

import numpy as np
import torch

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/"src"))
from productguard.sampling.negative_space import geometry, background_weight, navy_plate
from productguard.sampling.sdxl import spatial

cfg=json.loads((root/"configs/negative-space.json").read_text())


class NegativeTests(unittest.TestCase):
    def test_holes_and_openings(self):
        p=np.zeros((256,256),bool)
        p[42:200,30:220]=True
        p[60:170,50:140]=False
        p[80:92,170:220]=False
        gap,outer=geometry(p,cfg)
        self.assertTrue(gap[120,90])
        self.assertTrue(gap[86,182])
        self.assertFalse((gap&p).any())
        self.assertFalse((outer[gap|p]>0).any())
        self.assertFalse(outer[200:].any())
        self.assertGreater(outer[39,120],0)
        self.assertEqual(outer[0,120],0)

    def test_joint_weights_and_plate(self):
        p=np.zeros((1024,704),bool)
        p[130:827,70:522]=True
        p[222:640,200:402]=False
        plate=navy_plate(p)
        self.assertEqual(plate.shape,(1024,704,3))
        np.testing.assert_array_equal(plate,navy_plate(p))
        g,o=geometry(p,cfg)
        z=torch.zeros((1,4,128,88))
        gap,outer=spatial(g,z),spatial(o,z)
        fg=spatial(p,z)*0.5
        for t in [0,0.5,1]:
            w=background_weight(fg,gap,outer,t,cfg)
            self.assertFalse((w+fg>1).any())
            self.assertFalse((w<0).any())
            self.assertTrue((w[fg==0.5]==0).all())
            self.assertGreater(w[0,0,50,35],0)
        self.assertTrue((w[gap==0]==0).all())
