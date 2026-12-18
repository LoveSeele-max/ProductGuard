import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import label

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from productguard.geometry import regions
from productguard.sampling.sdxl import spatial
from productguard.sampling.structure import ThinInjection, protected


class StructureTests(unittest.TestCase):
    def test_thin_bridge_preserves_hole_and_background(self):
        p=np.zeros((160,320),bool)
        p[16:144,12:105]=True
        p[16:144,213:305]=True
        p[40:93,35:80]=False
        p[80:84,90:230]=True
        r=regions(p)
        thin,k=protected(p,r,16,32,24)
        self.assertTrue(thin[81,152])
        self.assertTrue(k[80:84,90:230].all())
        self.assertFalse(k[~p].any())
        self.assertTrue(k[r.core].all())
        self.assertEqual(label(k,np.ones((3,3)))[1],1)

    def test_all_thin_and_empty_residual(self):
        p=np.zeros((64,64),bool)
        p[12:52,20:23]=True
        t,k=protected(p,regions(p),16,32,24)
        np.testing.assert_array_equal(t,p)
        np.testing.assert_array_equal(k,p)
        r=regions(p)
        t,k=protected(p,r,16,150,24)
        self.assertFalse(t.any())
        np.testing.assert_array_equal(k,r.core)

    def test_boost_only_cells_overlapping_thin(self):
        a=np.full((32,48),0.2,np.float32)
        thin=np.zeros_like(a,dtype=bool)
        thin[9,21]=True
        z=torch.zeros((1,4,4,6))
        w=ThinInjection(a,0.35,thin,0.5).latent_weight(z)
        expected=spatial(a,z)
        expected[0,0,1,2]=0.5
        torch.testing.assert_close(w,expected,atol=0,rtol=0)
        self.assertEqual(float(w.max()),0.5)
