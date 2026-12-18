import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from diffusers.image_processor import VaeImageProcessor
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from productguard.geometry import canvas, regions, composite


class GeometryTests(unittest.TestCase):
    def test_portrait_landscape_hole_and_polarity(self):
        for w,h in [(141,96),(96,141),(128,128)]:
            m = np.zeros((h,w),np.uint8)
            m[8:-8,8:-8] = 255
            m[35:60,35:60] = 0
            im = Image.fromarray(np.repeat(m[...,None],3,axis=2))
            c = canvas(im,Image.fromarray(m),max(w,h))
            self.assertEqual(tuple(s%16 for s in c.fg.shape),(0,0))
            np.testing.assert_array_equal(c.crop(c.rgb),im)
            np.testing.assert_array_equal(c.crop(c.fg),m==255)
            self.assertEqual(c.fg.sum(),(m==255).sum())
            for scale,channels in ((8,4),(16,16)):
                proc = VaeImageProcessor(vae_scale_factor=scale,vae_latent_channels=channels,
                    do_normalize=False,do_binarize=True,do_convert_grayscale=True)
                out = proc.preprocess(Image.fromarray((~c.fg).astype('uint8')*255),
                                      height=c.fg.shape[0],width=c.fg.shape[1])
                np.testing.assert_array_equal(out.numpy()[0,0],~c.fg)

    def test_thin_bridge_and_recovery(self):
        p=np.zeros((144,240),bool)
        p[12:130,10:82]=True
        p[12:130,156:230]=True
        p[70:73,75:170]=True
        r=regions(p)
        self.assertTrue(r.core[71,120])
        self.assertTrue(np.all(r.weight[~r.band]==0))
        self.assertTrue((r.weight>0).any())
        self.assertTrue(np.all((r.alpha>=0)&(r.alpha<=1)))
        self.assertTrue(np.array_equal(r.core|r.band,p))
        rgb=np.full((*p.shape,3),230,np.uint8)
        b=composite(rgb,np.zeros_like(rgb),r)
        self.assertTrue(np.array_equal(b[r.core],rgb[r.core]))
        self.assertTrue((b[~p]==0).all())
        self.assertTrue((b[r.band]>0).all())

    def test_invalid(self):
        for value in (0,128,255):
            with self.assertRaises(ValueError):
                canvas(Image.new('RGB',(20,20)),Image.new('L',(20,20),value))
        with self.assertRaises(ValueError):
            canvas(Image.new('RGB',(20,20)),Image.new('L',(21,20)))
