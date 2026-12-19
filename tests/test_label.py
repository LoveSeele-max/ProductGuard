import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from productguard.compositing.label import AlignmentError, locate, restore


class LabelTests(unittest.TestCase):
    def setUp(self):
        self.patch = Image.new("RGB", (128, 128), "#dddde4")
        draw = ImageDraw.Draw(self.patch)
        for y, text in [(32, "ROUND"), (54, "LABEL"), (77, "01234")]:
            draw.text((29, y), text, fill="black", font_size=18)
        self.image = Image.new("RGBA", (512, 320), (30, 42, 77, 243))
        self.image.paste(self.patch.resize((192, 192)), (250, 75))

    def test_translation_scale_and_support(self):
        self.image.putalpha(245)
        ImageDraw.Draw(self.image).rectangle((339, 161, 351, 170), fill="white")
        before = np.array(self.image)
        fixed, mask, match = restore(self.patch, self.image)
        np.testing.assert_allclose(match.box, (250, 75, 442, 267), atol=3)
        np.testing.assert_array_equal(before, np.asarray(self.image))
        np.testing.assert_array_equal(before[..., 3], np.asarray(fixed)[..., 3])
        outside = np.asarray(mask) == 0
        np.testing.assert_array_equal(before[outside], np.asarray(fixed)[outside])
        self.assertFalse(np.array_equal(before, np.asarray(fixed)))

    def test_reject_duplicate(self):
        self.image.paste(self.patch.resize((192, 192)), (18, 75))
        with self.assertRaises(AlignmentError):
            locate(self.patch, self.image)

    def test_reject_blank(self):
        with self.assertRaises(AlignmentError):
            locate(self.patch, Image.new("RGB", self.image.size, "gray"))
        with self.assertRaises(AlignmentError):
            locate(Image.new("RGB", (128, 128), "white"), self.image)

    def test_reject_non_square(self):
        with self.assertRaises(AlignmentError):
            locate(self.patch.crop((0, 0, 128, 86)), self.image)
