import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from productguard.compositing.print_detail import recover_print, AlignmentError


class InkTests(unittest.TestCase):
    def setUp(self):
        self.src = Image.new("RGB", (240, 160), "#f0f0ed")
        self.mask = Image.new("L", self.src.size, 255)
        self.panel = [(32, 36), (195, 36), (195, 116), (32, 116)]
        draw = ImageDraw.Draw(self.src)
        draw.text((48, 54), "MINT 129", font_size=22, fill="black")
        draw.text((48, 83), "Vitamin C 15 ml", font_size=17, fill="black")

    def test_locality_and_tint(self):
        edited = Image.new("RGBA", self.src.size, (148, 170, 205, 137))
        draw = ImageDraw.Draw(edited)
        draw.text((50, 53), "MINT 128", font_size=22, fill="black")
        draw.text((50, 82), "Vitamin C 15 ml", font_size=17, fill="black")
        edited.putalpha(137)
        fixed, mask, fit = recover_print(self.src, edited, self.mask, self.panel)
        self.assertEqual(fit.shift, (2, -1))
        self.assertGreater(fit.pixels, 100)
        changed = (np.asarray(fixed) != np.asarray(edited)).any(-1)
        self.assertTrue(changed.any())
        self.assertFalse(changed[np.asarray(mask) == 0].any())
        self.assertEqual(fixed.getchannel("A").getextrema(), (137, 137))
        self.assertLessEqual(fixed.getchannel("R").getextrema()[1], 148)

    def test_reject_empty_missing_and_shifted(self):
        blank = Image.new("RGB", self.src.size, "white")
        displaced = blank.copy()
        displaced.paste(self.src, (10, 1))
        absent = Image.new("L", self.src.size)
        for src, edited, matte in [(blank, self.src, self.mask), (self.src, blank, self.mask),
                                   (self.src, displaced, self.mask), (self.src, self.src, absent)]:
            with self.assertRaises(AlignmentError):
                recover_print(src, edited, matte, self.panel)


if __name__ == "__main__":
    unittest.main()
