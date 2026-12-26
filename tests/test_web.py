"""Check standalone presentation generation without the private media, Gradio or GPU."""
from pathlib import Path
import json
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from web import build


class PresentationTests(unittest.TestCase):
    def setUp(self):
        tasks = json.loads((ROOT / "configs/qwen21-delivery-tasks.json").read_text(encoding="utf8"))
        observations = json.loads((ROOT / "docs/runs/qwen21-delivery-review.json").read_text(encoding="utf8"))
        scenes = json.loads((ROOT / "configs/qwen21-delivery.json").read_text(encoding="utf8"))["scenes"]
        products = [task for task in tasks["tasks"] if task["scene"] == "kitchen"]
        self.data = dict(products=products, observations=observations, scenes=scenes)

    def test_render_standalone_without_course_dependency(self):
        page = build.render_gallery(self.data)
        self.assertIn('id="triptych"', page)
        self.assertNotIn('data-tab="course"', page)
        self.assertNotIn('@@', page)
        self.assertIn("results.csv", page)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            build.put(path / "index.html", page)
            self.assertEqual(self.data, build.delivery_data(path))

    def test_full_navigation_and_escaping(self):
        text = "</script><script>alert(0)</script>"
        self.data["products"][0]["prompt"] = text
        page = build.render_gallery(self.data, "../")
        self.assertNotIn(text, page)
        self.assertIn('data-tab="gallery" aria-current="page"', page)
        self.assertIn('../ProductGuard课程/00-课程目录.html', page)
        self.assertIn('../交付演示-v1/看图复盘.html', page)
        self.assertIn('type="range"', page)

    def test_main_references_frozen_inputs(self):
        page = build.home(self.data)
        self.assertIn("115-原生换景.png", page)
        self.assertIn("ProductGuard-90秒演示.mp4", page)
        self.assertIn("T2-before.png", page)
        self.assertIn("T2-after.png", page)
        self.assertNotIn("@@", page)

    def test_never_publish_in_place(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for dest in [root, root/"a", root/"a"/"demo", root/"b"]:
                with self.subTest(dest=dest), self.assertRaises(ValueError):
                    build.build(root/"a", root/"b", dest)
