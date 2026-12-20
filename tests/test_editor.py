from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "src"), str(root / "app")]
import gpu_job
from productguard.editor import instruction, label_box, padded, prepare_image


class PhotoTests(unittest.TestCase):
    def test_crop(self):
        for wh in [(697,1024), (1024,641), (1024,1024)]:
            im = Image.new("RGB", wh, "orange")
            im.putpixel((0,0), (12,34,56))
            canvas, crop = padded(im)
            self.assertEqual(canvas.width % 32 + canvas.height % 32, 0)
            self.assertEqual(canvas.crop(crop).tobytes(), im.tobytes())

    def test_orientation_alpha_and_bad_input(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "upload.png"
            exif = Image.Exif()
            exif[274] = 6
            Image.new("RGBA", (256,128)).save(p, exif=exif)
            im = prepare_image(p)
            self.assertEqual(im.size, (512,1024))
            self.assertEqual(im.getpixel((0,0)), (255,255,255))
            p.write_bytes(b"broken")
            with self.assertRaises(ValueError):
                prepare_image(p)

    def test_prompt(self):
        self.assertEqual(instruction("蓝椅", "桌子", "暖灰"), "只保留蓝椅，移除桌子。暖灰。")
        self.assertEqual(instruction("", "", "窗光。"), "窗光。")
        with self.assertRaises(ValueError):
            instruction("", "桌子", "暖灰")

    def test_box(self):
        self.assertEqual(label_box((1024,1024),"587,799,436,535","rectangle"), (436,535,587,799))
        self.assertEqual(label_box((300,300),"30，40，110，140","round"), (20,40,120,140))
        for value in ("", "99,0", "0,0,12,81", "9,10,205,166"):
            with self.assertRaises(ValueError):
                label_box((180,180), value, "rectangle")


class GuardTests(unittest.TestCase):
    def test_idle(self):
        metrics = 'vllm:num_requests_running{gpu="0"} 0\nvllm:num_requests_waiting{gpu="0"} 0'
        self.assertTrue(gpu_job.idle(metrics))
        self.assertFalse(gpu_job.idle(metrics[:-1]+"1"))
        self.assertFalse(gpu_job.idle(""))

    def test_no_permission_no_switch(self):
        with patch.dict("os.environ", {"PG_PYTHON":"python"}, clear=True), \
                patch.object(gpu_job, "enough_memory", return_value=False), \
                patch.object(gpu_job, "docker") as docker:
            states = []
            gpu_job.run_job(Path("."), lambda state, msg: states.append(state))
            self.assertEqual(states, ["failed"])
            docker.assert_not_called()

    def test_restore_after_gpu_failure(self):
        metrics = 'vllm:num_requests_running{} 0\nvllm:num_requests_waiting{} 0'
        with tempfile.TemporaryDirectory() as folder, \
                patch.dict("os.environ", {"PG_PYTHON":"python","PG_IDLE_CONTAINER_ID":"abc"}), \
                patch.object(gpu_job, "enough_memory", side_effect=[False,False,True]), \
                patch.object(gpu_job, "docker", return_value="abc true") as docker, \
                patch.object(gpu_job, "read", return_value=metrics), \
                patch.object(gpu_job.subprocess, "run", side_effect=[None,RuntimeError("OOM")]):
            with self.assertRaisesRegex(RuntimeError,"OOM"):
                gpu_job.run_job(Path(folder), lambda *_: None)
            self.assertEqual([c.args[0] for c in docker.call_args_list], ["inspect","stop","start"])
            self.assertTrue((Path(folder)/"restored").exists())
