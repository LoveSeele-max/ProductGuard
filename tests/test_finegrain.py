"""Integration checks on the extracted local dataset. No network or GPU required."""
import csv
import hashlib
import unittest
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

W = Path(__file__).resolve().parents[2] / "productguard-workspace"
D = W / "datasets/finegrain-17c618f8"


def rows(name):
    with (W / "manifests" / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


class FinegrainTests(unittest.TestCase):
    def test_extraction(self):
        audit = rows("finegrain_audit.csv")
        raw = pq.read_table(D / "test-00000-of-00001.parquet")
        self.assertEqual(len(audit), 120)
        self.assertEqual(raw.num_rows, 120)
        for i, (item, source) in enumerate(zip(audit, raw.to_pylist())):
            self.assertEqual(int(item["row_idx"]), i)
            for key in ("image", "mask"):
                self.assertEqual((W/item[key]).read_bytes(), source[key]["bytes"], (i,key))
            with Image.open(W/item["mask"]) as m:
                self.assertEqual(m.size,(int(item["width"]),int(item["height"])))
                self.assertEqual({v for _,v in m.getcolors()}, {0,255})
        self.assertEqual(len(set(r["rgb_sha256"] for r in audit)),103)

    def test_review(self):
        review = rows("review.csv")
        self.assertEqual(Counter(x["decision"] for x in review),{"skip":96,"dev":8,"holdout":16})
        self.assertEqual(set(int(x["row_idx"]) for x in review),set(range(120)))
        self.assertTrue(all(x["reason"] for x in review))
        samples = rows("samples.csv")
        self.assertEqual({(x["row_idx"],x["split"]) for x in samples},
                         {(x["row_idx"],x["decision"]) for x in review if x["decision"]!="skip"})
        images = set()
        for row in samples:
            with Image.open(W/row["image"]) as im:
                digest = hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()
                self.assertEqual(row["rgb_sha256"],digest)
                images.add(digest)
                self.assertGreaterEqual(min(im.size),1024)
            self.assertGreater(int(row["margin_px"]),0)
            self.assertEqual(int(row["components_1024"]),1)
        self.assertEqual(len(images),24)
        for key, n, expected in (("trial",4,"dev"),("auto_mask",6,"holdout")):
            self.assertEqual([r["split"] for r in samples if r[key]=="1"],[expected]*n)
