"""Run with python -I after installing the Windows wheel."""
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest

import tiffcodec as tc


class InstalledWheel(unittest.TestCase):
    def test_native(self):
        package = Path(tc.__file__).parent
        for variant in ("v2", "v3"):
            self.assertTrue((package / f"tiffcodec_{variant}.dll").is_file())
        use_v3 = os.environ.get("TIFFCODEC_CPU") != "v2" and tc.tiffcodec._has_avx2()
        name = "tiffcodec_v3.dll" if use_v3 else "tiffcodec_v2.dll"
        self.assertEqual(Path(tc.tiffcodec._lib._name), package / name)

    def test_strips(self):
        w, h = 257, 521
        raw = (b"\x80" + bytes(31) + b"\x80") * h
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "sheet.tif")
            for codec in ("g4", "lzw", "deflate"):
                with self.subTest(codec=codec):
                    tc.write_tiff(path, raw, w, h, compression=codec, rows_per_strip=64)
                    packed, width, height = tc.read_1bit_tiff(path)
                    self.assertEqual((width, height, packed[:-1]), (w, h, raw))
                    self.assertEqual(tc.find_bbox(packed, w, h), (0, 0, w, h))
                    src = tc.CompressedTiffSource(path)
                    rows = 0
                    try:
                        stride = src.row_bytes
                        for top, count, buf in src.iter_batches(budget_bytes=64 * stride):
                            self.assertEqual(top, rows)
                            self.assertLessEqual(count, 64)
                            rows += count
                            self.assertEqual(buf[:count*stride], raw[top*stride:rows*stride])
                        self.assertEqual(rows, h)
                    finally:
                        src.close()

    def test_streaming(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "band.tif")
            mark = dict(x=0, y=2, w=8, h=3, packed=b"\xff" * 3)
            tc.render_sheet_streaming(path, [mark], 8, 8, rows_per_strip=3, workers=1)
            packed, w, h = tc.read_1bit_tiff(path)
            self.assertEqual(tc.find_bbox(packed, w, h), (0, 2, 8, 5))

    @unittest.skipUnless(importlib.util.find_spec("PIL"), "optional Pillow")
    def test_preview(self):
        image = tc.expand_region(tc.new_canvas(16, 16), 16, 16, 0, 0, 16, 16, 8, 8)
        self.assertEqual(image.size, (8, 8))


if __name__ == "__main__":
    unittest.main()
