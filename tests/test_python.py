"""Integration checks for the Python wrapper and TIFF helpers."""
from pathlib import Path
import sys
import tempfile
import unittest
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import tiffcodec as tc
from tiff_container import write_tiff
from tiff_reader import read_1bit_tiff


class TestBindings(unittest.TestCase):
    width, height = 257, 521
    row = bytes(range(32)) + b"\x80"
    raw = row * height

    def test_deflate_levels(self):
        for level in range(11):
            with self.subTest(level=level):
                self.assertEqual(zlib.decompress(tc.deflate_compress(self.raw, level)), self.raw)
        self.assertEqual(tc.deflate_compress(self.raw), tc.deflate_compress(self.raw, 9))

    def test_archive_strips(self):
        with tc.deflate_compress_strips(self.raw, self.width, self.height, 64, 10, 2) as result:
            decoded = b"".join(zlib.decompress(result.data[o:o+n])
                               for o, n in zip(result.offsets, result.counts))
            self.assertEqual(decoded, self.raw)

    def test_tiff(self):
        with tempfile.TemporaryDirectory() as tmp:
            for codec in ("g4", "lzw", "deflate"):
                with self.subTest(codec=codec):
                    path = str(Path(tmp) / (codec + ".tif"))
                    write_tiff(path, self.raw, self.width, self.height,
                               compression=codec, rows_per_strip=64, workers=2)
                    data, w, h = read_1bit_tiff(path)
                    self.assertEqual((w, h), (self.width, self.height))
                    # The bit operations need a zero guard byte after the image.
                    self.assertEqual(bytes(data), self.raw + b"\x00")


if __name__ == "__main__":
    unittest.main()
