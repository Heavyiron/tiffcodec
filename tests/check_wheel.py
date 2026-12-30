"""Run with python -I after installing the Windows wheel."""
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import tiffcodec as tc


class InstalledWheel(unittest.TestCase):
    def test_strip_pipeline(self):
        raw = b"\x80\x40" * 5 + b"\x20"
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "in.tif"
            for codec in ("lzw", "deflate", "g4"):
                tc.write_tiff(src, raw, 7, 11, rows_per_strip=2, compression=codec)
                ct = tc.read_compressed_tiff(src)
                blocks = list(tc.iter_packed_strips(ct))
                self.assertEqual([x.same for x in blocks], [False] + [True]*4 + [False])
                self.assertEqual(tc.ink_pixels(blocks, 7), 11)
                self.assertEqual(tc.ink_pixels(blocks, 7, 1), 66)
                scaled = list(tc.scale_rows(blocks, 7, 2, 3))
                self.assertEqual(b"".join(x.data for x in scaled),
                                 bytes(raw[j*3//2] for j in range(8)))
                filtered = tc.map_neighbors(blocks, 7, 1, lambda a, b, c: b)
                self.assertEqual([x.same for x in filtered],
                                 [False, False, True, True, False, False])
                for target in ("lzw", "g4", "deflate"):
                    payloads = list(tc.iter_transcoded_strips(ct, target))
                    self.assertIs(payloads[0], payloads[1])
                    self.assertEqual(payloads, list(tc.encode_blocks(blocks, 7, target)))
                    dest = Path(tmp) / "out.tif"
                    with dest.open("wb") as stream:
                        tc.transcode_tiff(ct, stream, target, dpi=600)
                    decoded = tc.read_compressed_tiff(dest)
                    self.assertEqual(decoded.photometric, ct.photometric)
                    self.assertEqual(b"".join(x.data for x in tc.iter_packed_strips(decoded)), raw)
                ct.strip_offsets[1] = len(ct.filedata)
                with self.assertRaises(ValueError):
                    list(tc.iter_transcoded_strips(ct, "g4"))

    def test_short_lzw_strip_is_an_error(self):
        for pixels in (b"\x80\x01", bytes(65536)):
            encoded = tc.lzw_compress(pixels)
            rows = len(pixels) + 1
            with self.assertRaises(RuntimeError):
                tc.lzw_decompress_one_strip(encoded, 0, len(encoded), 8, rows)
            with self.assertRaises(RuntimeError):
                tc.lzw_decompress_strips(encoded, [0], [len(encoded)], rows, 8, rows)

    def test_g4_fill_order_2(self):
        # Reverse bits in each compressed byte, leaving the IFD untouched.
        reverse = bytes(int(f"{n:08b}"[::-1], 2) for n in range(256))
        box = (8, 3, 24, 14)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "lsb.tif"
            for rows in (16, 5):
                with self.subTest(rows=rows):
                    # The repeated pattern silently decoded as other pixels in 1.0.0.
                    raw = b"\x01" * 64 if rows == 16 else bytes(range(64))
                    cropped = b"".join(raw[y*4+1:y*4+3] for y in range(3, 14))
                    tc.write_tiff(str(path), raw, 32, 16, compression="g4",
                                  rows_per_strip=rows, extratags=[(266, "H", 1, 2)])
                    tags = {tag: vals for tag, _, _, vals in tc.list_tags(path)}
                    self.assertEqual(len(tags[273]), (16 + rows - 1) // rows)
                    data = bytearray(path.read_bytes())
                    for off, size in zip(tags[273], tags[279]):
                        data[off:off+size] = data[off:off+size].translate(reverse)
                    path.write_bytes(data)
                    if importlib.util.find_spec("PIL"):
                        from PIL import Image
                        with Image.open(path) as image:
                            # Pillow represents white as 1, tiffcodec as 0.
                            self.assertEqual(image.tobytes(), bytes(b ^ 255 for b in raw))
                    with patch.object(tc.tiffcodec, "g4_decompress_strips",
                                      side_effect=AssertionError("unexpected batch decode")):
                        self.assertEqual(tc.read_1bit_tiff(path), (raw + b"\0", 32, 16))
                        self.assertEqual(tc.read_1bit_tiff(path, box), (cropped + b"\0", 16, 11))
                        ct = tc.read_compressed_tiff(path)
                        self.assertEqual(tc.decode_compressed(ct), raw + b"\0")
                        self.assertEqual(tc.decode_compressed_crop(ct, box), (cropped + b"\0", 16, 11))
                    with self.assertRaisesRegex(ValueError, "FillOrder=2"):
                        tc.CompressedTiffSource(str(path))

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
