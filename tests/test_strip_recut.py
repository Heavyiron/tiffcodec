"""Streaming re-cut checks. Run from the checkout with both CPU tiers."""
from pathlib import Path
import random
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import python as tc
from python import tiffcodec as native


class StripRecut(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "in.tif"

    def source(self, raw, width, height, rows, codec, white=True):
        tc.write_tiff(str(self.path), raw, width, height, compression=codec,
                      miniswhite=white, rows_per_strip=rows, workers=1)
        return tc.read_compressed_tiff(str(self.path))

    def check(self, src, raw, dst):
        step = src.row_bytes * dst
        expected = [raw[i:i+step] for i in range(0, len(raw), step)]
        blocks = list(tc.iter_packed_strips(src, rows_per_strip=dst))
        self.assertEqual(len(blocks), len(expected))
        for i, block in enumerate(blocks):
            self.assertEqual(block.data, expected[i])
            self.assertEqual(block.rows * src.row_bytes, len(block.data))
            self.assertEqual(block.same, i > 0 and expected[i] == expected[i-1])
            if block.same:
                self.assertIs(block.data, blocks[i-1].data)

    def test_split_join_phase(self):
        rng = random.Random(445)
        for codec in ('lzw', 'g4', 'deflate'):
            for rows in (1, 2, 5, 6, 9, 17, 33):
                buf = bytes(rows * 2) * 4 + rng.randbytes(2 * rows) * 9
                buf += bytes([0x42, 0x80, 0x81, 0]) * (3 * rows) + bytes(8 * rows + 2)
                raw = bytes(b if i % 2 == 0 else b & 0x80 for i, b in enumerate(buf))
                src = self.source(raw, 9, len(raw)//2, rows, codec)
                for target in (1, 2, 3, 5, 6, 11, 17, 32, 99, 4096):
                    self.check(src, raw, target)

    def test_payload_and_container(self):
        raw = bytes([0, 0, 255, 255]) * 50 + b"X"
        for c1 in ("lzw", "deflate", "g4"):
            for white in (True, False):
                src = self.source(raw, 8, len(raw), 8, c1, white)
                for c2 in ("lzw", "deflate", "g4"):
                    for dst in (4, 7, 17):
                        path = self.path.with_name("out.tif")
                        with path.open("wb") as file:
                            tc.transcode_tiff(src, file, c2, dpi=1200, rows_per_strip=dst)
                        result = tc.read_compressed_tiff(str(path))
                        self.assertEqual(result.photometric, src.photometric)
                        self.assertEqual(result.rows_per_strip, dst)
                        for i, (off, length) in enumerate(zip(result.strip_offsets, result.strip_byte_counts)):
                            chunk = raw[i*dst:(i+1)*dst]
                            self.assertEqual(result.filedata[off:off+length],
                                             native._encode_pixels(chunk, 8, len(chunk), c2, 9))
                        self.assertEqual(b"".join(x.data for x in tc.iter_packed_strips(result)), raw)

    def test_plate_and_invalid_height(self):
        src = self.source(bytes(75307), 8, 75307, 445, "lzw")
        payloads = list(tc.iter_transcoded_strips(src, "deflate", rows_per_strip=111))
        self.assertEqual(len(payloads), 679)
        self.assertEqual(len({id(p) for p in payloads}), 2)
        for invalid in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                list(tc.iter_packed_strips(src, rows_per_strip=invalid))


if __name__ == "__main__":
    unittest.main()
