"""Check re-cut strip reuse against a direct encoder, including phase changes."""
import random
import unittest

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from bench_real import chunk_raw, encode_reused, repeat_windows, repeated_rows, select_layout


class RecutTest(unittest.TestCase):
    def check_layout(self, raw, src, dst):
        source = chunk_raw(raw, 8, "1", src)
        flags = [i > 0 and block == source[i-1] for i, block in enumerate(source)]
        strips = chunk_raw(raw, 8, "1", dst, flags if src == dst else ())
        actual = []

        def compress(data, rows):
            actual.append(data)
            return data

        result, calls, comparisons = encode_reused(strips, repeat_windows(flags, src, dst), compress)
        expected = [raw[i:i+dst] for i in range(0, len(raw), dst)]
        self.assertEqual(result, expected)
        self.assertEqual(calls, len(actual))
        self.assertEqual(calls, 1 + sum(a != b for a, b in zip(expected, expected[1:])))
        return calls, comparisons

    def test_repeated_rows(self):
        self.assertEqual(repeated_rows([]), 0)
        self.assertEqual(repeated_rows(chunk_raw(b"ABABCDABABABA", 8, "1", 2)), 6)

    def test_layout_threshold(self):
        for height, gain, expected in [(100, 4, 10), (100, 5, 1), (101, 5, 10),
                                       (101, 6, 1), (19, 0, 10), (19, 1, 1)]:
            with self.subTest(height=height, gain=gain):
                raw = b"X" * (gain + 1) + bytes(range(height - gain - 1))
                def recut(rows):
                    return chunk_raw(raw, 8, "1", rows)
                self.assertEqual(select_layout(recut, height, 10, 1), (expected, recut(expected)))

    def test_layout_gain_is_relative_to_base(self):
        raw = bytes(100)
        def recut(rows):
            return chunk_raw(raw, 8, "1", rows)
        # 96 repeated rows vs 95, even though both layouts repeat extensively.
        self.assertEqual(select_layout(recut, 100, 5, 4), (5, recut(5)))
        self.assertEqual(select_layout(recut, 100, 5, 5), (5, recut(5)))

    def test_sheets(self):
        # Five comparisons span the period. Strip 678 straddles the source
        # tail at row 75205 and requires one independent comparison.
        self.assertEqual(self.check_layout(bytes(75307), 445, 111), (2, 6))
        self.assertEqual(self.check_layout(bytes(75307), 333, 333), (2, 0))

    def test_phase_and_short_tail(self):
        for dst, calls in [(1, 4), (2, 4), (4, 1)]:
            self.assertEqual(self.check_layout(b"AABBAABB", 1, dst)[0], calls)
        for src in range(2, 18):
            raw = b"X"*src + (b"A"*(src-1) + b"B")*25 + b"A"*(10*src+1)
            for dst in range(1, 3*src+1):
                self.check_layout(raw, src, dst)

    def test_multiple_runs(self):
        rng = random.Random(103)
        for _ in range(500):
            src = rng.randrange(1, 40)
            raw = b"".join(rng.randbytes(src) * rng.randrange(1, 16) for _ in range(5))
            self.check_layout(raw + b"Z"*rng.randrange(src), src, rng.randrange(1, 80))


if __name__ == "__main__":
    unittest.main()
