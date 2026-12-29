"""Run against an isolated build: python test_checked_codec.py /path/to/libtiffcodec.so."""
import ctypes as c
import random
import sys
import unittest
import zlib
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

lib = c.CDLL(sys.argv.pop(1))
byte_ptr = c.POINTER(c.c_uint8)
uint_ptr = c.POINTER(c.c_uint32)
size = c.c_size_t
integer = c.c_int
lib.tc_decompress_one_strip_checked.argtypes = [integer, byte_ptr, size, c.c_uint32, c.c_uint32,
    integer, integer, byte_ptr, size, byte_ptr, size]
lib.tc_decompress_strips_checked.argtypes = [integer, byte_ptr, size, uint_ptr, size, uint_ptr, size,
    integer, integer, integer, byte_ptr, size, integer, c.POINTER(integer)]
lib.tc_expand_region_checked.argtypes = [byte_ptr, size, integer, integer, integer, integer, integer,
    integer, byte_ptr, size, size, integer, integer, integer, integer, integer, integer, integer, integer]
lib.tc_decompress_strip_preview_checked.argtypes = [integer, byte_ptr, size, integer, integer,
    byte_ptr, size, c.POINTER(integer)]
lib.tc_lzw_decompress_ex.argtypes = [byte_ptr, size, byte_ptr, size, integer]
lib.tc_lzw_decompress_ex.restype = c.c_int64
lib.tc_deflate_decompress_ex.argtypes = [byte_ptr, size, byte_ptr, size]
lib.tc_deflate_decompress_ex.restype = c.c_int64
lib.tc_deflate_compress.argtypes = [byte_ptr, size, integer, c.POINTER(byte_ptr), c.POINTER(size)]
lib.tc_lzw_compress.argtypes = [byte_ptr, size, c.POINTER(byte_ptr), c.POINTER(size)]
lib.tc_g4_compress.argtypes = [byte_ptr, integer, integer, c.POINTER(byte_ptr), c.POINTER(size)]
lib.tc_g4_decompress_one_strip.argtypes = [byte_ptr, size, c.c_uint32, c.c_uint32,
    integer, integer, byte_ptr]
lib.tc_set_num_threads.argtypes = [integer]
lib.tc_set_num_threads.restype = None
lib.tc_free.argtypes = [c.c_void_p]
lib.tc_free.restype = None
lib.tc_blit_or_rotate.argtypes = [byte_ptr, integer, integer, byte_ptr, integer, integer, integer, integer, integer]
lib.tc_blit_or_rotate.restype = None


def buf(data):
    return (c.c_uint8 * len(data)).from_buffer_copy(data)


def lzw(data):
    result, count = byte_ptr(), size()
    assert lib.tc_lzw_compress(buf(data), len(data), c.byref(result), c.byref(count)) == 0
    try:
        return c.string_at(result, count.value)
    finally:
        lib.tc_free(result)


class CheckedCodec(unittest.TestCase):
    def test_wide_orthogonal_blit_matches_scalar_reference_with_bit_offset(self):
        rng = random.Random(97)
        w, h = 515, 389
        stride = (w + 7) // 8
        pixels = rng.randbytes(stride * h)
        src = buf(pixels + b'\0')
        dw, dh, dx, dy = h + 11, w - 7, 3, -4
        ds = (dw + 7) // 8
        original = rng.randbytes(ds * dh) + b'\0'
        for angle in (90, 270):
            with self.subTest(angle=angle):
                expected = bytearray(original)
                out = buf(original)
                for y in range(h):
                    for x in range(w):
                        if not pixels[y * stride + x // 8] & (128 >> (x % 8)):
                            continue
                        u, v = (h - 1 - y, x) if angle == 90 else (y, w - 1 - x)
                        u, v = u + dx, v + dy
                        if 0 <= u < dw and 0 <= v < dh:
                            expected[v * ds + u // 8] |= 128 >> (u % 8)
                lib.tc_blit_or_rotate(out, dw, dh, src, w, h, dx, dy, angle)
                self.assertEqual(bytes(expected), bytes(out))

    def test_concurrent_first_deflate_calls(self):
        data = b'\xab\xbc\xcd\xde' * 1024
        compressor = zlib.compressobj(strategy=zlib.Z_FIXED)
        encoded = compressor.compress(data) + compressor.flush()
        ready = Barrier(8)

        def decode(_):
            ready.wait()
            return self.direct_decode(8, encoded, len(data))

        with ThreadPoolExecutor(max_workers=8) as pool:
            self.assertEqual([(len(data), data)] * 8, list(pool.map(decode, range(8))))

    def test_lzw_compressor_empty_and_dictionary_resets(self):
        self.assertEqual(bytes.fromhex('80 40 40'), lzw(b''))
        pixels = random.Random(73).randbytes(32768)
        for length in (1, 254, 255, 766, 1790, 3837, len(pixels)):
            with self.subTest(length=length):
                data = pixels[:length]
                self.assertEqual((length, data), self.direct_decode(5, lzw(data), length + 1))

    def test_lzw_uniform_width_and_clear_boundaries(self):
        for codes in (254, 766, 1790, 3836):
            boundary = codes * (codes + 1) // 2
            for delta in (-1, 0, 1):
                with self.subTest(codes=codes, delta=delta):
                    count = boundary + delta
                    pixels = b'\x93' * count
                    self.assertEqual((count, pixels), self.direct_decode(5, lzw(pixels), count))

    def test_lzw_full_dictionary_followed_by_clear(self):
        # Code 4095 completes the table. The next CLEAR starts a new segment.
        parts = [f'{256:09b}', f'{65:09b}']
        width = 9
        for code in range(258, 4096):
            parts.append(f'{code:0{width}b}')
            if width < 12 and code + 1 == (1 << width) - 1:
                width += 1
        parts.extend((f'{256:012b}', f'{66:09b}', f'{257:09b}'))
        bits = ''.join(parts)
        bits += '0' * (-len(bits) % 8)
        encoded = int(bits, 2).to_bytes(len(bits) // 8, 'big')
        expected = b'A' * (3839 * 3840 // 2) + b'B'
        count, data = self.direct_decode(5, encoded, len(expected))
        self.assertEqual(count, len(expected))
        self.assertEqual(data, expected)

    def test_g4_single_strip(self):
        pixels = b'\x81\x18\xff\0'
        result, count = byte_ptr(), size()
        self.assertEqual(0, lib.tc_g4_compress(buf(pixels), 8, len(pixels), c.byref(result), c.byref(count)))
        try:
            encoded = c.string_at(result, count.value)
        finally:
            lib.tc_free(result)
        data = buf(b'prefix' + encoded + b'suffix')
        offset, rows = 6, len(pixels)
        out = buf(b'\x99' * (rows + 1))
        for off, cnt, cap in ((len(data) + 1, 0, rows), (offset, len(data), rows),
                              (offset, len(encoded), rows - 1)):
            out = buf(b'\x99' * (rows + 1))
            self.assertEqual(-1, lib.tc_decompress_one_strip_checked(4, data, len(data), off, cnt,
                8, rows, out, cap, None, 0))
            self.assertEqual((b'\0' * rows if cap == rows else b'\x99' * rows) + b'\x99', bytes(out))
        self.assertEqual(-1, lib.tc_g4_decompress_one_strip(data, len(data), offset, len(data), 8, rows, out))
        self.assertEqual(b'\0' * rows + b'\x99', bytes(out))
        self.assertEqual(-1, lib.tc_g4_decompress_one_strip(data, len(data), offset, 0, 8, rows, out))
        self.assertEqual(b'\0' * rows + b'\x99', bytes(out))
        self.assertEqual(0, lib.tc_decompress_one_strip_checked(4, data, len(data), offset, len(encoded),
            8, rows, out, rows, None, 0))
        self.assertEqual(pixels + b'\x99', bytes(out))
        self.assertEqual(0, lib.tc_g4_decompress_one_strip(data, len(data), offset, len(encoded), 8, rows, out))

    def test_g4_dense_rows_cross_word_boundaries(self):
        rng = random.Random(184)
        for width in (127, 128, 129, 191, 192, 193, 255, 256, 257, 4097):
            with self.subTest(width=width):
                stride = (width + 7) // 8
                rows = [b'\xaa' * stride, b'\x55' * stride, rng.randbytes(stride),
                        bytes(stride), b'\xff' * stride, rng.randbytes(stride)]
                raw = bytearray(b''.join(rows))
                expected = bytearray(raw)
                if width % 8:
                    mask = (255 << (8 - width % 8)) & 255
                    for j in range(stride - 1, len(raw), stride):
                        expected[j] &= mask
                result, count = byte_ptr(), size()
                self.assertEqual(0, lib.tc_g4_compress(buf(raw), width, len(rows), c.byref(result), c.byref(count)))
                try:
                    encoded = c.string_at(result, count.value)
                finally:
                    lib.tc_free(result)
                self.assertEqual((0, len(rows), bytes(expected)), self.preview(4, encoded, len(rows), width))

    def test_g4_small_and_dense_strip_batches(self):
        rng = random.Random(873)
        for width, rows in ((8, 4), (4096, 32)):
            row_bytes = width // 8
            raw = rng.randbytes(row_bytes * rows)
            result, count = byte_ptr(), size()
            self.assertEqual(0, lib.tc_g4_compress(buf(raw), width, rows, c.byref(result), c.byref(count)))
            try:
                encoded = c.string_at(result, count.value)
            finally:
                lib.tc_free(result)
            data = buf(encoded)
            offsets = (c.c_uint32 * 4)(0, 0, 0, 0)
            counts = (c.c_uint32 * 4)(*[len(encoded)] * 4)
            out = buf(b'\x99' * (len(raw) * 4 + 1))
            failed = integer()
            try:
                for threads in (1, 4):
                    lib.tc_set_num_threads(threads)
                    offsets[1] = 0
                    self.assertEqual(0, lib.tc_decompress_strips_checked(4, data, len(data), offsets, 4,
                        counts, 4, rows, width, rows * 4, out, len(out) - 1, 1, c.byref(failed)))
                    self.assertEqual(-1, failed.value)
                    self.assertEqual(raw * 4 + b'\x99', bytes(out))
                    offsets[1] = len(data)
                    self.assertEqual(-1, lib.tc_decompress_strips_checked(4, data, len(data), offsets, 4,
                        counts, 4, rows, width, rows * 4, out, len(out) - 1, 1, c.byref(failed)))
                    self.assertEqual(1, failed.value)
                    self.assertEqual(raw + bytes(len(raw)) + raw * 2 + b'\x99', bytes(out))
            finally:
                lib.tc_set_num_threads(1)

    def test_lzw_strip_retries_late_change(self):
        pixels = random.Random(73).randbytes(1000)
        width, next_code = 9, 258
        parts = [f'{256:09b}']
        for i, value in enumerate(pixels):
            parts.append(f'{value:0{width}b}')
            if i:
                next_code += 1
                if next_code == 1 << width:
                    width += 1
        parts.append(f'{257:0{width}b}')
        bits = ''.join(parts)
        bits += '0' * (-len(bits) % 8)
        stream = int(bits, 2).to_bytes(len(bits) // 8, 'big')
        self.assertEqual((0, pixels), self.decode(5, stream, len(pixels)))

    def test_rip_eoi_after_code_width_transition(self):
        pixels = bytes(range(254))
        codes = [256, *pixels, 257]
        bits = ''.join(f'{code:09b}' for code in codes)
        encoded = int(bits, 2).to_bytes(len(bits) // 8, 'big')
        self.assertEqual((0, pixels), self.decode(5, encoded, len(pixels)))
        self.assertEqual((0, len(pixels), pixels), self.preview(5, encoded, len(pixels)))
        self.assertEqual((-1, pixels + b'\0'), self.decode(5, encoded, len(pixels) + 1))
        self.assertEqual((0, pixels), self.decode(5, encoded[:-1], len(pixels)))
        self.assertEqual((0, len(pixels), pixels), self.preview(5, encoded[:-1], len(pixels)))

    def decode(self, codec, encoded, expected):
        out = buf(b'\x99' * expected)
        rc = lib.tc_decompress_one_strip_checked(codec, buf(encoded), len(encoded), 0, len(encoded),
                                                8, expected, out, expected, None, 0)
        return rc, bytes(out)

    def preview(self, codec, encoded, rows, width=8):
        out = buf(b'\x99' * (rows * ((width + 7) // 8)))
        decoded_rows = integer()
        rc = lib.tc_decompress_strip_preview_checked(codec, buf(encoded), len(encoded), width,
            rows, out, len(out), c.byref(decoded_rows))
        return rc, decoded_rows.value, bytes(out)

    def direct_decode(self, codec, encoded, cap):
        out = buf(b'\x99' * (cap + 1))
        if codec == 5:
            count = lib.tc_lzw_decompress_ex(buf(encoded), len(encoded), out, cap, 1)
        else:
            count = lib.tc_deflate_decompress_ex(buf(encoded), len(encoded), out, cap)
        self.assertEqual(0x99, out[cap])
        return count, bytes(out)[:max(0, count)]

    def test_complete_short_and_bounded_strips(self):
        rng = random.Random(1)
        for data in (b'\xaa\x11' * 300, rng.randbytes(4096), b'\x80'):
            for compression, encode in ((5, lzw), (8, zlib.compress),
                                         (8, lambda d: zlib.compress(d, wbits=-15)),
                                         (32946, lambda d: zlib.compress(d, level=0))):
                encoded = encode(data)
                with self.subTest(size=len(data), codec=compression):
                    self.assertEqual((0, data), self.decode(compression, encoded, len(data)))
                    status = -1 if compression == 5 else 0
                    self.assertEqual((status, data + b'\0'), self.decode(compression, encoded, len(data) + 1))
                    self.assertEqual((len(data), data), self.direct_decode(compression, encoded, len(data) + 1))
                    if len(data) > 1:
                        self.assertEqual((0, data[:-1]), self.decode(compression, encoded, len(data) - 1))
                        self.assertEqual((len(data) - 1, data[:-1]),
                                         self.direct_decode(compression, encoded, len(data) - 1))

    def test_lzw_growing_dictionary_runs_with_bounded_output(self):
        pixels = b'\x13' * 40000 + b'ABABABA' * 512 + bytes(65536)
        stream = lzw(pixels)
        for n in (15, 16, 17, 31, 32, 33, 255, 256, 257):
            # A repeated byte emits strings of length 1, 2, ..., n.
            end = n * (n + 1) // 2
            for cap in (end - 1, end, end + 1, end + 15, end + 16):
                with self.subTest(cap=cap):
                    self.assertEqual((cap, pixels[:cap]), self.direct_decode(5, stream, cap))
        self.assertEqual((0, pixels), self.decode(5, stream, len(pixels)))

    def test_deflate_long_runs_and_overlapping_matches(self):
        rng = random.Random(58)
        patterns = [rng.randbytes(d) * 13 for d in (15, 16, 17, 31, 32, 33, 64, 257)]
        pixels = b'\x91' * 70000 + b''.join(patterns) + b'\0' * 43000 + b'\xff' * 20000
        for wbits in (15, -15):
            stream = zlib.compress(pixels, wbits=wbits)
            for cap in (288, 320, 4127, 4128, 4386, 32767, 32768, 32769, 70001, len(pixels)):
                with self.subTest(wbits=wbits, cap=cap):
                    self.assertEqual((cap, pixels[:cap]), self.direct_decode(8, stream, cap))
            self.assertEqual((0, pixels), self.decode(8, stream, len(pixels)))

    def test_deflate_l9_sparse_repeated_rows(self):
        # Two marks separated by a long blank run hide the row distance
        # in the hash chain. Allow some variation in the Huffman tables.
        row = bytes(1000) + b'\x08' + bytes(258 * 9 + 16) + b'\x40' + bytes(350)
        for tail in (0, 257, 258, 259):
            data = row * 255 + row[:tail]
            result, count = byte_ptr(), size()
            with self.subTest(tail=tail):
                self.assertEqual(0, lib.tc_deflate_compress(buf(data), len(data), 9,
                    c.byref(result), c.byref(count)))
                try:
                    stream = c.string_at(result, count.value)
                    self.assertEqual(data, zlib.decompress(stream))
                    self.assertLess(len(stream), 1800)
                finally:
                    lib.tc_free(result)

    def test_deflate_l10_run_transitions(self):
        rng = random.Random(1010)
        for value in (0, 255):
            fill = bytes([value])
            other = bytes([255 - value])
            # Repeated row fragments with different starts and identical tails.
            rows = b''.join(fill * n + b'\x08' + other * (n + 1) + rng.randbytes(5)
                            for n in (1, 2, 3, 4, 5, 257, 258, 259, 516, 3957))
            for delta in (-3, -1, 0, 1, 3):
                data = fill * (131072 + delta) + rows * 14 + other * 259
                result, count = byte_ptr(), size()
                with self.subTest(value=value, delta=delta):
                    self.assertEqual(0, lib.tc_deflate_compress(buf(data), len(data), 10,
                        c.byref(result), c.byref(count)))
                    try:
                        stream = c.string_at(result, count.value)
                        self.assertEqual(data, zlib.decompress(stream))
                        self.assertEqual((len(data), data), self.direct_decode(8, stream, len(data)))
                    finally:
                        lib.tc_free(result)

    def test_preview_preserves_whole_rows(self):
        data = b'\x81\x18\x80'
        for compression, encode in ((5, lzw), (8, zlib.compress)):
            encoded = encode(data)
            self.assertEqual((1, 1, data[:2] + b'\0\0'), self.preview(compression, encoded, 2, 16))

    def test_deflate_ignores_adler_on_decode_but_writes_it_on_encode(self):
        for length in (255, 256, 257, 5552, 65521, 131073, 1048576):
            for value in (0, 255):
                for tail in (b'', b'\x17\x52'):
                    data = bytes([value]) * length + tail
                    encoded = zlib.compress(data)
                    with self.subTest(length=length, value=value, tail=tail):
                        self.assertEqual((0, data), self.decode(8, encoded, len(data)))
                        bad_checksum = encoded[:-1] + bytes([encoded[-1] ^ 1])
                        expected = len(data) + 1
                        self.assertEqual((0, data + b'\0'), self.decode(8, bad_checksum, expected))
                        self.assertEqual((len(data), data), self.direct_decode(8, bad_checksum, expected))
                        self.assertEqual((0, len(data), data), self.preview(8, encoded[:-1], len(data)))
                        result, count = byte_ptr(), size()
                        self.assertEqual(0, lib.tc_deflate_compress(buf(data), len(data), 1,
                            c.byref(result), c.byref(count)))
                        try:
                            self.assertEqual(data, zlib.decompress(c.string_at(result, count.value)))
                        finally:
                            lib.tc_free(result)

    def test_strip_capacity_and_required_count(self):
        encoded = zlib.compress(b'\x81\x18')
        offsets = (c.c_uint32 * 2)(0, 0)
        counts = (c.c_uint32 * 2)(len(encoded), len(encoded))
        out = buf(b'\x99' * 4)
        failed = integer()
        for count_len, cap, first_failed, expected in ((1, 4, 1, b'\0' * 4), (2, 3, 0, b'\x99' * 4)):
            out = buf(b'\x99' * 4)
            self.assertEqual(-1, lib.tc_decompress_strips_checked(8, buf(encoded), len(encoded), offsets, 2,
                counts, count_len, 2, 8, 4, out, cap, 0, c.byref(failed)))
            self.assertEqual(expected, bytes(out))
            self.assertEqual(first_failed, failed.value)
        self.assertEqual(0, lib.tc_decompress_strips_checked(8, buf(encoded), len(encoded), offsets, 2,
            counts, 1, -1, 8, 2, out, 4, 0, c.byref(failed)))
        self.assertEqual(b'\x81\x18\x99\x99', bytes(out))
        self.assertEqual(0, lib.tc_decompress_strips_checked(8, buf(encoded), len(encoded), offsets, 2,
            counts, 2, 2, 8, 4, out, 4, 0, c.byref(failed)))
        self.assertEqual(b'\x81\x18' * 2, bytes(out))
        offsets[1] = len(encoded)
        self.assertEqual(-1, lib.tc_decompress_strips_checked(8, buf(encoded), len(encoded), offsets, 2,
            counts, 2, 2, 8, 4, out, 4, 0, c.byref(failed)))
        self.assertEqual(1, failed.value)
        self.assertEqual(b'\x81\x18\0\0', bytes(out))

    def test_short_strip_status_in_batch(self):
        data = b'\x81\x18'
        for compression, encode in ((5, lzw), (8, zlib.compress)):
            encoded = encode(data)
            offsets = (c.c_uint32 * 2)(0, 0)
            counts = (c.c_uint32 * 2)(len(encoded), len(encoded))
            out = buf(b'\x99' * 6)
            failed = integer()
            self.assertEqual(-1 if compression == 5 else 0, lib.tc_decompress_strips_checked(compression, buf(encoded), len(encoded),
                offsets, 2, counts, 2, 3, 8, 6, out, len(out), 1, c.byref(failed)))
            self.assertEqual(0 if compression == 5 else -1, failed.value)
            self.assertEqual((data + b'\0') * 2, bytes(out))

    def test_expansion_stride_offset_and_guard(self):
        packed = buf(b'\x80\0')
        out = buf(b'\x99' * 11)
        def expand(packed_cap, offset, stride):
            return lib.tc_expand_region_checked(packed, packed_cap, 2, 1, 0, 0, 2, 1,
                out, len(out), offset, 2, 2, stride, 1, 0, 0, 0, 0)
        self.assertEqual(-1, expand(2, 0, 5))
        self.assertEqual(-1, expand(1, 0, 6))
        self.assertEqual(-1, expand(2, size(-1).value, 6))
        out = buf(b'\x99' * 14)
        self.assertEqual(0, expand(2, 1, 7))
        self.assertEqual(b'\x99\0\0\0\xff\xff\xff\x99\0\0\0\xff\xff\xff', bytes(out))

    def test_color_expansion_identity_x(self):
        rng = random.Random(77)
        for sx in range(8):
            for width in (1, 7, 8, 9, 15, 16, 17, 65):
                src_w = sx + width
                row_bytes = (src_w + 7) // 8
                data = rng.randbytes(2 * row_bytes)
                packed = buf(data + b'\xff')
                for mode in (1, 2):
                    with self.subTest(sx=sx, width=width, mode=mode):
                        rgb = b'\x12\x34\x56'
                        black, white = (rgb, b'\xff' * 3) if mode == 1 else (rgb + b'\xff', rgb + b'\0')
                        rows = [b''.join(black if data[y * row_bytes + (x >> 3)] & (128 >> (x & 7)) else white
                                         for x in range(sx, src_w)) for y in range(2)]
                        stride = len(rows[0]) + 3
                        out = buf(b'\x99' * (1 + 32 * stride))
                        self.assertEqual(0, lib.tc_expand_region_checked(packed, len(packed), src_w, 2,
                            sx, 0, width, 2, out, len(out), 1, width, 32, stride, mode, *rgb, 0))
                        expected = b'\x99' + (rows[0] + b'\x99' * 3) * 24 + (rows[1] + b'\x99' * 3) * 8
                        self.assertEqual(expected, bytes(out))

    def test_non_square_rotation(self):
        src = buf(b'\x80\x40\0')
        for angle, width, height, expected in ((90, 2, 3, b'\x40\x80\0'),
                                               (180, 3, 2, b'\x40\x20'),
                                               (270, 2, 3, b'\0\x40\x80')):
            out = buf(b'\0' * (height + 1))
            lib.tc_blit_or_rotate(out, width, height, src, 3, 2, 0, 0, angle)
            self.assertEqual(expected, bytes(out)[:height])


if __name__ == '__main__':
    unittest.main()
