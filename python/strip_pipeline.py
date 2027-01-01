"""Streaming packed rows. 'same' always refers to the previous emitted block."""
import ctypes
from typing import NamedTuple
from .tiffcodec import _reader_blocks, _encode_pixels


class Strip(NamedTuple):
    data: bytes
    rows: int
    same: bool


def iter_packed_strips(ct, *, rows_per_strip=None):
    """Own a snapshot on a miss, so retained neighbor rows remain valid."""
    previous = None
    stride = (ct.width + 7) // 8
    for ptr, n, same in _reader_blocks(ct, rows_per_strip):
        if not same:
            previous = ctypes.string_at(ptr, n * stride)
        yield Strip(previous, n, same)


def ink_pixels(blocks, width, photometric=0):
    """Count black pixels, excluding padding. Both TIFF polarities supported."""
    if photometric not in (0, 1):
        raise ValueError("Invalid photometric")
    stride = (width + 7) // 8
    pad = (1 << (-width % 8)) - 1
    total = 0
    for data, n, same in blocks:
        if not same:
            count = int.from_bytes(data, "little").bit_count()
            if pad:
                count -= sum((x & pad).bit_count() for x in data[stride-1::stride])
            if photometric:
                count = n * width - count
        total += count
    return total


def scale_rows(blocks, width, numerator, denominator):
    """Vertical nearest neighbor. Output row j samples floor(j * den / num)."""
    if numerator <= 0 or denominator <= 0:
        raise ValueError("Scale must be positive")
    stride = (width + 7) // 8
    y = 0
    first = 0
    previous = None
    for data, n, same in blocks:
        end = ((y + n) * numerator + denominator - 1) // denominator
        reuse = same and (n * numerator) % denominator == 0
        if end > first:
            if not reuse:
                def row(j):
                    start = (j * denominator // numerator - y) * stride
                    return data[start:start+stride]
                previous = b"".join(map(row, range(first, end)))
            yield Strip(previous, end - first, reuse)
        first, y = end, y + n


def map_neighbors(blocks, width, radius, transform):
    """Pure translation-invariant transform(above, core, below) -> packed bytes.
    Missing edge rows are omitted. No absolute coordinates or mutable state.
    Radius must fit within one regular strip. Short last strips are allowed.
    """
    if radius < 0:
        raise ValueError("Negative radius")
    stride = (width + 7) // 8
    size = stride * radius
    it = iter(blocks)
    left, cur = None, next(it, None)
    previous = None
    while cur is not None:
        right = next(it, None)
        if right is not None and cur.rows < radius:
            raise ValueError("Radius exceeds a regular strip")
        reuse = bool(left and left.same and cur.same and right and right.same)
        if not reuse:
            above = left.data[-size:] if left and size else b""
            below = right.data[:size] if right else b""
            previous = transform(above, cur.data, below)
            if not isinstance(previous, bytes) or len(previous) != stride * cur.rows:
                raise ValueError("Expected immutable output with unchanged dimensions")
        yield Strip(previous, cur.rows, reuse)
        left, cur = cur, right


def encode_blocks(blocks, width, codec, level=9):
    """Consume Strip objects from this module. No raw compares on repeat."""
    if codec not in ("lzw", "g4", "deflate") or not 0 <= level <= 10:
        raise ValueError("Bad codec or level")
    previous = None
    old_rows = 0
    old_data = None
    for data, n, same in blocks:
        if not isinstance(data, bytes) or not 0 < width <= 0x7ffffff8 or not 0 < n <= 0x7fffffff or len(data) != n * ((width + 7) // 8):
            raise ValueError("Bad packed strip")
        if not (same and data is old_data and n == old_rows):
            previous = _encode_pixels(data, width, n, codec, level)
        old_rows, old_data = n, data
        yield previous
