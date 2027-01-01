"""
Minimal but complete single-image TIFF container writer for 1bpp data,
compressed with either G4 (CCITT T.6), LZW or Deflate via tiffcodec's own codecs.
Supports resolution tags and splits tall images into multiple strips.
"""

import struct
import os
from concurrent.futures import ThreadPoolExecutor
if __package__:
    from . import tiffcodec
else:
    import tiffcodec

_COMPRESSION_TAG = {"g4": 4, "lzw": 5, "deflate": 8}


def _map_bounded(function, values, workers):
    """Map in input order while keeping at most one batch of work in flight."""
    if workers <= 1:
        for value in values:
            yield function(value)
        return

    with ThreadPoolExecutor(max_workers=workers) as executor:
        for first in range(0, len(values), workers):
            yield from executor.map(function, values[first:first + workers])


def _compress_strip(compression, chunk, width, h):
    if compression == "g4":
        return tiffcodec.g4_compress(chunk, width, h)
    elif compression == "lzw":
        return tiffcodec.lzw_compress(chunk)
    elif compression.lower() == "deflate":
        return tiffcodec.deflate_compress(chunk, level=9)
    raise ValueError("compression must be 'g4', 'lzw', or 'deflate'")


def _write_ifd(f, ifd_offset_pos, width, height, compression,
                strip_offsets, strip_byte_counts, rows_per_strip,
                dpi, photometric, extratags=None):
    n_strips = len(strip_offsets)

    def write_array(fmt, values):
        off = f.tell()
        for v in values:
            f.write(struct.pack(fmt, v))
        return off

    strip_offsets_off = strip_counts_off = None
    if n_strips > 1:
        strip_offsets_off = write_array("<I", strip_offsets)
        strip_counts_off = write_array("<I", strip_byte_counts)

    if dpi is None:
        xres, yres = 300, 300
    elif isinstance(dpi, (tuple, list)):
        xres, yres = dpi
    else:
        xres = yres = dpi
    res_off = f.tell()
    f.write(struct.pack("<II", int(xres), 1))
    f.write(struct.pack("<II", int(yres), 1))

    tags = [
        (256, 4, 1, width),
        (257, 4, 1, height),
        (258, 3, 1, 1),
        (259, 3, 1, _COMPRESSION_TAG[compression.lower()]),
        (262, 3, 1, photometric),
        (273, 4, n_strips, strip_offsets[0] if n_strips == 1 else strip_offsets_off),
        (277, 3, 1, 1),
        (278, 4, 1, rows_per_strip),
        (279, 4, n_strips, strip_byte_counts[0] if n_strips == 1 else strip_counts_off),
        (282, 5, 1, res_off),
        (283, 5, 1, res_off + 8),
        (296, 3, 1, 2),
    ]

    extra_data = []
    if extratags:
        _type = {'B': 1, 's': 2, 'H': 3, 'I': 4}
        _fmt  = {1: "<B", 2: "<B", 3: "<H", 4: "<I"}
        for et in extratags:
            tag_id, tc, count, value = et[0], et[1], et[2], et[3]
            typ = _type[tc]
            if typ == 2:  # ASCII
                raw = value.encode('ascii') if isinstance(value, str) else bytes(value)
                if not raw.endswith(b'\0'):
                    raw += b'\0'
                if not count:
                    count = len(raw)
            else:
                if isinstance(value, bytes):
                    raw = value
                elif isinstance(value, (list, tuple)):
                    raw = b''.join(struct.pack(_fmt[typ], v) for v in value)
                else:
                    raw = struct.pack(_fmt[typ], value)

            if len(raw) > 4 and len(raw) % 2 != 0:
                raw += b'\0'
            
            if len(raw) <= 4:
                inline = struct.unpack("<I", raw.ljust(4, b'\0'))[0]
                tags.append((tag_id, typ, count, inline))
            else:
                tags.append((tag_id, typ, count, 0))
                extra_data.append((tag_id, typ, count, raw))

    tags.sort(key=lambda t: t[0])
    # Out-of-line values are appended to the file in this list's order, while the IFD entry loop
    # below assigns their offsets while iterating the tag-id-sorted `tags`. Sort here as well so
    # both orders always match; previously unsorted extratags with more than one out-of-line
    # value produced offsets pointing at the wrong data.
    extra_data.sort(key=lambda e: e[0])

    if f.tell() % 2 != 0:
        f.write(b'\0')

    ifd_offset = f.tell()
    ifd_size = 2 + len(tags) * 12 + 4
    data_offset = ifd_offset + ifd_size

    f.write(struct.pack("<H", len(tags)))
    for tag_id, typ, count, value in tags:
        is_extra = False
        for ext in extra_data:
            if ext[0] == tag_id:
                f.write(struct.pack("<HHII", tag_id, typ, count, data_offset))
                data_offset += len(ext[3])
                is_extra = True
                break
        if not is_extra:
            f.write(struct.pack("<HHII", tag_id, typ, count, value))
            
    f.write(struct.pack("<I", 0))

    for et in extra_data:
        f.write(et[3])

    end = f.tell()
    f.seek(ifd_offset_pos)
    f.write(struct.pack("<I", ifd_offset))
    f.seek(end)

def write_tiff(path, packed_bits, width, height, compression="g4",
                dpi=None, miniswhite=True, rows_per_strip=None, workers=None,
                extratags=None):
    """
    packed_bits: 1bpp buffer already in memory, MSB-first, bit==1 => BLACK,
                 stride == ceil(width/8) bytes/row.
    """
    if width <= 0 or height <= 0 or len(packed_bits) < ((width + 7) // 8) * height:
        raise ValueError("invalid dimensions or insufficient packed data")
    if rows_per_strip is not None and rows_per_strip <= 0:
        raise ValueError("rows_per_strip must be positive")
    compression = compression.lower()
    row_bytes = tiffcodec.row_bytes(width)
    if workers is None:
        workers = os.cpu_count() or 1
    workers = max(1, int(workers))
    if rows_per_strip is None:
        if compression == "g4":
            rows_per_strip = tiffcodec.g4_suggest_rows_per_strip(width, height, workers)
        else:
            rows_per_strip = max(1, min(height, (4 * 1024 * 1024) // max(1, row_bytes)))

    chunk_ranges = []
    y = 0
    while y < height:
        h = min(rows_per_strip, height - y)
        chunk_ranges.append((y, h))
        y += h

    def compress_one(yh):
        y, h = yh
        chunk = bytes(packed_bits[y * row_bytes:(y + h) * row_bytes])
        return _compress_strip(compression, chunk, width, h)

    with open(path, "wb") as f:
        f.write(b"II")
        f.write(struct.pack("<H", 42))
        ifd_offset_pos = f.tell()
        f.write(struct.pack("<I", 0))

        strip_offsets, strip_byte_counts = [], []
        if compression == "g4":
            with tiffcodec.g4_compress_strips(packed_bits, width, height,
                                              rows_per_strip, workers) as res:
                base = f.tell()
                f.write(res.data)
                strip_offsets = [base + o for o in res.offsets]
                strip_byte_counts = list(res.counts)
                
        elif compression.lower() == "deflate":
            with tiffcodec.deflate_compress_strips(packed_bits, width, height,
                                                   rows_per_strip, level=9, threads=workers) as res:
                base = f.tell()
                f.write(res.data)
                strip_offsets = [base + o for o in res.offsets]
                strip_byte_counts = list(res.counts)
                
        else:
            for comp in _map_bounded(compress_one, chunk_ranges, workers):
                strip_offsets.append(f.tell())
                strip_byte_counts.append(len(comp))
                f.write(comp)

        photometric = 0 if miniswhite else 1

        _write_ifd(f, ifd_offset_pos, width, height, compression,
                   strip_offsets, strip_byte_counts, rows_per_strip, dpi, 
                   photometric, extratags=extratags)

    return path

# Backwards-compatible aliases (previous message used these names).
def write_g4_tiff(path, packed_bits, width, height, **kw):
    return write_tiff(path, packed_bits, width, height, compression="g4", **kw)

def transcode_tiff(ct, output, compression, *, dpi, level=9, rows_per_strip=None):
    """Write one classic TIFF to a new seekable binary stream. Metadata is
    limited to dimensions, polarity, strip layout, compression and supplied DPI.
    """
    if output.tell() != 0 or ct.photometric not in (0, 1):
        raise ValueError("Expected new stream and bilevel photometric")
    codec = compression.lower()
    target = tiffcodec._output_rows(ct, rows_per_strip)
    offsets, counts = [], []
    output.write(b"II\x2a\x00\x00\x00\x00\x00")
    for payload in tiffcodec.iter_transcoded_strips(ct, codec, level, rows_per_strip=target):
        offsets.append(output.tell())
        counts.append(len(payload))
        if offsets[-1] + counts[-1] + 8 * len(offsets) + 256 >= 2**32:
            raise OverflowError("Output exceeds classic TIFF limits")
        output.write(payload)
        if len(payload) & 1:
            output.write(b"\x00")
    _write_ifd(output, 4, ct.width, ct.height, codec, offsets, counts,
               target, dpi, ct.photometric)
    output.seek(0, os.SEEK_END)
