"""
Minimal 1bpp TIFF reader: parses the IFD tags we need and decompresses
strips OR tiles directly into a packed 1bpp buffer using tiffcodec's own
G4, LZW and Deflate codecs. Never touches an 8-bit representation.

Supports:
  - Compression = 1 (none), 4 (G4/T.6), 5 (LZW), 8/32946 (Deflate)
  - Strip-based AND tile-based layouts (scanner/RIP software -- Esko,
    Barco, etc. -- often writes huge separations as tiles rather than
    strips)
  - Little- and big-endian byte order
  - FillOrder 1 (default) and 2 for uncompressed and G4 data
  - Bilevel images only (BitsPerSample==1, SamplesPerPixel==1)

Unknown tags (XMP blocks, vendor-specific metadata, ICC profiles,
etc.) are simply parsed and ignored -- they don't interfere with reading
the pixel data.
"""

import struct
import os
import mmap
import importlib

_tc = None


def _tiffcodec():
    """Lazy import: list_tags()/print_tags() are pure Python and don't need
    the native library at all -- only read_1bit_tiff() (which actually
    decompresses pixel data) does. This lets the diagnostic tools run even
    if libtiffcodec hasn't been built yet for your platform."""
    global _tc
    if _tc is None:
        _tc = importlib.import_module(".tiffcodec", __package__) if __package__ else importlib.import_module("tiffcodec")
    return _tc

TAG_IMAGE_WIDTH = 256
TAG_IMAGE_LENGTH = 257
TAG_BITS_PER_SAMPLE = 258
TAG_COMPRESSION = 259
TAG_PHOTOMETRIC = 262
TAG_FILL_ORDER = 266
TAG_STRIP_OFFSETS = 273
TAG_SAMPLES_PER_PIXEL = 277
TAG_ROWS_PER_STRIP = 278
TAG_STRIP_BYTE_COUNTS = 279
TAG_PREDICTOR = 317
TAG_TILE_WIDTH = 322
TAG_TILE_LENGTH = 323
TAG_TILE_OFFSETS = 324
TAG_TILE_BYTE_COUNTS = 325

TAG_NAMES = {
    256: "ImageWidth", 257: "ImageLength", 258: "BitsPerSample",
    259: "Compression", 262: "PhotometricInterpretation", 266: "FillOrder",
    270: "ImageDescription", 271: "Make", 272: "Model",
    273: "StripOffsets", 277: "SamplesPerPixel", 278: "RowsPerStrip",
    279: "StripByteCounts", 282: "XResolution", 283: "YResolution",
    296: "ResolutionUnit", 305: "Software", 306: "DateTime",
    317: "Predictor", 320: "ColorMap", 322: "TileWidth", 323: "TileLength",
    324: "TileOffsets", 325: "TileByteCounts", 330: "SubIFDs",
    700: "XMP", 33432: "Copyright", 34675: "ICCProfile",
}

_TYPE_SIZES = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8}

_BITREV = bytes(int(f"{b:08b}"[::-1], 2) for b in range(256))


class _MappedFile:
    """Context manager wrapping mmap.mmap so the whole file's bytes are
    never loaded into RAM up front -- the OS pages data in lazily as we
    actually touch it. Critical for large source scans (multi-GB Esko
    separations at 4800 DPI): the old `data = f.read()` approach forced
    the entire file into process memory just to parse a few KB of IFD
    tags plus whichever strips/tiles are actually needed.
    Falls back to a plain in-memory read for zero-byte files (mmap
    requires a non-empty mapping) and transparently supports the same
    slicing/indexing/len() operations used throughout this module."""
    def __init__(self, path):
        self.path = path
        self._f = None
        self._mm = None

    def __enter__(self):
        self._f = open(self.path, "rb")
        size = os.fstat(self._f.fileno()).st_size
        if size == 0:
            self._mm = b""
        else:
            self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        return self._mm

    def __exit__(self, *exc):
        if isinstance(self._mm, mmap.mmap):
            self._mm.close()
        self._f.close()


def _read_ifd(data, offset, endian):
    n = struct.unpack_from(endian + "H", data, offset)[0]
    tags = {}
    pos = offset + 2
    for _ in range(n):
        tag, typ, count = struct.unpack_from(endian + "HHI", data, pos)
        size = _TYPE_SIZES.get(typ, 1) * count
        value_off = pos + 8
        if size <= 4:
            raw = data[value_off:value_off + size]
        else:
            ptr = struct.unpack_from(endian + "I", data, value_off)[0]
            raw = data[ptr:ptr + size]

        if typ == 3:  # SHORT
            vals = list(struct.unpack_from(endian + "H" * count, raw))
        elif typ == 4:  # LONG
            vals = list(struct.unpack_from(endian + "I" * count, raw))
        elif typ in (1, 2, 6, 7):  # BYTE/ASCII/UNDEFINED
            vals = list(raw)
        else:
            vals = list(raw)  # RATIONAL etc. -- raw bytes, not needed here

        tags[tag] = vals
        pos += 12
    next_ifd = struct.unpack_from(endian + "I", data, pos)[0]
    return tags, next_ifd


def read_tiff_dpi(path):
    """Read DPI from a TIFF file header using mmap (no pixel data loaded).
    Returns (x_dpi, y_dpi) or None if not a valid TIFF or no DPI tag."""
    TAG_XRES = 282
    TAG_YRES = 283
    TAG_RESUNIT = 296
    try:
        with _MappedFile(path) as data:
            if data[:2] not in (b"II", b"MM"):
                return None
            endian = "<" if data[:2] == b"II" else ">"
            magic = struct.unpack_from(endian + "H", data, 2)[0]
            if magic != 42:
                return None
            ifd_offset = struct.unpack_from(endian + "I", data, 4)[0]
            tags, _ = _read_ifd(data, ifd_offset, endian)
            x_res_raw = tags.get(TAG_XRES)
            y_res_raw = tags.get(TAG_YRES)
            res_unit = tags.get(TAG_RESUNIT, [2])
            if not x_res_raw:
                return None
            # RATIONAL type: raw bytes are pairs of uint32 (numerator, denominator)
            if len(x_res_raw) == 8:
                xn, xd = struct.unpack(endian + "II", bytes(x_res_raw))
                x_dpi = xn / xd if xd else 0
            else:
                x_dpi = float(x_res_raw[0])
            if y_res_raw and len(y_res_raw) == 8:
                yn, yd = struct.unpack(endian + "II", bytes(y_res_raw))
                y_dpi = yn / yd if yd else x_dpi
            elif y_res_raw:
                y_dpi = float(y_res_raw[0])
            else:
                y_dpi = x_dpi
            # ResolutionUnit: 1=none, 2=inch, 3=cm
            unit = res_unit[0] if res_unit else 2
            if unit == 3:
                x_dpi *= 2.54
                y_dpi *= 2.54
            if x_dpi <= 0:
                return None
            return (x_dpi, y_dpi)
    except Exception:
        return None


def list_tags(path):
    """Diagnostic helper: returns [(tag_id, name, count, values)] for
    the first IFD. Useful for figuring out why a given file isn't readable
    without needing to share the (possibly large/proprietary) file itself."""
    with _MappedFile(path) as data:
        if data[:2] not in (b"II", b"MM"):
            raise ValueError("not a TIFF file")
        endian = "<" if data[:2] == b"II" else ">"
        magic = struct.unpack_from(endian + "H", data, 2)[0]
        if magic != 42:
            raise ValueError("BigTIFF (magic=43) is not supported by this reader")
        ifd_offset = struct.unpack_from(endian + "I", data, 4)[0]
        tags, _ = _read_ifd(data, ifd_offset, endian)
        out = []
        for tag_id, vals in sorted(tags.items()):
            name = TAG_NAMES.get(tag_id, f"tag{tag_id}")
            shown = vals if len(vals) <= 8 else vals[:8] + [f"...({len(vals)} total)"]
            out.append((tag_id, name, len(vals), shown))
        return out


def print_tags(path):
    for tag_id, name, count, vals in list_tags(path):
        print(f"  {tag_id:6d} {name:28s} n={count:<8d} {vals}")


def read_1bit_tiff(path, crop_box=None):
    """Returns (packed_bits, width, height). Raises ValueError with a
    specific, actionable message for unsupported files. The returned buffer
    includes one extra zero guard byte after the last row.

    crop_box: optional (left, top, right, bottom), right/bottom exclusive,
    in the SOURCE image's own coordinates. If given, only the strips/tiles
    that actually overlap this region are decompressed at all -- ones
    entirely outside it are skipped without ever being touched, and for
    an overlapping strip/tile only THAT strip/tile's data is briefly held
    in memory (never the whole file) before being cropped down to just
    the requested columns and copied into the (small) output buffer.

    This matters a lot at high DPI on large-format scans: reading the
    whole file just to crop it down afterward means the full
    (uncropped) page briefly exists in memory even though most of it
    gets thrown away immediately -- if you already know the crop box
    (e.g. from a previous pass or cached layout data), pass it here
    instead of cropping after the fact with tc.crop()."""
    with _MappedFile(path) as data:
        if data[:2] == b"II":
            endian = "<"
        elif data[:2] == b"MM":
            endian = ">"
        else:
            raise ValueError("not a TIFF file (bad byte-order marker)")

        magic = struct.unpack_from(endian + "H", data, 2)[0]
        if magic != 42:
            raise ValueError("BigTIFF (magic=43) is not supported by this reader")

        ifd_offset = struct.unpack_from(endian + "I", data, 4)[0]
        tags, _ = _read_ifd(data, ifd_offset, endian)

        def tag(t, default=None):
            return tags[t][0] if t in tags else default

        width = tags[TAG_IMAGE_WIDTH][0]
        height = tags[TAG_IMAGE_LENGTH][0]
        bits_per_sample = tag(TAG_BITS_PER_SAMPLE, 1)
        samples_per_pixel = tag(TAG_SAMPLES_PER_PIXEL, 1)
        compression = tag(TAG_COMPRESSION, 1)
        photometric = tag(TAG_PHOTOMETRIC, 0)
        fill_order = tag(TAG_FILL_ORDER, 1)
        predictor = tag(TAG_PREDICTOR, 1)

        if bits_per_sample != 1 or samples_per_pixel != 1:
            raise ValueError(f"only bilevel (1 bit/sample, 1 sample/pixel) TIFFs are "
                              f"supported (got BitsPerSample={bits_per_sample}, "
                              f"SamplesPerPixel={samples_per_pixel}). Run "
                              f"tiff_reader.print_tags(path) to inspect the file.")
        if compression not in (1, 4, 5, 8, 32946):
            raise ValueError(f"unsupported Compression={compression} "
                              f"(only 1/none, 4/G4, 5/LZW and 8/32946/Deflate are supported). "
                              f"Run tiff_reader.print_tags(path) to inspect the file.")
        if predictor not in (1,) and compression == 5:
            raise ValueError(f"LZW with Predictor={predictor} is not supported "
                              f"(only Predictor=1/none is implemented; horizontal "
                              f"differencing on 1-bit samples is non-standard and "
                              f"this file may need special handling -- please "
                              f"share a sample if you hit this).")

        if crop_box is None:
            out_w, out_h = width, height
        else:
            left, top, right, bottom = crop_box
            left = max(0, left); top = max(0, top)
            right = min(width, right); bottom = min(height, bottom)
            if right <= left or bottom <= top:
                raise ValueError(f"crop_box {crop_box} doesn't overlap the "
                                  f"image ({width}x{height})")
            crop_box = (left, top, right, bottom)
            out_w, out_h = right - left, bottom - top

        row_bytes = _tiffcodec().row_bytes(out_w)
        out = bytearray(row_bytes * out_h + 1)  # +1 guard byte for bit-shift safety

        if TAG_TILE_OFFSETS in tags:
            _read_tiled(data, tags, out, width, height, out_h, compression, fill_order, crop_box)
        elif TAG_STRIP_OFFSETS in tags:
            _read_stripped(data, tags, out, width, height, compression, fill_order, crop_box)
        else:
            raise ValueError("neither StripOffsets nor TileOffsets present -- "
                              "not a valid image IFD (maybe wrong IFD, or a "
                              "SubIFD holds the real image? run print_tags()).")

    _normalize_photometric(out, photometric, out_w, out_h, row_bytes)
    return out, out_w, out_h


def _maybe_fill_order(chunk, compression, fill_order):
    """Normalize stored bytes to MSB first before interpreting pixels or G4 codes."""
    if compression in (1, 4) and fill_order == 2:
        return bytes(chunk).translate(_BITREV)
    return chunk


def _decompress_block(strip_data, width, h, compression, row_bytes, fill_order):
    if compression == 1:
        chunk = strip_data[:row_bytes * h]
        chunk = _maybe_fill_order(chunk, compression, fill_order)
    elif compression == 4:
        data = _maybe_fill_order(strip_data, compression, fill_order)
        chunk = _tiffcodec().g4_decompress(data, width, h)
    elif compression == 5:
        chunk = _tiffcodec().lzw_decompress_one_strip(
            strip_data, 0, len(strip_data), width, h)
    elif compression in (8, 32946):
        chunk = _tiffcodec().deflate_decompress_one_strip(strip_data, 0, len(strip_data), width, h)
    else:
        raise ValueError(f"unsupported Compression={compression}")
    return chunk.ljust(row_bytes * h, b"\0")


def _read_strip_tables(data, tags, height):
    offsets, counts, rows = _tiffcodec()._normalize_strip_tables(
        tags.get(TAG_STRIP_OFFSETS, ()), tags.get(TAG_STRIP_BYTE_COUNTS, ()),
        tags.get(TAG_ROWS_PER_STRIP, [height])[0], height)
    for offset, count in zip(offsets, counts):
        if count <= 0 or offset < 0 or offset + count > len(data):
            raise ValueError("TIFF strip is outside the file or has an invalid byte count")
    return offsets, counts, rows


def _can_batch_strips(compression, fill_order):
    # Native G4 batch decoding consumes the stored bytes directly.
    return compression in (5, 8, 32946) or (compression == 4 and fill_order != 2)


def _read_stripped(data, tags, out, width, height, compression, fill_order, crop_box):
    strip_offsets, strip_byte_counts, rows_per_strip = _read_strip_tables(data, tags, height)

    tc = _tiffcodec()
    full_row_bytes = tc.row_bytes(width)

    if crop_box is None and len(strip_offsets) > 1 and _can_batch_strips(compression, fill_order):
        # Whole-image read, many strips: single call into C for the whole
        # image -- avoids thousands of Python/ctypes/GIL round trips when
        # RowsPerStrip is small (some scanner/RIP software writes files
        # with RowsPerStrip=1 or a handful, meaning thousands of strips
        # for a large scan).
        #
        # `data` may be an mmap (see read_1bit_tiff): ctypes needs actual
        # `bytes` for a c_char_p argument, so we materialize only the byte
        # SPAN covering the strip data (usually most of the file, but
        # never more than that, and never the whole file if there's a
        # large unrelated blob elsewhere) rather than the whole file.
        span_start = min(strip_offsets)
        span_end = max(o + c for o, c in zip(strip_offsets, strip_byte_counts))
        span = bytes(data[span_start:span_end])
        rel_offsets = [o - span_start for o in strip_offsets]
        try:
            if compression == 4:
                chunk = tc.g4_decompress_strips(span, rel_offsets, strip_byte_counts,
                                                 rows_per_strip, width, height)
            elif compression == 5:
                chunk = tc.lzw_decompress_strips(span, rel_offsets, strip_byte_counts,
                                                  rows_per_strip, width, height)
            else:
                chunk = tc.deflate_decompress_strips(span, rel_offsets, strip_byte_counts,
                                                      rows_per_strip, width, height)
            out[:full_row_bytes * height] = chunk  # leave out's guard byte untouched
            return
        except RuntimeError:
            pass  # fall through to the slower per-strip loop as a last resort

    if crop_box is None:
        left, top, right, bottom = 0, 0, width, height
    else:
        left, top, right, bottom = crop_box
    out_w = right - left
    out_row_bytes = tc.row_bytes(out_w)

    y = 0
    for off, count in zip(strip_offsets, strip_byte_counts):
        h = min(rows_per_strip, height - y)
        if h <= 0:
            break
        strip_top, strip_bottom = y, y + h
        if strip_bottom <= top or strip_top >= bottom:
            y += h
            continue  # doesn't overlap the requested region at all -- never decompressed

        strip_data = data[off:off + count]
        chunk = _decompress_block(strip_data, width, h, compression, full_row_bytes, fill_order)

        if crop_box is None:
            out[y * full_row_bytes:(y + h) * full_row_bytes] = chunk
        else:
            ov_top = max(0, top - strip_top)
            ov_bottom = min(h, bottom - strip_top)
            cropped, cw, ch = tc.crop(chunk, width, h, (left, ov_top, right, ov_bottom))
            dest_y = (strip_top + ov_top) - top
            out[dest_y * out_row_bytes:(dest_y + ch) * out_row_bytes] = cropped[:out_row_bytes * ch]
        y += h


def _read_tiled(data, tags, out, width, height, out_h, compression, fill_order, crop_box):
    tile_w = tags[TAG_TILE_WIDTH][0]
    tile_h = tags[TAG_TILE_LENGTH][0]
    tile_offsets = tags[TAG_TILE_OFFSETS]
    tile_byte_counts = tags[TAG_TILE_BYTE_COUNTS]
    tc = _tiffcodec()

    if tile_w % 8 != 0:
        raise ValueError(f"TileWidth={tile_w} is not a multiple of 8 -- "
                          f"non-byte-aligned tiles aren't supported")

    tiles_across = (width + tile_w - 1) // tile_w
    tiles_down = (height + tile_h - 1) // tile_h
    tile_row_bytes = tc.row_bytes(tile_w)
    full_row_bytes = tc.row_bytes(width)

    if crop_box is None:
        left, top, right, bottom = 0, 0, width, height
    else:
        left, top, right, bottom = crop_box
    out_w = right - left
    out_row_bytes = tc.row_bytes(out_w)

    idx = 0
    for ty in range(tiles_down):
        y0 = ty * tile_h
        copy_h = min(tile_h, height - y0)
        tile_bottom = y0 + copy_h
        for tx in range(tiles_across):
            x0 = tx * tile_w
            copy_w = min(tile_w, width - x0)
            tile_right = x0 + copy_w

            off = tile_offsets[idx]
            count = tile_byte_counts[idx]
            idx += 1

            if tile_bottom <= top or y0 >= bottom or tile_right <= left or x0 >= right:
                continue  # no overlap with the requested region -- never decompressed

            tile_data = data[off:off + count]
            tile_buf = _decompress_block(tile_data, tile_w, tile_h, compression,
                                          tile_row_bytes, fill_order)

            if crop_box is None:
                # Fast path: x0 is always a multiple of tile_w (a multiple
                # of 8), so this is a plain byte-aligned copy per row.
                full_bytes = copy_w // 8
                rem_bits = copy_w % 8
                dst_byte_x = x0 // 8
                for row in range(copy_h):
                    src_off = row * tile_row_bytes
                    dst_off = (y0 + row) * full_row_bytes + dst_byte_x
                    out[dst_off:dst_off + full_bytes] = tile_buf[src_off:src_off + full_bytes]
                    if rem_bits:
                        mask = (0xFF << (8 - rem_bits)) & 0xFF
                        out[dst_off + full_bytes] = tile_buf[src_off + full_bytes] & mask
            else:
                ov_x0, ov_x1 = max(x0, left), min(tile_right, right)
                ov_y0, ov_y1 = max(y0, top), min(tile_bottom, bottom)
                if ov_x0 >= ov_x1 or ov_y0 >= ov_y1:
                    continue
                local_box = (ov_x0 - x0, ov_y0 - y0, ov_x1 - x0, ov_y1 - y0)
                cropped, cw, ch = tc.crop(tile_buf, tile_w, tile_h, local_box)
                dest_x0, dest_y0 = ov_x0 - left, ov_y0 - top
                tc.blit_or(out, out_w, out_h,
                           cropped, cw, ch, dest_x0, dest_y0)


def _normalize_photometric(out, photometric, width, height, row_bytes):
    """Normalize to our convention: bit==1 => BLACK.
    Photometric 0 (WhiteIsZero/MinIsWhite): sample 0=white,1=black -- already matches.
    Photometric 1 (BlackIsZero/MinIsBlack): sample 0=black,1=white -- invert."""
    if photometric == 1:
        tc = _tiffcodec()
        tc.invert(out, width, height)
        tc.clear_pad_bits(out, width, height)
    elif photometric not in (0, 1):
        raise ValueError(f"PhotometricInterpretation={photometric} is not a "
                          f"bilevel convention (expected 0=WhiteIsZero or "
                          f"1=BlackIsZero) -- is this really a 1-bit image?")


class CompressedTIFF:
    """Stores compressed strip data + IFD metadata for lazy decoding.
    Much smaller than decoded packed buffer (~50-200 MB vs ~1-4 GB at 4800 DPI)."""
    __slots__ = ('filedata', 'width', 'height', 'compression', 'photometric',
                 'strip_offsets', 'strip_byte_counts', 'rows_per_strip',
                 'fill_order', 'row_bytes')

    def __init__(self, filedata, width, height, compression, photometric,
                 strip_offsets, strip_byte_counts, rows_per_strip, fill_order):
        self.filedata = filedata
        self.width = width
        self.height = height
        self.compression = compression
        self.photometric = photometric
        self.strip_offsets = strip_offsets
        self.strip_byte_counts = strip_byte_counts
        self.rows_per_strip = rows_per_strip
        self.fill_order = fill_order
        self.row_bytes = (width + 7) // 8


def read_compressed_tiff(path):
    """Read a 1-bit TIFF and return a CompressedTIFF object holding the
    compressed byte span + IFD metadata.  The actual pixel data stays
    compressed -- call decode_compressed() to get a packed bytearray."""
    with _MappedFile(path) as data:
        if data[:2] == b"II":
            endian = "<"
        elif data[:2] == b"MM":
            endian = ">"
        else:
            raise ValueError("not a TIFF file (bad byte-order marker)")

        magic = struct.unpack_from(endian + "H", data, 2)[0]
        if magic != 42:
            raise ValueError("BigTIFF (magic=43) is not supported")

        ifd_offset = struct.unpack_from(endian + "I", data, 4)[0]
        tags, _ = _read_ifd(data, ifd_offset, endian)

        def tag(t, default=None):
            return tags[t][0] if t in tags else default

        width = tags[TAG_IMAGE_WIDTH][0]
        height = tags[TAG_IMAGE_LENGTH][0]
        compression = tag(TAG_COMPRESSION, 1)
        photometric = tag(TAG_PHOTOMETRIC, 0)
        fill_order = tag(TAG_FILL_ORDER, 1)

        if tag(TAG_BITS_PER_SAMPLE, 1) != 1 or tag(TAG_SAMPLES_PER_PIXEL, 1) != 1:
            raise ValueError("only bilevel TIFFs supported")
        if compression not in (1, 4, 5, 8, 32946):
            raise ValueError(f"unsupported Compression={compression}")

        if tag(TAG_PREDICTOR, 1) != 1:
            raise ValueError("CompressedTIFF requires Predictor=1")

        if TAG_STRIP_OFFSETS in tags:
            strip_offsets, strip_byte_counts, rows_per_strip = _read_strip_tables(data, tags, height)
        elif TAG_TILE_OFFSETS in tags:
            raise ValueError("tiles not supported in CompressedTIFF (use read_1bit_tiff)")
        else:
            raise ValueError("no StripOffsets or TileOffsets")

        span_start = min(strip_offsets)
        span_end = max(o + c for o, c in zip(strip_offsets, strip_byte_counts))
        filedata = bytes(data[span_start:span_end])
        rel_offsets = [o - span_start for o in strip_offsets]

        return CompressedTIFF(filedata, width, height, compression, photometric,
                              rel_offsets, strip_byte_counts, rows_per_strip, fill_order)


def decode_compressed(ct):
    """Decode a CompressedTIFF to a packed 1bpp bytearray."""
    tc = _tiffcodec()
    out = bytearray(ct.row_bytes * ct.height + 1)

    if len(ct.strip_offsets) > 1 and _can_batch_strips(ct.compression, ct.fill_order):
        try:
            if ct.compression == 4:
                chunk = tc.g4_decompress_strips(ct.filedata, ct.strip_offsets,
                                                 ct.strip_byte_counts,
                                                 ct.rows_per_strip, ct.width, ct.height)
            elif ct.compression == 5:
                chunk = tc.lzw_decompress_strips(ct.filedata, ct.strip_offsets,
                                                  ct.strip_byte_counts,
                                                  ct.rows_per_strip, ct.width, ct.height)
            else:
                chunk = tc.deflate_decompress_strips(ct.filedata, ct.strip_offsets,
                                                      ct.strip_byte_counts,
                                                      ct.rows_per_strip, ct.width, ct.height)
            out[:ct.row_bytes * ct.height] = chunk
            _normalize_photometric(out, ct.photometric, ct.width, ct.height, ct.row_bytes)
            return out
        except RuntimeError:
            pass

    y = 0
    for off, count in zip(ct.strip_offsets, ct.strip_byte_counts):
        h = min(ct.rows_per_strip, ct.height - y)
        if h <= 0:
            break
        strip_data = ct.filedata[off:off + count]
        chunk = _decompress_block(strip_data, ct.width, h, ct.compression,
                                  ct.row_bytes, ct.fill_order)
        out[y * ct.row_bytes:(y + h) * ct.row_bytes] = chunk
        y += h

    _normalize_photometric(out, ct.photometric, ct.width, ct.height, ct.row_bytes)
    return out


def decode_compressed_crop(ct, crop_box):
    """Decode only the region defined by crop_box from a CompressedTIFF.
    Only strips that overlap the crop region are decompressed -- avoids
    allocating the full decoded buffer (~544 MB at 4800 DPI)."""
    tc = _tiffcodec()
    left, top, right, bottom = crop_box
    out_w = right - left
    out_h = bottom - top
    out_row_bytes = tc.row_bytes(out_w)
    out = bytearray(out_row_bytes * out_h + 1)

    y = 0
    for off, count in zip(ct.strip_offsets, ct.strip_byte_counts):
        h = min(ct.rows_per_strip, ct.height - y)
        if h <= 0:
            break
        strip_top = y
        strip_bottom = y + h
        if strip_bottom <= top or strip_top >= bottom:
            y += h
            continue

        strip_data = ct.filedata[off:off + count]
        chunk = _decompress_block(strip_data, ct.width, h, ct.compression,
                                  ct.row_bytes, ct.fill_order)

        ov_top = max(0, top - strip_top)
        ov_bottom = min(h, bottom - strip_top)
        cropped, cw, ch = tc.crop(chunk, ct.width, h, (left, ov_top, right, ov_bottom))
        dest_y = (strip_top + ov_top) - top
        cropped_rb = tc.row_bytes(cw)
        out[dest_y * out_row_bytes:(dest_y + ch) * out_row_bytes] = cropped[:cropped_rb * ch]
        y += h

    if ct.photometric == 1:
        tc.invert(out, out_w, out_h)
        tc.clear_pad_bits(out, out_w, out_h)
    return out, out_w, out_h


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2:
        print("usage: python3 tiff_reader.py <file.tif>")
        raise SystemExit(1)
    print(f"IFD tags in {sys.argv[1]}:")
    print_tags(sys.argv[1])
