"""
ctypes wrapper around libtiffcodec (TIFF-LZW + CCITT G4 + Deflate compression).

Usage:
    import tiffcodec
    compressed = tiffcodec.lzw_compress(raw_bytes)
    restored   = tiffcodec.lzw_decompress(compressed, len(raw_bytes))

    # G4 works on 1-bpp packed rows, MSB-first, bit==1 => BLACK,
    # stride == ceil(width/8) bytes per row (no padding).
    compressed = tiffcodec.g4_compress(packed_bits, width, height)
    restored   = tiffcodec.g4_decompress(compressed, width, height)

    # Deflate (zlib wrapper) -- Compression=8 / 32946.
    compressed = tiffcodec.deflate_compress(raw_bytes, level=9)
    restored   = tiffcodec.deflate_decompress(compressed, len(raw_bytes))
"""

import ctypes
import os
import sys

def _has_avx2() -> bool:
    if sys.platform.startswith("win"):
        # PF_AVX2_INSTRUCTIONS_AVAILABLE = 40
        return bool(ctypes.windll.kernel32.IsProcessorFeaturePresent(40))
    return False

def _find_lib():
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = []
    if sys.platform.startswith("win"):
        if os.environ.get("TIFFCODEC_CPU") != "v2" and _has_avx2():
            names = ["tiffcodec_v3.dll", "tiffcodec_v2.dll", "tiffcodec.dll"]
            build_dirs = ["build-win-v3", "build-win-v2", "build"]
        else:
            names = ["tiffcodec_v2.dll", "tiffcodec.dll"]
            build_dirs = ["build-win-v2", "build"]

        for name in names:
            candidates.append(os.path.join(here, name))
        for bdir, name in zip(build_dirs, names):
            candidates.append(os.path.join(here, "..", bdir, name))

    elif sys.platform == "darwin":
        candidates += [os.path.join(here, "libtiffcodec.dylib"),
                        os.path.join(here, "..", "build", "libtiffcodec.dylib")]
    else:
        candidates += [os.path.join(here, "libtiffcodec.so"),
                        os.path.join(here, "..", "build", "libtiffcodec.so")]
    for c in candidates:
        if os.path.exists(c):
            return c
    raise FileNotFoundError(
        "libtiffcodec shared library not found. Build it first "
        "(build.bat on Windows or bash build-linux.sh on Linux) and either copy the "
        "resulting library next to this file or leave it in build/."
    )

_lib = ctypes.CDLL(_find_lib())

# Initialize lazily-built lookup tables NOW, single-threaded, before any
# worker threads exist. The C-side lazy-init is deliberately not
# thread-safe (see tc_init()'s docstring in tiffcodec.h) -- this call is
# what makes that safe to rely on everywhere else in this module.
_lib.tc_init.argtypes = []
_lib.tc_init.restype = None
_lib.tc_init()


# ---------------------------------------------------------------------------
# ctypes bindings
# ---------------------------------------------------------------------------

_lib.tc_lzw_compress.argtypes = [ctypes.c_char_p, ctypes.c_size_t,
                                  ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
                                  ctypes.POINTER(ctypes.c_size_t)]
_lib.tc_lzw_compress.restype = ctypes.c_int

_lib.tc_lzw_decompress_ex.argtypes = [ctypes.c_char_p, ctypes.c_size_t,
                                       ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int]
_lib.tc_lzw_decompress_ex.restype = ctypes.c_int64

# file_size added as the 2nd argument: native now validates strip
# offsets/counts against the real buffer length and never reads out of bounds.
_lib.tc_lzw_decompress_strips.argtypes = [
    ctypes.c_char_p, ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_char_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
_lib.tc_lzw_decompress_strips.restype = ctypes.c_int

_lib.tc_lzw_decompress_strips_ptr.argtypes = [
    ctypes.c_void_p, ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_char_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
_lib.tc_lzw_decompress_strips_ptr.restype = ctypes.c_int

_lib.tc_lzw_decompress_one_strip.argtypes = [
    ctypes.c_char_p, ctypes.c_size_t,
    ctypes.c_uint32, ctypes.c_uint32,
    ctypes.c_int, ctypes.c_int,
    ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p]
_lib.tc_lzw_decompress_one_strip.restype = ctypes.c_int

# -- Deflate (zlib wrapper) -- Compression=8 / 32946 -----------------------

_lib.tc_deflate_compress.argtypes = [
    ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int,
    ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
    ctypes.POINTER(ctypes.c_size_t)]
_lib.tc_deflate_compress.restype = ctypes.c_int

_lib.tc_deflate_decompress_ex.argtypes = [ctypes.c_char_p, ctypes.c_size_t,
                                           ctypes.c_char_p, ctypes.c_size_t]
_lib.tc_deflate_decompress_ex.restype = ctypes.c_int64

# No early_change argument (unlike LZW): deflate has only one variant.
_lib.tc_deflate_decompress_strips.argtypes = [
    ctypes.c_char_p, ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_char_p, ctypes.POINTER(ctypes.c_int)]
_lib.tc_deflate_decompress_strips.restype = ctypes.c_int

_lib.tc_deflate_decompress_strips_ptr.argtypes = [
    ctypes.c_void_p, ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_char_p, ctypes.POINTER(ctypes.c_int)]
_lib.tc_deflate_decompress_strips_ptr.restype = ctypes.c_int

_lib.tc_deflate_decompress_one_strip.argtypes = [
    ctypes.c_char_p, ctypes.c_size_t,
    ctypes.c_uint32, ctypes.c_uint32,
    ctypes.c_int, ctypes.c_int,
    ctypes.c_char_p]
_lib.tc_deflate_decompress_one_strip.restype = ctypes.c_int

# Like tc_g4_compress_strips_parallel_ex but with a `level` argument.
_lib.tc_deflate_compress_strips_parallel_ex.argtypes = [
    ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)), ctypes.POINTER(ctypes.c_size_t),
    ctypes.POINTER(ctypes.POINTER(ctypes.c_uint32)),
    ctypes.POINTER(ctypes.POINTER(ctypes.c_uint32)),
    ctypes.POINTER(ctypes.c_int), ctypes.c_int]
_lib.tc_deflate_compress_strips_parallel_ex.restype = ctypes.c_int

# Build info: returns version string ("deflate ... AVX2 BMI2 OMP NDEBUG built ...").
# Exported directly from deflate.c via DF_EXPORT; there is no tc_ wrapper in
# tiffcodec.c, so bind the underlying name.
_lib.deflate_build_info.argtypes = []
_lib.deflate_build_info.restype = ctypes.c_char_p

# L0 fast path: writes the stored zlib stream (2 hdr + n/64K chunks * 5 + n + 4 adler)
# DIRECTLY into the caller's buffer -- no malloc, no copy. The destination must be
# sized with `_stored_stream_size(len)` beforehand. Returns bytes written or -1.
_lib.deflate_compress_stored_to.argtypes = [
    ctypes.c_char_p, ctypes.c_size_t,   # data, len
    ctypes.c_void_p, ctypes.c_size_t]   # dst, dst_cap
_lib.deflate_compress_stored_to.restype = ctypes.c_int

# -- G4 (CCITT T.6) ---------------------------------------------------------

_lib.tc_g4_decompress_strips.argtypes = [
    ctypes.c_char_p, ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_char_p, ctypes.POINTER(ctypes.c_int)]
_lib.tc_g4_decompress_strips.restype = ctypes.c_int

_lib.tc_g4_decompress_strips_ptr.argtypes = [
    ctypes.c_void_p, ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_char_p, ctypes.POINTER(ctypes.c_int)]
_lib.tc_g4_decompress_strips_ptr.restype = ctypes.c_int

_lib.tc_g4_compress.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
                                 ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
                                 ctypes.POINTER(ctypes.c_size_t)]
_lib.tc_g4_compress.restype = ctypes.c_int

_lib.tc_g4_decompress.argtypes = [ctypes.c_char_p, ctypes.c_size_t,
                                   ctypes.c_int, ctypes.c_int, ctypes.c_char_p]
_lib.tc_g4_decompress.restype = ctypes.c_int

_lib.tc_g4_suggest_rows_per_strip.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
_lib.tc_g4_suggest_rows_per_strip.restype = ctypes.c_int

_lib.tc_g4_compress_strips_parallel_ex.argtypes = [
    ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)), ctypes.POINTER(ctypes.c_size_t),
    ctypes.POINTER(ctypes.POINTER(ctypes.c_uint32)),
    ctypes.POINTER(ctypes.POINTER(ctypes.c_uint32)),
    ctypes.POINTER(ctypes.c_int), ctypes.c_int]
_lib.tc_g4_compress_strips_parallel_ex.restype = ctypes.c_int
_lib.tc_lzw_compress_strips_parallel_ex.argtypes = _lib.tc_g4_compress_strips_parallel_ex.argtypes
_lib.tc_lzw_compress_strips_parallel_ex.restype = ctypes.c_int
_lib.tc_strip_reader_create.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t,
                                        ctypes.c_int, ctypes.c_int]
_lib.tc_strip_reader_create.restype = ctypes.c_void_p
_lib.tc_strip_reader_read.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
                                      ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)]
_lib.tc_strip_reader_read.restype = ctypes.c_int
_lib.tc_strip_reader_destroy.argtypes = [ctypes.c_void_p]
_lib.tc_strip_reader_destroy.restype = None

# -- 1bpp bit ops -----------------------------------------------------------

_lib.tc_find_bbox.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
                               ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
                               ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
_lib.tc_find_bbox.restype = ctypes.c_int

_lib.tc_crop.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
                          ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                          ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
_lib.tc_crop.restype = ctypes.POINTER(ctypes.c_uint8)

_lib.tc_blit_or.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
                             ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
                             ctypes.c_int, ctypes.c_int]
_lib.tc_blit_or.restype = None

_lib.tc_blit_or_rotate.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
                                    ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
                                    ctypes.c_int, ctypes.c_int, ctypes.c_int]
_lib.tc_blit_or_rotate.restype = None

_lib.tc_blit_or_rect.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
                                  ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
                                  ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                  ctypes.c_int, ctypes.c_int, ctypes.c_int]
_lib.tc_blit_or_rect.restype = None

_lib.tc_invert.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
_lib.tc_invert.restype = None

_lib.tc_clear_pad_bits.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
_lib.tc_clear_pad_bits.restype = None

_lib.tc_expand_region.argtypes = [
    ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int  # angle_cw
]
_lib.tc_expand_region.restype = None

_lib.tc_expand_region_into.argtypes = [
    ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_char_p, ctypes.c_size_t,
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int]
_lib.tc_expand_region_into.restype = None

_lib.tc_texturize_ex.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
_lib.tc_texturize_ex.restype = ctypes.c_int

_lib.tc_clean_isolated_dots.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
_lib.tc_clean_isolated_dots.restype = ctypes.c_int

_lib.tc_free.argtypes = [ctypes.c_void_p]
_lib.tc_free.restype = None

_lib.tc_set_num_threads.argtypes = [ctypes.c_int]
_lib.tc_set_num_threads.restype = None

_lib.tc_warmup_omp.argtypes = []
_lib.tc_warmup_omp.restype = None

# ---------------------------------------------------------------------------
# Thread control
# ---------------------------------------------------------------------------

def set_num_threads(n: int):
    _lib.tc_set_num_threads(n)

def warmup_omp():
    _lib.tc_warmup_omp()

# ---------------------------------------------------------------------------
# LZW (TIFF Compression=5)
# ---------------------------------------------------------------------------

def lzw_compress(data: bytes) -> bytes:
    out_ptr = ctypes.POINTER(ctypes.c_uint8)()
    out_len = ctypes.c_size_t()
    rc = _lib.tc_lzw_compress(data, len(data), ctypes.byref(out_ptr), ctypes.byref(out_len))
    if rc != 0:
        raise RuntimeError("lzw_compress failed")
    try:
        return ctypes.string_at(out_ptr, out_len.value)
    finally:
        _lib.tc_free(out_ptr)


def lzw_decompress_ex(data: bytes, expected_len: int, early_change: bool = True) -> bytes:
    buf = ctypes.create_string_buffer(expected_len)
    n = _lib.tc_lzw_decompress_ex(data, len(data), buf, expected_len, 1 if early_change else 0)
    if n < 0:
        raise RuntimeError("lzw_decompress failed (corrupt stream or buffer too small)")
    return buf.raw[:n]


def lzw_decompress(data: bytes, expected_len: int) -> bytes:
    """Tries the standard (post-1992, 'early change') TIFF LZW variant
    first; if that fails, retries with the original pre-1992 variant some
    legacy/vendor encoders still emit. Use lzw_decompress_ex() directly if
    you already know which one you need (skips the wasted first attempt)."""
    try:
        return lzw_decompress_ex(data, expected_len, early_change=True)
    except RuntimeError:
        return lzw_decompress_ex(data, expected_len, early_change=False)


def _to_uint32_array(values):
    arr = (ctypes.c_uint32 * len(values))()
    for i, v in enumerate(values):
        arr[i] = v
    return arr


def _normalize_strip_tables(strip_offsets, strip_byte_counts, rows_per_strip, height):
    if height <= 0 or rows_per_strip == 0:
        raise ValueError("invalid TIFF height or RowsPerStrip")
    rows = height if rows_per_strip < 0 else min(rows_per_strip, height)
    expected = 1 + (height - 1) // rows
    if len(strip_offsets) < expected or len(strip_byte_counts) < expected:
        raise ValueError("TIFF strip offset/count arrays do not cover the image")
    return strip_offsets[:expected], strip_byte_counts[:expected], rows


def lzw_decompress_strips(filedata: bytes, strip_offsets, strip_byte_counts,
                          rows_per_strip: int, width: int, height: int,
                          early_change: bool = True) -> bytes:
    strip_offsets, strip_byte_counts, rows_per_strip = _normalize_strip_tables(
        strip_offsets, strip_byte_counts, rows_per_strip, height)
    n_strips = len(strip_offsets)
    off_arr = _to_uint32_array(strip_offsets)
    cnt_arr = _to_uint32_array(strip_byte_counts)

    # Native writes exactly row_bytes(width)*height bytes (it zeroes any
    # uncovered rows itself).
    rb = row_bytes(width)
    out = ctypes.create_string_buffer(rb * height)
    failed = ctypes.c_int(-1)

    rc = _lib.tc_lzw_decompress_strips(filedata, len(filedata), off_arr, cnt_arr, n_strips,
                                        rows_per_strip, width, height, out,
                                        1 if early_change else 0, ctypes.byref(failed))
    if rc != 0:
        raise RuntimeError(f"lzw_decompress_strips failed at strip {failed.value}")

    return out.raw[:rb * height]


def lzw_decompress_one_strip(filedata: bytes, strip_offset: int, strip_byte_count: int,
                             width: int, rows: int, early_change: bool = True,
                             scratch: bytearray = None) -> bytes:
    """Decode one file-relative strip with caller-reusable scratch storage."""
    if width <= 0 or rows <= 0:
        raise ValueError("width and rows must be positive")
    if not (0 <= strip_offset <= 0xFFFFFFFF and 0 <= strip_byte_count <= 0xFFFFFFFF):
        raise ValueError("strip offset and byte count must fit unsigned 32-bit values")
    need = row_bytes(width) * rows
    if scratch is None:
        scratch = bytearray(need)
    elif not isinstance(scratch, bytearray):
        scratch = bytearray(scratch)
    if len(scratch) < need:
        raise ValueError(f"scratch buffer too small: got {len(scratch)}, need {need}")

    out = bytearray(need)
    out_arg = (ctypes.c_char * need).from_buffer(out) if need else ctypes.c_char_p(b"")
    scratch_arg = (ctypes.c_char * len(scratch)).from_buffer(scratch) if scratch else ctypes.c_char_p(b"")
    rc = _lib.tc_lzw_decompress_one_strip(
        filedata, len(filedata), strip_offset, strip_byte_count,
        width, rows, out_arg, 1 if early_change else 0, scratch_arg)
    if rc != 0:
        raise RuntimeError("lzw_decompress_one_strip failed (invalid strip)")
    return bytes(out)


def _decompress_strips_from_ptr(native_fn, filedata_ptr, file_size, strip_offsets,
                                strip_byte_counts, rows_per_strip, width, height,
                                early_change=None):
    strip_offsets, strip_byte_counts, rows_per_strip = _normalize_strip_tables(
        strip_offsets, strip_byte_counts, rows_per_strip, height)
    off_arr = _to_uint32_array(strip_offsets)
    cnt_arr = _to_uint32_array(strip_byte_counts)
    rb = row_bytes(width)
    out = ctypes.create_string_buffer(rb * height)
    failed = ctypes.c_int(-1)
    common = (filedata_ptr, file_size, off_arr, cnt_arr, len(strip_offsets),
              rows_per_strip, width, height, out)
    if early_change is None:
        rc = native_fn(*common, ctypes.byref(failed))
    else:
        rc = native_fn(*common, 1 if early_change else 0, ctypes.byref(failed))
    if rc != 0:
        raise RuntimeError(f"strip decode failed at strip {failed.value}")
    return out.raw[:rb * height]


def lzw_decompress_strips_from_ptr(filedata_ptr, file_size: int, strip_offsets,
                                   strip_byte_counts, rows_per_strip: int,
                                   width: int, height: int,
                                   early_change: bool = True) -> bytes:
    """Decode strips from a caller-owned native file pointer without copying it."""
    return _decompress_strips_from_ptr(
        _lib.tc_lzw_decompress_strips_ptr, filedata_ptr, file_size,
        strip_offsets, strip_byte_counts, rows_per_strip, width, height,
        early_change=early_change)


# ---------------------------------------------------------------------------
# Deflate (zlib wrapper) -- Compression=8 (AdobeDeflate) and 32946 (Deflate).
# Output is RFC 1950 zlib (0x78 ... Adler-32); decode auto-detects
# zlib-wrapped vs raw RFC 1951 deflate.
# ---------------------------------------------------------------------------

def deflate_compress(data: bytes, level: int = 9) -> bytes:
    """Compress `data` to a zlib stream at the given level (0=stored,
    1..9=normal, 10=archive, default 9)."""
    if not 0 <= level <= 10:
        raise ValueError("level must be in [0, 10]")
    out_ptr = ctypes.POINTER(ctypes.c_uint8)()
    out_len = ctypes.c_size_t()
    rc = _lib.tc_deflate_compress(data, len(data), level,
                                   ctypes.byref(out_ptr), ctypes.byref(out_len))
    if rc != 0:
        raise RuntimeError("deflate_compress failed")
    try:
        return ctypes.string_at(out_ptr, out_len.value)
    finally:
        _lib.tc_free(out_ptr)


def deflate_decompress(data: bytes, expected_len: int) -> bytes:
    """Decode a zlib (or raw-deflate) stream into a buffer of
    `expected_len` bytes. A prefix can be returned. Check the length
    and validate integrity separately. The decoder skips Adler-32."""
    if expected_len == 0:
        return b""
    buf = ctypes.create_string_buffer(expected_len)
    n = _lib.tc_deflate_decompress_ex(data, len(data), buf, expected_len)
    if n < 0:
        raise RuntimeError("deflate_decompress failed (corrupt stream or buffer too small)")
    return buf.raw[:n]


def deflate_decompress_strips(filedata: bytes, strip_offsets, strip_byte_counts,
                               rows_per_strip: int, width: int, height: int) -> bytes:
    """See lzw_decompress_strips() -- same strip semantics, no early_change."""
    strip_offsets, strip_byte_counts, rows_per_strip = _normalize_strip_tables(
        strip_offsets, strip_byte_counts, rows_per_strip, height)
    n_strips = len(strip_offsets)
    off_arr = _to_uint32_array(strip_offsets)
    cnt_arr = _to_uint32_array(strip_byte_counts)

    rb = row_bytes(width)
    out = ctypes.create_string_buffer(rb * height)
    failed = ctypes.c_int(-1)

    rc = _lib.tc_deflate_decompress_strips(
        filedata, len(filedata), off_arr, cnt_arr, n_strips,
        rows_per_strip, width, height, out, ctypes.byref(failed))
    if rc != 0:
        raise RuntimeError(f"deflate_decompress_strips failed at strip {failed.value}")
    return out.raw[:rb * height]


def deflate_decompress_strips_from_ptr(filedata_ptr, file_size: int, strip_offsets,
                                        strip_byte_counts, rows_per_strip: int,
                                        width: int, height: int) -> bytes:
    """Deflate counterpart to lzw_decompress_strips_from_ptr()."""
    return _decompress_strips_from_ptr(
        _lib.tc_deflate_decompress_strips_ptr, filedata_ptr, file_size,
        strip_offsets, strip_byte_counts, rows_per_strip, width, height)


def deflate_decompress_one_strip(filedata: bytes, strip_offset: int,
                                  strip_byte_count: int, width: int, rows: int) -> bytes:
    """Decode one file-relative Deflate strip. Unlike LZW's counterpart,
    no `early_change` toggle and no `scratch` buffer (deflate retries are
    not part of the format)."""
    if width <= 0 or rows <= 0:
        raise ValueError("width and rows must be positive")
    if not (0 <= strip_offset <= 0xFFFFFFFF and 0 <= strip_byte_count <= 0xFFFFFFFF):
        raise ValueError("strip offset and byte count must fit unsigned 32-bit values")
    need = row_bytes(width) * rows
    out = bytearray(need)
    out_arg = (ctypes.c_char * need).from_buffer(out) if need else ctypes.c_char_p(b"")
    rc = _lib.tc_deflate_decompress_one_strip(
        filedata, len(filedata), strip_offset, strip_byte_count,
        width, rows, out_arg)
    if rc != 0:
        raise RuntimeError("deflate_decompress_one_strip failed (invalid strip)")
    return bytes(out)


# ---------------------------------------------------------------------------
# CCITT G4 / T.6 (TIFF Compression=4)
# ---------------------------------------------------------------------------

def g4_decompress_strips(filedata: bytes, strip_offsets, strip_byte_counts,
                          rows_per_strip: int, width: int, height: int) -> bytes:
    """See lzw_decompress_strips() -- same idea, for G4."""
    strip_offsets, strip_byte_counts, rows_per_strip = _normalize_strip_tables(
        strip_offsets, strip_byte_counts, rows_per_strip, height)
    n_strips = len(strip_offsets)
    off_arr = _to_uint32_array(strip_offsets)
    cnt_arr = _to_uint32_array(strip_byte_counts)

    rb = row_bytes(width)
    out = ctypes.create_string_buffer(rb * height)
    failed = ctypes.c_int(-1)

    rc = _lib.tc_g4_decompress_strips(filedata, len(filedata), off_arr, cnt_arr, n_strips,
                                       rows_per_strip, width, height, out,
                                       ctypes.byref(failed))
    if rc != 0:
        raise RuntimeError(f"g4_decompress_strips failed at strip {failed.value}")

    return out.raw[:rb * height]


def g4_decompress_strips_from_ptr(filedata_ptr, file_size: int, strip_offsets,
                                  strip_byte_counts, rows_per_strip: int,
                                  width: int, height: int) -> bytes:
    """G4 counterpart to lzw_decompress_strips_from_ptr()."""
    return _decompress_strips_from_ptr(
        _lib.tc_g4_decompress_strips_ptr, filedata_ptr, file_size,
        strip_offsets, strip_byte_counts, rows_per_strip, width, height)


def g4_compress(packed_bits: bytes, width: int, height: int) -> bytes:
    """packed_bits: MSB-first 1bpp rows, bit==1 => BLACK, stride=ceil(width/8)."""
    out_ptr = ctypes.POINTER(ctypes.c_uint8)()
    out_len = ctypes.c_size_t()
    rc = _lib.tc_g4_compress(packed_bits, width, height, ctypes.byref(out_ptr), ctypes.byref(out_len))
    if rc != 0:
        raise RuntimeError("g4_compress failed")
    try:
        return ctypes.string_at(out_ptr, out_len.value)
    finally:
        _lib.tc_free(out_ptr)


def g4_decompress(data: bytes, width: int, height: int) -> bytes:
    rb = (width + 7) // 8
    buf = ctypes.create_string_buffer(rb * height)
    rc = _lib.tc_g4_decompress(data, len(data), width, height, buf)
    if rc != 0:
        raise RuntimeError("g4_decompress failed (corrupt stream)")
    return buf.raw[:rb * height]


def g4_suggest_rows_per_strip(width: int, height: int, threads: int = None) -> int:
    """Recommended RowsPerStrip for G4-compressing a width x height 1bpp image with up to
    `threads` threads (None = os.cpu_count()): ~4 strips per thread, each 256 KB..4 MB of raw
    pixels; one big strip when threads <= 1 or the image is small. Same native policy the C#
    writer uses."""
    if threads is None:
        threads = os.cpu_count() or 1
    return _lib.tc_g4_suggest_rows_per_strip(width, height, threads)


class G4StripResult:
    """Strip-parallel G4/Deflate compression result. `data` is a zero-copy memoryview over
    the native buffer (write it straight to a file; do NOT keep it after close()). `offsets`
    are relative to the start of `data`; `counts` are the real (unpadded) strip lengths.
    Use as a context manager or call close()."""

    def __init__(self, data_ptr, data_len, off_ptr, cnt_ptr, n_strips):
        self._ptrs = [data_ptr, off_ptr, cnt_ptr]
        self.offsets = [off_ptr[i] for i in range(n_strips)]
        self.counts = [cnt_ptr[i] for i in range(n_strips)]
        addr = ctypes.cast(data_ptr, ctypes.c_void_p).value
        self.data = memoryview((ctypes.c_char * data_len).from_address(addr)).cast("B") \
            if data_len else memoryview(b"")

    def close(self):
        if self._ptrs is not None:
            self.data = memoryview(b"")
            for q in self._ptrs:
                _lib.tc_free(q)
            self._ptrs = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


# Both Deflate and G4 strip compression produce identical layout
# ({data memoryview, offsets, counts}), so they share one container.
DeflateStripResult = G4StripResult


def g4_compress_strips(packed_bits, width: int, height: int, rows_per_strip: int,
                       threads: int = 0) -> "G4StripResult":
    """Compresses a whole 1bpp image to independent G4 strips in ONE native call (OpenMP over
    strips; threads=0 inherits the calling thread's OpenMP width). See G4StripResult."""
    out_ptr = ctypes.POINTER(ctypes.c_uint8)()
    out_len = ctypes.c_size_t()
    offs = ctypes.POINTER(ctypes.c_uint32)()
    cnts = ctypes.POINTER(ctypes.c_uint32)()
    n = ctypes.c_int()
    need = ((width + 7) // 8) * height
    rc = _lib.tc_g4_compress_strips_parallel_ex(
        _packed_arg(packed_bits, need), width, height, rows_per_strip,
        ctypes.byref(out_ptr), ctypes.byref(out_len), ctypes.byref(offs), ctypes.byref(cnts),
        ctypes.byref(n), threads)
    if rc != 0:
        raise RuntimeError("g4_compress_strips failed")
    return G4StripResult(out_ptr, out_len.value, offs, cnts, n.value)


def lzw_compress_strips(packed_bits, width: int, height: int, rows_per_strip: int,
                       threads: int = 0) -> "G4StripResult":
    """Compresses a whole 1bpp image to independent LZW strips in ONE native call (OpenMP over
    strips; threads=0 inherits the calling thread's OpenMP width). See G4StripResult."""
    if not (0 < width <= 0x7ffffff8 and 0 < height <= 0x7fffffff and 0 < rows_per_strip <= 0x7fffffff):
        raise ValueError("Invalid LZW strip dimensions")
    out_ptr = ctypes.POINTER(ctypes.c_uint8)()
    out_len = ctypes.c_size_t()
    offs = ctypes.POINTER(ctypes.c_uint32)()
    cnts = ctypes.POINTER(ctypes.c_uint32)()
    n = ctypes.c_int()
    need = ((width + 7) // 8) * height
    rc = _lib.tc_lzw_compress_strips_parallel_ex(
        _packed_arg(packed_bits, need), width, height, rows_per_strip,
        ctypes.byref(out_ptr), ctypes.byref(out_len), ctypes.byref(offs), ctypes.byref(cnts),
        ctypes.byref(n), threads)
    if rc != 0:
        raise RuntimeError("lzw_compress_strips failed")
    return G4StripResult(out_ptr, out_len.value, offs, cnts, n.value)


def deflate_compress_strips(packed_bits, width: int, height: int, rows_per_strip: int,
                             level: int = 9, threads: int = 0) -> "G4StripResult":
    """Strip-parallel Deflate compression. Each strip is an independent
    zlib stream; strips are even-byte aligned. threads=0 inherits the
    calling thread's OpenMP width."""
    if not 0 <= level <= 10:
        raise ValueError("level must be in [0, 10]")
    out_ptr = ctypes.POINTER(ctypes.c_uint8)()
    out_len = ctypes.c_size_t()
    offs = ctypes.POINTER(ctypes.c_uint32)()
    cnts = ctypes.POINTER(ctypes.c_uint32)()
    n = ctypes.c_int()
    need = ((width + 7) // 8) * height
    rc = _lib.tc_deflate_compress_strips_parallel_ex(
        _packed_arg(packed_bits, need), width, height, rows_per_strip, level,
        ctypes.byref(out_ptr), ctypes.byref(out_len),
        ctypes.byref(offs), ctypes.byref(cnts),
        ctypes.byref(n), threads)
    if rc != 0:
        raise RuntimeError("deflate_compress_strips failed")
    return G4StripResult(out_ptr, out_len.value, offs, cnts, n.value)

def deflate_build_info() -> str:
    """Returns the codec build string: version tag, SIMD path (AVX2/SSSE3/scalar),
    BMI2/OMP/NDEBUG flags, and build timestamp. Useful to log the exact binary
    that produced/decoded a given file."""
    s = _lib.deflate_build_info()
    return s.decode("utf-8", "replace") if s else ""


def deflate_stored_stream_size(raw_len: int) -> int:
    """Exact size of the L0 zlib stream for `raw_len` input bytes:
    zlib header (2) + 5 bytes per 64 KiB stored chunk + data + Adler-32 (4).
    Use this to size the destination buffer for deflate_compress_stored_to()."""
    nc = (raw_len + 65534) // 65535 if raw_len else 1
    return 6 + nc * 5 + raw_len


def deflate_compress_stored_to(data: bytes, dst_buf, dst_cap: int = None) -> int:
    """L0 fast path: writes the stored zlib stream directly into `dst_buf`
    (a bytearray or a writable buffer) and returns the byte count.

    Caller MUST size dst_buf with at least deflate_stored_stream_size(len(data)).
    Faster than deflate_compress(data, level=0) because there is no intermediate
    malloc + memcpy (one read of src for both the destination and the Adler-32)."""
    if dst_cap is None:
        dst_cap = len(dst_buf)
    if not isinstance(dst_buf, bytearray):
        raise TypeError("dst_buf must be a mutable bytearray")
    if dst_cap < deflate_stored_stream_size(len(data)):
        raise ValueError("dst_buf too small for the stored stream")
    arg = (ctypes.c_char * len(dst_buf)).from_buffer(dst_buf)
    n = _lib.deflate_compress_stored_to(data, len(data), arg, dst_cap)
    if n < 0:
        raise RuntimeError("deflate_compress_stored_to failed")
    return n
    
# ---------------------------------------------------------------------------
# 1bpp bit-level ops (crop / rotate / blit / bbox) -- operate directly on
# packed bits, MSB-first, bit==1 => BLACK, stride == ceil(width/8). No 8-bit
# expansion happens anywhere in this module.
# ---------------------------------------------------------------------------

def row_bytes(width: int) -> int:
    return (width + 7) // 8


def _ensure_guard(buf, width: int, height: int):
    """Returns a buffer guaranteed to have >=1 zero byte past
    row_bytes(width)*height, WITHOUT copying if buf already satisfies this
    (buffers produced by read_1bit_tiff, crop, and new_canvas already carry
    that guard byte, so chaining read -> crop -> blit costs zero extra copies)."""
    need = row_bytes(width) * height
    if len(buf) > need:
        return buf
    if len(buf) < need:
        raise ValueError(f"buffer too small: got {len(buf)} bytes, need at least {need}")
    return bytes(buf) + b"\x00"


def _as_carg(buf):
    """ctypes argument for a read-only buffer, without copying `buf`'s data:
    bytearray -> zero-copy view via from_buffer; bytes -> passed as-is
    (c_char_p handles bytes natively, no copy)."""
    if isinstance(buf, bytearray):
        return (ctypes.c_char * len(buf)).from_buffer(buf)
    return buf


def find_bbox(packed, width: int, height: int):
    """Tight bounding box of BLACK pixels as (left, top, right, bottom)
    with right/bottom EXCLUSIVE (Python-slice style), or None if the image
    is entirely white."""
    l, t, r, b = ctypes.c_int(), ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    src = _as_carg(_ensure_guard(packed, width, height))
    ok = _lib.tc_find_bbox(src, width, height,
                            ctypes.byref(l), ctypes.byref(t), ctypes.byref(r), ctypes.byref(b))
    if not ok:
        return None
    return (l.value, t.value, r.value, b.value)


def crop(packed, width: int, height: int, box) -> tuple:
    """box = (left, top, right, bottom), right/bottom exclusive.
    Returns (cropped_buffer, new_width, new_height); cropped_buffer is a
    bytearray already carrying its own guard byte, ready to feed straight
    into blit_or()/another crop() with no extra copying."""
    left, top, right, bottom = box
    ow, oh = ctypes.c_int(), ctypes.c_int()
    src = _as_carg(_ensure_guard(packed, width, height))
    ptr = _lib.tc_crop(src, width, height, left, top, right, bottom,
                        ctypes.byref(ow), ctypes.byref(oh))
    if not ptr:
        return bytearray(1), 0, 0
    try:
        n = row_bytes(ow.value) * oh.value
        return bytearray(ctypes.string_at(ptr, n + 1)), ow.value, oh.value
    finally:
        _lib.tc_free(ptr)


def new_canvas(width: int, height: int) -> bytearray:
    """A blank (all-white) mutable 1bpp canvas, ready for blit_or()."""
    return bytearray(row_bytes(width) * height + 1)


def blit_or(dst: bytearray, dst_width: int, dst_height: int,
            src, src_width: int, src_height: int, x: int, y: int,
            angle_cw: int = 0):
    """Pastes src onto dst (from new_canvas()) at (x, y) via bitwise OR;
    mutates dst in place and clips silently at the edges.

    If angle_cw is 90/180/270, src is rotated as part of the same call --
    this avoids allocating a separate rotated buffer when you're just
    going to blit it once and throw it away (the common case: rotate a
    source page, place it on the sheet, done). src_width/src_height are
    src's dimensions BEFORE rotation, matching what read_1bit_tiff()/
    crop() returned."""
    dst_arg = (ctypes.c_char * len(dst)).from_buffer(dst)
    src_arg = _as_carg(_ensure_guard(src, src_width, src_height))
    if angle_cw % 360 == 0:
        _lib.tc_blit_or(dst_arg, dst_width, dst_height,
                         src_arg, src_width, src_height, x, y)
    else:
        _lib.tc_blit_or_rotate(dst_arg, dst_width, dst_height,
                                src_arg, src_width, src_height, x, y, angle_cw)


def blit_or_rect(dst: bytearray, dst_width: int, dst_height: int,
                 src, src_width: int, src_height: int, box, x: int, y: int,
                 angle_cw: int = 0):
    """Crop `box` (left, top, right, bottom; right/bottom exclusive) out of src,
    optionally rotate it 0/180, and OR it into dst at (x, y) in ONE native call --
    no intermediate crop/rotate buffers. Equivalent to
    crop() + blit_or(..., angle_cw=0/180), but without the temporaries."""
    if angle_cw % 360 not in (0, 180):
        raise ValueError("blit_or_rect: angle_cw must be 0 or 180")
    dst_arg = (ctypes.c_char * len(dst)).from_buffer(dst)
    src_arg = _as_carg(_ensure_guard(src, src_width, src_height))
    left, top, right, bottom = box
    _lib.tc_blit_or_rect(dst_arg, dst_width, dst_height, src_arg, src_width, src_height,
                         left, top, right, bottom, x, y, angle_cw % 360)


def invert(buf: bytearray, width: int, height: int):
    """Inverts every bit in a packed 1bpp buffer in place (toggles
    black/white). Used to normalize PhotometricInterpretation=1
    (BlackIsZero) source data without a slow Python per-byte loop."""
    arg = (ctypes.c_char * len(buf)).from_buffer(buf)
    _lib.tc_invert(arg, width, height)


def clear_pad_bits(buf: bytearray, width: int, height: int):
    """Clears the unused padding bits at the end of each row in place.
    Call after invert() on non-8-aligned widths (inverting also flips the
    don't-care padding bits, which then need re-clearing)."""
    arg = (ctypes.c_char * len(buf)).from_buffer(buf)
    _lib.tc_clear_pad_bits(arg, width, height)


def _packed_arg(packed, flat_len):
    """ctypes argument for a read-only packed buffer. bytearray -> zero-copy view;
    bytes -> passed as-is (c_char_p takes bytes natively, NO copy -- the old code copied
    the whole source image on every tile/preview call); anything else -> one copy."""
    if isinstance(packed, bytearray):
        return (ctypes.c_char * flat_len).from_buffer(packed)
    if isinstance(packed, bytes):
        if len(packed) < flat_len:
            raise ValueError(f"buffer too small: got {len(packed)} bytes, need {flat_len}")
        return packed
    return (ctypes.c_char * flat_len).from_buffer_copy(bytes(packed)[:flat_len])


def expand_region_into(out_buf, packed, src_w, src_h, sx, sy, sw, sh,
                       out_w, out_h, color=None, angle=0, with_alpha=False,
                       out_offset=0, out_stride=0):
    """Expand a packed region into a caller-owned grayscale, RGB, or RGBA buffer."""
    color_mode = color is not None
    channels = 4 if with_alpha else (3 if color_mode else 1)
    mode = 2 if with_alpha else (1 if color_mode else 0)
    if out_stride == 0:
        out_stride = out_w * channels
    if out_offset < 0 or out_stride < out_w * channels:
        raise ValueError("out_offset must be non-negative and out_stride must fit a row")
    end = out_offset + out_stride * out_h
    if end > len(out_buf):
        raise ValueError(f"out_buf too small: got {len(out_buf)} bytes, need {end}")
    if not isinstance(out_buf, bytearray):
        raise TypeError("out_buf must be a mutable bytearray")

    cr, cg, cb = color if color_mode else (0, 0, 0)
    flat_len = row_bytes(src_w) * src_h
    p_buf = _packed_arg(packed, flat_len)
    o_buf = (ctypes.c_char * len(out_buf)).from_buffer(out_buf)
    _lib.tc_expand_region_into(
        p_buf, src_w, src_h, sx, sy, sw, sh, o_buf, out_offset,
        out_w, out_h, out_stride, mode, cr, cg, cb, angle)


def expand_region(packed, src_w, src_h, sx, sy, sw, sh, out_w, out_h,
                  color=None, angle=0, with_alpha=False):
    """Nearest-neighbor expansion with crop, scale, and quarter-turn rotation.

    Returns a Pillow image: L for grayscale, RGB for color, or RGBA when
    with_alpha is true. color is an (r, g, b) tuple in RGB order.
    """
    from PIL import Image
    channels = 4 if with_alpha else (3 if color is not None else 1)
    out = bytearray(out_w * out_h * channels)
    expand_region_into(out, packed, src_w, src_h, sx, sy, sw, sh,
                       out_w, out_h, color=color, angle=angle, with_alpha=with_alpha)
    image_mode = "RGBA" if with_alpha else ("RGB" if color is not None else "L")
    return Image.frombytes(image_mode, (out_w, out_h), bytes(out))


def texturize(canvas: bytearray, width: int, height: int, min_radius: int):
    """Applies a 2x2 checkerboard AND-mask to canvas IN PLACE (for
    improved ink transfer on flexo plates), except black features smaller
    than ~2*min_radius pixels in every dimension, which are left solid
    black (protected from the mask so fine detail survives).

    min_radius: 0 disables protection (mask applied everywhere); values
    above 4 are clamped to 4. At 2400 DPI, min_radius=3 protects roughly
    the smallest ~6x6px features (~0.06x0.06mm).

    Raises MemoryError if an internal scratch buffer couldn't be allocated."""
    texturize_ex(canvas, width, height, min_radius, 0)


def texturize_ex(canvas: bytearray, width: int, height: int, min_radius: int, row_offset: int):
    """Same as texturize(), but the checkerboard pattern's phase is
    computed using (row_offset + local row) instead of just the local
    row -- needed when `canvas` is a sub-strip of a larger image (see
    streaming_canvas.py), so the pattern stays phase-correct across strip
    boundaries. row_offset=0 is exactly equivalent to texturize().
    Raises MemoryError -- see texturize()."""
    arg = (ctypes.c_char * len(canvas)).from_buffer(canvas)
    rc = _lib.tc_texturize_ex(arg, width, height, min_radius, row_offset)
    if rc != 0:
        raise MemoryError(f"texturize_ex: failed to allocate scratch buffer for a "
                           f"{width}x{height} strip (~{row_bytes(width)*height/1e6:.0f}MB).")


def clean_isolated_dots(canvas: bytearray, width: int, height: int,
                         dot_size: int, cell_size: int):
    """Erases isolated small black connected components in place: any
    component whose bounding box fits within dot_size x dot_size pixels
    AND has no other black content within cell_size pixels of it (checked
    component-to-component via real connected-component analysis, so a
    dense regular halftone screen -- where every dot has close neighbors
    by design -- is left alone, while stray single-pixel noise gets
    cleaned). Convert your physical thresholds to pixels first, e.g.:
        dot_size  = round(20 / 1000 * dpi / 25.4)   # 20 micron dot
        cell_size = round(dpi / 120)                # 120 lpi halftone cell

    Raises MemoryError if a (small, per-tile) scratch buffer couldn't be
    allocated."""
    arg = (ctypes.c_char * len(canvas)).from_buffer(canvas)
    rc = _lib.tc_clean_isolated_dots(arg, width, height, dot_size, cell_size)
    if rc != 0:
        raise MemoryError("clean_isolated_dots: failed to allocate a per-tile scratch buffer")


# ---------------------------------------------------------------------------
# CompressedTiffSource: mmap-free streaming strip decoder for bilevel TIFFs.
# Keeps the compressed file bytes (a cheap copy -- compressed data is small)
# and decodes strips on demand in L3-sized batches into CALLER-OWNED reused
# buffers. The Python twin of the C# CompressedTiffSource, on the same
# native multi-strip entries the benchmark validated.
# ---------------------------------------------------------------------------

import struct as _struct


class CompressedTiffSource:
    """Bilevel (1bpp) striped TIFF, LZW (5) / G4 (4) / Deflate (8, 32946) /
    uncompressed (1).

    Attributes: width, height, compression, rows_per_strip, strip_count,
    file_size, strip_offsets, strip_byte_counts, row_bytes.

    decode_strip_batch_into(first, last, buf) decodes strips [first..last]
    into buf (bytearray, len >= row_bytes*batch_rows+1) and returns the
    batch's row count. Photometric (min-is-white assumed for previews) is
    NOT applied here -- callers wanting BLACK==1 normalization should
    invert() themselves if their files need it.
    """

    def __init__(self, path):
        with open(path, "rb") as f:
            self._filedata = f.read()
        self.file_size = len(self._filedata)

        if self._filedata[0:2] not in (b"II", b"MM"):
            raise ValueError(f"Not a TIFF (bad byte order): {path}")
        endian = "<" if self._filedata[0:2] == b"II" else ">"
        magic = _struct.unpack_from(endian + "H", self._filedata, 2)[0]
        if magic != 42:
            raise ValueError(f"BigTIFF/unknown magic {magic}: {path}")

        ifd_off = _struct.unpack_from(endian + "I", self._filedata, 4)[0]
        n_entries = _struct.unpack_from(endian + "H", self._filedata, ifd_off)[0]

        tags = {}
        for i in range(n_entries):
            e = ifd_off + 2 + i * 12
            tag, typ, count = _struct.unpack_from(endian + "HHI", self._filedata, e)
            fmt = "H" if typ == 3 else ("I" if typ == 4 else None)
            if fmt is None:
                continue
            if count == 1:
                vals = [_struct.unpack_from(endian + fmt, self._filedata, e + 8)[0]]
            else:
                ptr = _struct.unpack_from(endian + "I", self._filedata, e + 8)[0]
                vals = list(_struct.unpack_from(endian + f"{count}{fmt}", self._filedata, ptr))
            tags[tag] = vals

        self.width = tags[256][0]
        self.height = tags[257][0]
        self.compression = tags.get(259, [1])[0]
        photometric = tags.get(262, [0])[0]
        fill_order = tags.get(266, [1])[0]
        if tags.get(258, [1])[0] != 1 or tags.get(277, [1])[0] != 1:
            raise ValueError(f"Only bilevel TIFFs supported: {path}")
        if 273 not in tags:
            raise ValueError(f"Tiled TIFF not supported: {path}")
        if self.compression not in (1, 4, 5, 8, 32946):
            raise ValueError(f"Unsupported compression {self.compression}: {path}")
        if fill_order != 1:
            raise ValueError(f"FillOrder=2 not supported by the streaming path: {path}")

        # Predictor=2 (horizontal differencing) is legal TIFF but is only
        # ever used for continuous-tone (8/16-bit) images; on 1bpp bilevel
        # data it is virtually never present. Reject rather than silently
        # decode byte-delta'd bits as packed pixels.
        predictor = tags.get(317, [1])[0]
        if predictor not in (1, None):
            raise ValueError(f"Predictor={predictor} not supported for bilevel TIFF: {path}")

        self.strip_offsets, self.strip_byte_counts, self.rows_per_strip = _normalize_strip_tables(
            tags[273], tags.get(279, ()), tags.get(278, [self.height])[0], self.height)
        for offset, count in zip(self.strip_offsets, self.strip_byte_counts):
            if count <= 0 or offset + count > self.file_size:
                raise ValueError("TIFF strip is outside the file or has an invalid byte count")
        self.row_bytes = row_bytes(self.width)
        self.strip_count = len(self.strip_offsets)

        # Photometric 1 (BlackIsZero): previews expect bit==1 => BLACK,
        # so remember to invert. Applied per batch on decode.
        self._invert = (photometric == 1)

    # -- strip geometry --------------------------------------------------

    def strip_start_row(self, i):
        return i * self.rows_per_strip

    def strip_row_count(self, i):
        start = self.strip_start_row(i)
        return max(0, min(self.rows_per_strip, self.height - start))

    def _batch_rows(self, first, last):
        return (self.strip_start_row(last) + self.strip_row_count(last)
                - self.strip_start_row(first))

    # -- decode ----------------------------------------------------------

    def decode_strip_batch_into(self, first, last, buf):
        """Decodes strips [first..last] inclusive into buf. buf must be a
        bytearray of at least row_bytes*rows+1 (guard byte). Returns rows,
        or 0 for an empty range. Zero-fills nothing: the native entry
        defines every covered row (failed strips decode to white)."""
        n = last - first + 1
        if n <= 0:
            return 0
        if first < 0 or last >= self.strip_count:
            raise IndexError("strip batch is outside the image")
        rows = self._batch_rows(first, last)
        if rows <= 0:
            return 0
        need = self.row_bytes * rows
        if len(buf) < need + 1:
            raise ValueError(f"decode_strip_batch_into: buffer too small "
                             f"({len(buf)} < {need + 1})")

        if self.compression == 1:
            pos = 0
            for i in range(first, last + 1):
                h = self.strip_row_count(i)
                cnt = min(self.strip_byte_counts[i], self.row_bytes * h)
                chunk = self._filedata[self.strip_offsets[i]:
                                       self.strip_offsets[i] + cnt]
                buf[pos:pos + len(chunk)] = chunk
                if len(chunk) < self.row_bytes * h:
                    buf[pos + len(chunk):pos + self.row_bytes * h] = \
                        b"\x00" * (self.row_bytes * h - len(chunk))
                pos += self.row_bytes * h
        else:
            off_arr = _to_uint32_array(self.strip_offsets[first:first + n])
            cnt_arr = _to_uint32_array(self.strip_byte_counts[first:first + n])
            out_buf = (ctypes.c_char * (need + 1)).from_buffer(buf)
            failed = ctypes.c_int(-1)
            if self.compression == 5:
                rc = _lib.tc_lzw_decompress_strips(
                    self._filedata, self.file_size, off_arr, cnt_arr, n,
                    self.rows_per_strip, self.width, rows,
                    out_buf, 1, ctypes.byref(failed))
            elif self.compression in (8, 32946):
                rc = _lib.tc_deflate_decompress_strips(
                    self._filedata, self.file_size, off_arr, cnt_arr, n,
                    self.rows_per_strip, self.width, rows,
                    out_buf, ctypes.byref(failed))
            else:  # compression == 4 (G4)
                rc = _lib.tc_g4_decompress_strips(
                    self._filedata, self.file_size, off_arr, cnt_arr, n,
                    self.rows_per_strip, self.width, rows,
                    out_buf, ctypes.byref(failed))
            if rc != 0:
                raise RuntimeError(f"decode_strip_batch_into failed at "
                                   f"strip {failed.value}")

        if self._invert:
            invert(buf, self.width, rows)
            clear_pad_bits(buf, self.width, rows)

        buf[need] = 0  # guard byte
        return rows

    def iter_batches(self, budget_bytes=2 * 1024 * 1024):
        """Yields (start_row, rows, batch_buffer) over the whole image in
        L3-sized batches into ONE reused buffer (decode-benchmark lesson:
        reused output buffers stay cache-resident, 1.1-4x faster). The
        buffer is the SAME object every iteration -- consume before next."""
        max_rows = max(self.rows_per_strip,
                       budget_bytes // max(1, self.row_bytes))
        buf = bytearray(self.row_bytes * max_rows + 1)
        strip = 0
        while strip < self.strip_count:
            first = strip
            acc = 0
            while strip < self.strip_count:
                rows_in = self.strip_row_count(strip)
                if acc > 0 and acc + rows_in > max_rows:
                    break
                acc += rows_in
                strip += 1
            last = strip - 1
            rows = self.decode_strip_batch_into(first, last, buf)
            if rows > 0:
                yield self.strip_start_row(first), rows, buf

    def decode_all(self):
        """Whole-file packed decode (for callers that really need the full
        1bpp image, e.g. the NN tile path). Returns bytes with guard byte."""
        total = self.row_bytes * self.height
        out = bytearray(total + 1)
        pos = 0
        for start_row, rows, buf in self.iter_batches():
            n = self.row_bytes * rows
            out[pos:pos + n] = buf[:n]
            pos += n
        return bytes(out)

    def close(self):
        """No-op (bytes copy, no OS handles). LRU pools may call it."""
        self._filedata = b""


def decode_strip_batch_all_into(src):
    """Convenience: full packed decode via a CompressedTiffSource.
    Returns (packed_bytes, width, height)."""
    return src.decode_all(), src.width, src.height

def _output_rows(ct, rows_per_strip):
    rows = ct.rows_per_strip if rows_per_strip is None else rows_per_strip
    if type(rows) is not int or rows <= 0 or not 0 < ct.height <= 0x7fffffff:
        raise ValueError("Invalid strip or image height")
    return min(rows, ct.height)


def _reader_blocks(ct, rows_per_strip=None):
    """Pointer is valid only until the next iteration or close."""
    data = ct.filedata
    w, h, rows = ct.width, ct.height, min(ct.height, ct.rows_per_strip)
    if (ct.fill_order != 1 or ct.compression not in (4, 5, 8, 32946) or
            not isinstance(data, bytes) or not 0 < w <= 0x7ffffff8 or not 0 < rows <= 0x7fffffff):
        raise ValueError("Expected packed immutable strips with FillOrder=1")
    if len(ct.strip_offsets) != (h + rows - 1) // rows or len(ct.strip_byte_counts) != len(ct.strip_offsets):
        raise ValueError("Invalid strip table")
    target = _output_rows(ct, rows_per_strip)
    if target != rows:
        take = _lib.tc_strip_reader_take
        take.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                         ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int)]
        take.restype = ctypes.c_int
        produced = ctypes.c_int()
    reader = _lib.tc_strip_reader_create(ct.compression, data, len(data), w, rows)
    if not reader:
        raise RuntimeError("Cannot create strip reader")
    pixels = ctypes.c_void_p()
    try:
        for i, (off, count) in enumerate(zip(ct.strip_offsets, ct.strip_byte_counts)):
            if not (0 <= off <= 0xffffffff and 0 < count <= 0xffffffff and off + count <= len(data)):
                raise ValueError(f"Bad offset or length at strip {i}")
            n = min(rows, h - i * rows)
            hit = _lib.tc_strip_reader_read(reader, off, count, n, ctypes.byref(pixels))
            if hit < 0:
                raise ValueError(f"Cannot decode strip {i}")
            if target == rows:
                yield pixels, n, bool(hit)
                continue
            final = i + 1 == len(ct.strip_offsets)
            while True:
                result = take(reader, target, final, ctypes.byref(pixels), ctypes.byref(produced))
                if result == 2:
                    break
                if result < 0:
                    raise ValueError(f"Cannot re-cut strip {i}")
                yield pixels, produced.value, bool(result)
    finally:
        _lib.tc_strip_reader_destroy(reader)


def _encode_pixels(pixels, w, n, codec, level):
    src = ctypes.cast(pixels, ctypes.c_char_p)
    ptr, size = ctypes.POINTER(ctypes.c_uint8)(), ctypes.c_size_t()
    dst = ctypes.byref(ptr), ctypes.byref(size)
    length = ((w + 7) // 8) * n
    if codec == "g4":
        rc = _lib.tc_g4_compress(src, w, n, *dst)
    elif codec == "lzw":
        rc = _lib.tc_lzw_compress(src, length, *dst)
    else:
        rc = _lib.tc_deflate_compress(src, length, level, *dst)
    if rc:
        raise RuntimeError("Cannot compress strip")
    try:
        return ctypes.string_at(ptr, size.value)
    finally:
        _lib.tc_free(ptr)


def iter_transcoded_strips(ct, compression, level=9, *, rows_per_strip=None):
    """Yield compressed strips in raw polarity. By default keep the source layout.
    Set rows_per_strip to split or join strips using one extra output buffer.

    Input is a CompressedTIFF with FillOrder=1 and no predictor. The caller
    carries over PhotometricInterpretation. No pixel transformations are applied.
    Repeated input returns the same immutable output object.
    """
    codec = compression.lower()
    if codec not in ("lzw", "g4", "deflate") or not 0 <= level <= 10:
        raise ValueError("Invalid output codec or compression level")
    previous = None
    width = ct.width
    for pixels, n, same in _reader_blocks(ct, rows_per_strip):
        if not same:
            previous = _encode_pixels(pixels, width, n, codec, level)
        yield previous
