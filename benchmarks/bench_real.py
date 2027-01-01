#!/usr/bin/env python3
r"""
bench_real.py -- benchmark trusted stripped TIFFs with tiffcodec.

Default: one table, best-of-N codec times, no file I/O. For packed bilevel
data compare direct strip decode with native reader reuse on repeated strips.
Reuse is the fraction of all rows actually skipped by the selected decoder.
Size includes every strip payload, including duplicates. Original repeats share one immutable buffer when strip boundaries match.
After re-cutting, the timed encoder checks one source period before skipping redundant comparisons. Layout selection and verification are outside it.
--rps N fixes strip height. --fixed uses the old per-codec targets.
--details adds the original-input and full-raster diagnostics.
Stream uses the original source layout, without loading a decoded raster.
Classic decodes every input strip, reader skips repeated decode, reuse
also skips repeated encoding or counting. All A/B times are medians.
The source stays compressed in RAM. Timings exclude disk I/O.

MEMORY NOTE: Pillow's mode "1" keeps ONE BYTE PER PIXEL, not packed bits,
so its footprint is width*height bytes -- 8x the packed size. A 75307^2
image needs 5.7 GB per copy. The benchmark closes each image before opening
the next, so peak is 1x width*height. Pillow is gated by PIXEL COUNT
(--max-pillow-px), and source tags are read without ever calling load().
The repeat A/B adds ONE packed raster, freed before Pillow runs; it is
gated by --repeat-ab-max-mb.

python bench_real.py file.tif --no-pillow
python bench_real.py .. --stream-only --ops --runs 6
python bench_real.py file.tif --stream-only --stream-target G4
python bench_real.py *.tif --no-stream --no-repeat-ab
"""

import os
import sys
import io
import time
import ctypes
import argparse
import glob
import statistics
import subprocess
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from python import tiffcodec, CompressedTIFF, strip_pipeline as pipeline_api
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
# Separate ctypes function objects: this script uses void* outputs, the
# production Python bindings use unsigned char** for the same exports.
_lib = ctypes.CDLL(tiffcodec._lib._name)
_memcmp = ctypes.CDLL("msvcrt" if os.name == "nt" else None).memcmp
_memcmp.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
_memcmp.restype = ctypes.c_int


def _export(*names):
    for n in names:
        try:
            return getattr(_lib, n)
        except AttributeError:
            continue
    raise AttributeError(f"none of {names} exported by {getattr(_lib, '_name', '?')}")


# ================================================================
# Native entry points
# ================================================================
_lzw_compress = _export("tc_lzw_compress", "lzw_compress")
_lzw_compress.restype = ctypes.c_int
_lzw_compress.argtypes = [ctypes.c_char_p, ctypes.c_size_t,
                          ctypes.POINTER(ctypes.c_void_p),
                          ctypes.POINTER(ctypes.c_size_t)]

_lzw_decompress = _export("tc_lzw_decompress_ex", "lzw_decompress_ex")
_lzw_decompress.restype = ctypes.c_int64
_lzw_decompress.argtypes = [ctypes.c_char_p, ctypes.c_size_t,
                            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]

_lzw_one_strip = _export("tc_lzw_decompress_one_strip", "lzw_decompress_one_strip")
_lzw_one_strip.restype = ctypes.c_int
_lzw_one_strip.argtypes = [ctypes.c_char_p, ctypes.c_size_t,
                           ctypes.c_uint32, ctypes.c_uint32,
                           ctypes.c_int, ctypes.c_int,
                           ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]

_batch = _lib.tc_decompress_strips_checked
_batch.restype = ctypes.c_int
_batch.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t,
                   ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
                   ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
                   ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                   ctypes.c_size_t, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]

_g4_compress = _export("tc_g4_compress", "g4_compress")
_g4_compress.restype = ctypes.c_int
_g4_compress.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
                         ctypes.POINTER(ctypes.c_void_p),
                         ctypes.POINTER(ctypes.c_size_t)]

_g4_decompress = _export("tc_g4_decompress", "g4_decompress")
_g4_decompress.restype = ctypes.c_int
_g4_decompress.argtypes = [ctypes.c_char_p, ctypes.c_size_t,
                           ctypes.c_int, ctypes.c_int, ctypes.c_void_p]

_deflate_compress = _export("tc_deflate_compress", "deflate_compress")
_deflate_compress.restype = ctypes.c_int
_deflate_compress.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int,
                              ctypes.POINTER(ctypes.c_void_p),
                              ctypes.POINTER(ctypes.c_size_t)]

_deflate_decompress = _export("tc_deflate_decompress_ex", "deflate_decompress_ex")
_deflate_decompress.restype = ctypes.c_int64
_deflate_decompress.argtypes = [ctypes.c_char_p, ctypes.c_size_t,
                                ctypes.c_void_p, ctypes.c_size_t]

_deflate_one_strip = _export("tc_deflate_decompress_one_strip", "deflate_decompress_one_strip")
_deflate_one_strip.restype = ctypes.c_int
_deflate_one_strip.argtypes = [ctypes.c_char_p, ctypes.c_size_t,
                               ctypes.c_uint32, ctypes.c_uint32,
                               ctypes.c_int, ctypes.c_int, ctypes.c_void_p]

_tc_free = _export("tc_free")
_tc_free.restype = None
_tc_free.argtypes = [ctypes.c_void_p]


def build_info():
    for name in ("deflate_build_info", "tc_deflate_build_info"):
        try:
            f = getattr(_lib, name)
            f.restype = ctypes.c_char_p
            f.argtypes = []
            return f().decode("utf-8", "replace")
        except (AttributeError, OSError):
            continue
    return "build stamp not exported"


# ================================================================
# libdeflate (optional Deflate reference)
# ================================================================
def load_libdeflate(hint=None):
    cands = [hint] if hint else []
    here = os.path.dirname(os.path.abspath(__file__))
    for base in (here, os.path.join(here, ".."), os.path.join(here, "..", "build"), os.getcwd()):
        for nm in ("libdeflate.dll", "libdeflate.so", "libdeflate.dylib"):
            cands.append(os.path.join(base, nm))
    cands += ["libdeflate.dll", "libdeflate.so", "libdeflate.dylib"]

    for c in cands:
        try:
            lib = ctypes.CDLL(c)
            lib.libdeflate_alloc_compressor
        except (OSError, AttributeError):
            continue

        lib.libdeflate_alloc_compressor.restype = ctypes.c_void_p
        lib.libdeflate_alloc_compressor.argtypes = [ctypes.c_int]
        lib.libdeflate_free_compressor.restype = None
        lib.libdeflate_free_compressor.argtypes = [ctypes.c_void_p]
        lib.libdeflate_zlib_compress.restype = ctypes.c_size_t
        lib.libdeflate_zlib_compress.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                                                 ctypes.c_void_p, ctypes.c_size_t]
        lib.libdeflate_alloc_decompressor.restype = ctypes.c_void_p
        lib.libdeflate_alloc_decompressor.argtypes = []
        lib.libdeflate_free_decompressor.restype = None
        lib.libdeflate_free_decompressor.argtypes = [ctypes.c_void_p]
        lib.libdeflate_zlib_decompress.restype = ctypes.c_int
        lib.libdeflate_zlib_decompress.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                                                   ctypes.c_void_p, ctypes.c_size_t,
                                                   ctypes.POINTER(ctypes.c_size_t)]
        try:
            lib.libdeflate_zlib_compress_bound.restype = ctypes.c_size_t
            lib.libdeflate_zlib_compress_bound.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            bound = lib.libdeflate_zlib_compress_bound
        except AttributeError:
            lib.libdeflate_deflate_compress_bound.restype = ctypes.c_size_t
            lib.libdeflate_deflate_compress_bound.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            bound = lambda ctx, n: lib.libdeflate_deflate_compress_bound(ctx, n) + 64
        return lib, c, bound

    return None, None, None


# ================================================================
# TIFF metadata -- tags only, NEVER load()
# ================================================================
COMP_NAME = {1: "Raw", 4: "G4", 5: "LZW", 8: "Deflate", 32946: "Deflate"}


def get_strip_info(path):
    with open(path, "rb") as f:
        filedata = f.read()
    # Image.open reads the IFD lazily; size/mode/tag_v2 are available without
    # decoding a single pixel. load() here would allocate width*height BYTES
    # (Pillow mode "1" is one byte per pixel) -- 7.6 GB on the largest sheet.
    with Image.open(path) as img:
        width, height = img.size
        mode = img.mode
        tag = img.tag_v2
        compression = int(tag.get(259, 1))
        rps = min(height, int(tag.get(278, height)))
        photo = int(tag.get(262, 0))
        if (int(tag.get(266, 1)) != 1 or int(tag.get(317, 1)) != 1 or
                photo not in (0, 1) or int(tag.get(277, 1)) != 1):
            raise ValueError("need FillOrder=1, Predictor=1 and bilevel/grayscale polarity")
        offsets = tag.get(273)
        counts = tag.get(279)
        if offsets is None:
            raise ValueError("not a strip-based TIFF (no StripOffsets)")
        if isinstance(offsets, int):
            offsets = (offsets,)
        if isinstance(counts, int):
            counts = (counts,)
    if (rps < 1 or width < 1 or height > 0x7fffffff or width > 0x7ffffff8 or
            len(offsets) != (height+rps-1)//rps or len(counts) != len(offsets)):
        raise ValueError("invalid dimensions or strip count")
    for off, count in zip(offsets, counts):
        if not (0 <= off <= 0xffffffff and 0 < count <= 0xffffffff and off+count <= len(filedata)):
            raise ValueError("invalid strip offset or length")
    return filedata, list(offsets), list(counts), rps, width, height, compression, mode, photo


def row_bytes_of(width, mode):
    return (width + 7) // 8 if mode == "1" else width


# ================================================================
# Source decode -- UNTIMED, uses the FILE'S OWN rows-per-strip
# ================================================================
def read_source(ct):
    """Preserve native repeat flags across preparation, including pad cleanup."""
    strips = []
    elapsed = 0.0
    pad = (-ct.width) % 8
    start = time.perf_counter()
    for ptr, rows, same in tiffcodec._reader_blocks(ct):
        elapsed += time.perf_counter() - start
        if not same:
            data = ctypes.string_at(ptr, rows * ct.row_bytes)
            if pad:
                clean = bytearray(data)
                for k in range(ct.row_bytes - 1, len(clean), ct.row_bytes):
                    clean[k] &= (255 << pad) & 255
                data = bytes(clean)
        strips.append((data, rows))
        start = time.perf_counter()
    return strips, elapsed


def decode_source(filedata, offsets, counts, rps, width, height, compression, mode):
    rb = row_bytes_of(width, mode)
    fsz = len(filedata)
    strips = []
    max_cap = rb * rps
    buf = ctypes.create_string_buffer(max_cap)      # ONE buffer, reused across strips
    ptr = ctypes.cast(buf, ctypes.c_void_p)
    scratch = ctypes.create_string_buffer(max_cap)
    sptr = ctypes.cast(scratch, ctypes.c_void_p)

    pad = (8 - (width % 8)) % 8 if mode == "1" else 0
    mv = memoryview(buf).cast('B') if pad else None
    mask = (0xFF << pad) & 0xFF if pad else 0xFF

    t_dec = 0.0
    y = 0
    for i in range(len(offsets)):
        rows = min(rps, height - y)
        if rows <= 0:
            break
        cap = rb * rows
        off, cnt = offsets[i], counts[i]
        if off > fsz or cnt > fsz - off:
            raise RuntimeError(f"strip {i} lies outside the file")

        t0 = time.perf_counter()
        if compression == 1:
            if cnt < cap:
                raise ValueError("short raw strip")
            ctypes.memmove(ptr, filedata[off:off + cap], cap)
        elif compression == 5:
            if _lzw_one_strip(filedata, fsz, off, cnt, width, rows, ptr, 1, sptr) != 0:
                raise RuntimeError(f"LZW source strip {i} failed")
        elif compression == 4:
            if _g4_decompress(filedata[off:off + cnt], cnt, width, rows, ptr) != 0:
                raise RuntimeError(f"G4 source strip {i} failed")
        elif compression in (8, 32946):
            if _deflate_one_strip(filedata, fsz, off, cnt, width, rows, ptr) != 0:
                raise RuntimeError(f"Deflate source strip {i} failed")
        else:
            raise RuntimeError(f"unsupported source compression {compression}")
        t_dec += time.perf_counter() - t0

        # Normalize pad bits IN PLACE: one byte per row, no full-buffer copies.
        if pad:
            for k in range(rb - 1, cap, rb):
                mv[k] &= mask

        strips.append((ctypes.string_at(ptr, cap), rows))   # the one unavoidable copy
        y += rows

    if y < height:
        raise RuntimeError(f"strip layout covers {y} of {height} rows")
    return strips, t_dec


# Per-codec target strip size. The source file's RowsPerStrip is a property of
# how THAT file was written, not of what a codec wants; a pathological value
# (Plashka's 20) makes per-strip overhead dominate the compressed size. Each
# codec re-chunks the raw bits to its own target; the reference implementations
# are forced to the same rps so the comparison stays engine-vs-engine.
#   LZW    : no per-strip stream header            -> modest strips are fine
#   Deflate: one zlib stream per strip + context   -> larger
#   G4     : fixed first-row-against-white cost    -> largest strips
STRIP_TARGET_KB = {"LZW": 4096, "Deflate": 1024, "G4": 4096}


def preferred_rps(codec, width, height, rb, override=0):
    if override > 0:
        return min(override, height)
    target = STRIP_TARGET_KB.get(codec, 1024) * 1024
    return max(1, min(target // rb, height))


def chunk_raw(raw, width, mode, rps, known=()):
    """Slice one packed buffer into (bytes, rows) strips.
    Returns copies (slices), not views -- the 2x peak memory is the price
    of readable timing without bytes() conversions inside the timed loop."""
    rb = row_bytes_of(width, mode)
    out, off, total = [], 0, len(raw)
    while off < total:
        n = min(rps * rb, total - off)
        # Only identical boundaries can carry the source reader's flag.
        if len(out) < len(known) and known[len(out)]:
            out.append(out[-1])
        else:
            out.append((raw[off:off + n], n // rb))
        off += n
    return out


def _detect_rawmode(im, width, mode, strips):
    """Pillow's in-memory polarity for mode "1" depends on the source file's
    PhotometricInterpretation: MinIsWhite (0) is inverted on load, MinIsBlack (1)
    is not. Our decoders hand back the bits exactly as stored, so the packed
    convention that matches them must be detected rather than assumed."""
    if mode != "1":
        return "L"
    data, rows = strips[0]
    for rm in ("1", "1;I", "1;R", "1;IR"):
        try:
            if im.crop((0, 0, width, rows)).tobytes("raw", rm) == data:
                return rm
        except Exception:
            continue
    return None


# ================================================================
# Our codecs
# ================================================================
def ours_compress(codec, data, width, rows, level):
    """Compress one strip. data is already bytes (from chunk_raw)."""
    p, n = ctypes.c_void_p(), ctypes.c_size_t()
    if codec == "LZW":
        rc = _lzw_compress(data, len(data), ctypes.byref(p), ctypes.byref(n))
    elif codec == "G4":
        rc = _g4_compress(data, width, rows, ctypes.byref(p), ctypes.byref(n))
    else:
        rc = _deflate_compress(data, len(data), level, ctypes.byref(p), ctypes.byref(n))
    if rc != 0 or not p.value:
        raise RuntimeError(f"{codec} compress failed (rc={rc})")
    out = ctypes.string_at(p, n.value)
    _tc_free(p)
    return out


def ours_decompress(codec, comp, ptr, cap, width, rows):
    if codec == "LZW":
        return _lzw_decompress(comp, len(comp), ptr, cap, 1)
    if codec == "G4":
        return cap if _g4_decompress(comp, len(comp), width, rows, ptr) == 0 else -1
    return _deflate_decompress(comp, len(comp), ptr, cap)


def peak_rss():
    """OS high-water mark, including native allocations and transient buffers."""
    if os.name != "nt":
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak if sys.platform == "darwin" else peak * 1024

    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_uint32), ("faults", ctypes.c_uint32),
                    ("peak_rss", ctypes.c_size_t), ("rest", ctypes.c_size_t * 7)]

    query = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
    query.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_uint32]
    query.restype = ctypes.c_int
    stats = Counters()
    stats.cb = ctypes.sizeof(stats)
    if not query(-1, ctypes.byref(stats), stats.cb):  # current process pseudo-handle
        raise ctypes.WinError(ctypes.get_last_error())
    return stats.peak_rss


def memory_worker():
    """Decode only the selected layout and method, in a fresh interpreter."""
    stream = sys.stdin.buffer
    codec, impl, w, h, mode, rps, hits, threads, hint, counts = json.loads(stream.readline())
    tiffcodec.set_num_threads(threads)
    rb = row_bytes_of(w, mode)

    def read_exact(n):
        data = stream.read(n)
        if len(data) != n:
            raise EOFError("short memory probe input")
        return data

    if impl == "Pillow":
        blob = read_exact(counts[0])
        with Image.open(io.BytesIO(blob)) as img:
            img.load()
    elif hits:
        offsets, pos = [], 0
        for n in counts:
            offsets.append(pos)
            pos += n
        tag = {"LZW": 5, "G4": 4, "Deflate": 8}[codec]
        ct = CompressedTIFF(read_exact(pos), w, h, tag, 0, offsets, counts, rps, 1)
        if sum(rows for _, rows, same in tiffcodec._reader_blocks(ct) if same) != hits:
            raise RuntimeError("memory probe reader mismatch")
    else:
        comp = [read_exact(n) for n in counts]
        buf = ctypes.create_string_buffer(rb * rps)
        ptr = ctypes.addressof(buf)
        ctx = None
        if impl == "libdeflate":
            lib = load_libdeflate(hint)[0]
            ctx = lib.libdeflate_alloc_decompressor()
            if not ctx:
                raise MemoryError("libdeflate")
            actual = ctypes.c_size_t()
        try:
            for i, data in enumerate(comp):
                rows = min(rps, h - i*rps)
                cap = rows * rb
                if ctx:
                    rc = lib.libdeflate_zlib_decompress(ctx, data, len(data), ptr, cap, ctypes.byref(actual))
                    if rc or actual.value != cap:
                        raise ValueError("libdeflate probe failed")
                elif ours_decompress(codec, data, ptr, cap, w, rows) != cap:
                    raise ValueError("strip probe failed")
        finally:
            if ctx:
                lib.libdeflate_free_decompressor(ctx)
    print(peak_rss())


def measure_peak(payloads, codec, impl, width, height, mode, rps, hits, threads, hint):
    header = [codec, impl, width, height, mode, rps, hits, threads, hint, list(map(len, payloads))]
    # A pipe keeps input out of the filesystem. Do not join the strips in the parent.
    with subprocess.Popen([sys.executable, os.path.abspath(__file__), "--memory-worker"],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        with proc.stdin:
            proc.stdin.write((json.dumps(header) + "\n").encode())
            for payload in payloads:
                proc.stdin.write(payload)
        result = proc.stdout.read()
        if proc.wait():
            raise RuntimeError("memory worker failed")
    return int(result) / (1 << 20)


def layout_candidate(raw, rb, height, base, source):
    """Shortlist one alternative. Samples only rank layouts, never prove equality."""
    sizes = {base, source, *(max(1, (k << 10) // rb) for k in (128, 256, 512, 1024, 2048, 4096))}
    def score(rows):
        span = rows * rb
        count = height // rows
        if count < 2 or span < 65536:
            return 0
        # Probe up to 256 adjacent pairs across the entire sheet.
        probes = min(count - 1, 256)
        step = max(1, span // 32)
        matches = 0
        for k in range(probes):
            pos = (1 + k * (count - 1) // probes) * span
            if raw[pos-span:pos:step] == raw[pos:pos+span:step]:
                matches += 1
        # Prefer fewer Python/native calls for comparable amounts of skipped work.
        return matches * (count-1) * span / probes - count * 16384

    scores = {rows: score(rows) for rows in sorted(sizes)}
    best = max(scores, key=scores.get)
    return best if scores[best] > max(0, scores[base]) else base


def repeat_windows(known, src, dst):
    """Output pairs contained entirely inside one run of identical input strips."""
    if not known or src == dst:
        return {}
    windows = {}
    i = 1
    while i < len(known):
        if not known[i]:
            i += 1
            continue
        start = (i - 1) * src
        while i < len(known) and known[i]:
            i += 1
        # Both the previous and current output must be full strips inside the run.
        first = (start + dst - 1) // dst + 1
        stop = i * src // dst
        checks = 0 if dst % src == 0 else (src + dst - 1) // dst
        if first + checks < stop:
            windows[first] = (first + checks, stop)
    return windows


def encode_reused(strips, windows, compress):
    output = []
    previous = None
    calls = compared = 0
    proven_from = stop = 0
    for i, (data, rows) in enumerate(strips):
        if i in windows:
            proven_from, stop = windows[i]
        # Adjacent comparisons test pixels a fixed distance apart. Inside a
        # periodic run, one full source period covers every possible phase.
        same = proven_from <= i < stop or data is previous
        if not same and previous is not None and len(data) == len(previous):
            compared += 1
            same = data == previous
        if not same:
            stop = 0  # a failed comparison invalidates the entire shortcut
            payload = compress(data, rows)
            calls += 1
        output.append(payload)
        previous = data
    return output, calls, compared


def bench_ours(codec, strips, width, mode, level, runs, known=(), src=1, trace=False):
    rb = row_bytes_of(width, mode)
    height = sum(r for _, r in strips)
    buf = ctypes.create_string_buffer(rb * strips[0][1])
    ptr = ctypes.addressof(buf)

    windows = repeat_windows(known, src, strips[0][1])

    def compress(data, rows):
        return ours_compress(codec, data, width, rows, level)

    def encode():
        output = [compress(d, r) for d, r in strips]
        return output, len(output), 0

    def encode_repeats():
        return encode_reused(strips, windows, compress)

    # bytes equality short-circuits on a shared source buffer. For new
    # boundaries it charges exact comparisons to the encoder.
    repeats = mode == "1" and any(a[0] == b[0] for a, b in zip(strips, strips[1:]))
    comp, _, _ = encode()
    if repeats and encode_repeats()[0] != comp:
        raise ValueError("encoder reuse mismatch")
    size = sum(map(len, comp))

    def direct(check=False):
        for (data, rows), c in zip(strips, comp):
            cap = rb * rows
            if ours_decompress(codec, c, ptr, cap, width, rows) != cap:
                raise RuntimeError(f"{codec} decode length mismatch")
            if check and _memcmp(ptr, data, cap):
                raise ValueError("direct decode mismatch")

    direct(True)
    encoders, decoders = [encode], [direct]
    reused = 0
    if repeats:
        encoders.append(encode_repeats)
        offsets, counts, pos = [], [], 0
        for c in comp:
            offsets.append(pos)
            counts.append(len(c))
            pos += len(c)
        tag = {"LZW": 5, "G4": 4, "Deflate": 8}[codec]
        ct = CompressedTIFF(b"".join(comp), width, height, tag, 0,
                            offsets, counts, strips[0][1], 1)
        for (data, rows), (pixel, actual, hit) in zip(strips, tiffcodec._reader_blocks(ct), strict=True):
            if actual != rows or _memcmp(pixel, data, len(data)):
                raise ValueError("reader decode mismatch")
            if hit:
                reused += rows

        def reader():
            for _ in tiffcodec._reader_blocks(ct):
                pass
        decoders.append(reader)

    def fastest(methods):
        timings = [[] for _ in methods]
        stats = {}
        for i in range(runs):
            for j in range(len(methods)):
                k = (i+j) % len(methods)
                start = time.perf_counter()
                result = methods[k]()
                timings[k].append(time.perf_counter() - start)
                if result is not None:
                    stats[k] = result[1:]
                del result
        winner = min(range(len(methods)), key=lambda k: statistics.median(timings[k]))
        if trace and stats:
            for k, (calls, comparisons) in stats.items():
                timing = 1000 * statistics.median(timings[k])
                print(f"  {codec} rps={strips[0][1]} {'reuse' if k else 'direct'} "
                      f"calls={calls}/{len(strips)} raw comparisons={comparisons} "
                      f"median={timing:.3f} ms{' *' if k == winner else ''}")
        return winner, min(timings[winner]), statistics.median(timings[winner])

    _, enc, _ = fastest(encoders)
    use_reader, dec, median = fastest(decoders)
    return (enc, dec, size, "OK"), (reused if use_reader else 0), median, comp


# ================================================================
# Decode the re-encoded streams into one full packed raster.
def bench_full(codec, strips, comp, width, runs):
    height = sum(rows for _, rows in strips)
    rb = (width + 7) // 8
    total = rb * height
    rps = strips[0][1]
    tag = {"LZW": 5, "G4": 4, "Deflate": 8}[codec]

    # Census. tc_strip_remember gates on: total >= 32 MiB, size >= 64 KiB,
    # count > 0, size/count >= 8. Noisy strips are deliberately never cached,
    # so `eligible` can be 0 while `dup` is large -- that is the zero-cost
    # case, not a failure.
    gate_total = total >= (32 << 20)
    dup = eligible = 0
    for i in range(1, len(comp)):
        if strips[i][1] != strips[i - 1][1] or comp[i] != comp[i - 1]:
            continue
        dup += 1
        size = rb * strips[i][1]
        cnt = len(comp[i])
        if gate_total and size >= (64 << 10) and cnt and size // cnt >= 8:
            eligible += 1

    # Synthetic in-memory file: concatenated strips, even-aligned exactly like
    # lzw_compress_strips_parallel_ex output. Offsets are relative to blob.
    parts, offs, counts, pos = [], [], [], 0
    for c in comp:
        offs.append(pos)
        counts.append(len(c))
        parts.append(c)
        pos += len(c)
        if pos & 1:
            parts.append(b"\x00")
            pos += 1
    if pos > 0xffffffff:
        raise ValueError("packed strip stream exceeds 32-bit offsets")
    blob = b"".join(parts)
    del parts
    offs_a = (ctypes.c_uint32 * len(comp))(*offs)
    cnts_a = (ctypes.c_uint32 * len(comp))(*counts)

    out = ctypes.create_string_buffer(total)
    base = ctypes.addressof(out)
    fail = ctypes.c_int(-1)

    def verify(tag):
        y = 0
        for data, rows in strips:
            cap = rb * rows
            if _memcmp(base + y, data, cap):      # no full-raster copy
                raise RuntimeError(f"{tag} verify MISMATCH")
            y += cap

    def run_loop():
        y = 0
        for (_, rows), c in zip(strips, comp):
            cap = rb * rows
            if ours_decompress(codec, c, base + y, cap, width, rows) != cap:
                raise RuntimeError("loop decode length mismatch")
            y += cap

    def run_batch():
        rc = _batch(tag, blob, len(blob), offs_a, len(comp), cnts_a, len(comp),
                    rps, width, height, base, total, 1, ctypes.byref(fail))
        if rc != 0:
            raise RuntimeError(f"batch decode failed at strip {fail.value}")

    try:
        run_loop()
        verify("loop")
        ctypes.memset(base, 0xa5, total)
        run_batch()
        verify("batch")
        loop, batch = measure_passes((run_loop, run_batch), runs)
        return loop, batch, dup, eligible, len(comp)
    finally:
        del out


# ================================================================
# Pillow / libtiff -- full buffer, ONE BYTE PER PIXEL for mode "1"
# ================================================================
PIL_COMP = {"LZW": "tiff_lzw", "Deflate": "tiff_adobe_deflate", "G4": "group4"}

# Per-file note guard: report a rows/strip mismatch once, not once per codec per run.
_PIL_RPS_NOTED = set()


def bench_pillow(raw, width, height, mode, codec, runs, strips, rps):
    """Pillow compresses the SAME raw bits our codec sees, so size deltas are
    like-for-like. rawmode "1" deliberately inverts on load, because Pillow's
    group4 save (photometric=1) inverts back on write -- the two cancel and the
    stored bits match ours.

    Memory: only ONE full-size Pillow image is alive at any time. The source
    image is closed BEFORE the reloaded one is opened, and the previous
    iteration's reloaded image is closed BEFORE the next source image is
    created. Peak = 1 x width*height bytes."""
    rb = row_bytes_of(width, mode)
    rawmode = "1" if mode == "1" else "L"
    best_c = best_d = float("inf")
    size, ok, rm = 0, "MISMATCH", None
    im2 = None
    blob = None

    for _ in range(runs):
        # Close the PREVIOUS iteration's reloaded image before creating a new source.
        if im2 is not None:
            im2.close()
            im2 = None

        img = Image.frombytes(mode, (width, height), raw, "raw", rawmode)
        bio = io.BytesIO()
        t0 = time.perf_counter()
        img.save(bio, format="TIFF", compression=PIL_COMP[codec],
                 strip_size=rps * rb, rows_per_strip=rps)
        t1 = time.perf_counter()
        img.close()
        del img

        # getvalue OUTSIDE the timing window (it copies the entire buffer)
        blob = bio.getvalue()
        size = len(blob)
        bio.close()

        bio2 = io.BytesIO(blob)
        im2 = Image.open(bio2)
        t_load = time.perf_counter()
        im2.load()
        t2 = time.perf_counter()
        bio2.close()

        best_c = min(best_c, t1 - t0)
        best_d = min(best_d, t2 - t_load)

    # --- Post-loop: verify using the last im2 ---
    if im2 is not None:
        if (width, height, rps) not in _PIL_RPS_NOTED:
            _PIL_RPS_NOTED.add((width, height, rps))
            with Image.open(io.BytesIO(blob)) as chk:
                pil_rps = int(chk.tag_v2.get(278, 0))
                if pil_rps != rps:
                    print(f"  note: Pillow used rows/strip={pil_rps}, ours={rps} "
                          f"(size deltas are not like-for-like)")
        rm = _detect_rawmode(im2, width, mode, strips)
        if rm is None:
            ok = "MISMATCH"
        else:
            ok = "OK"
            y = 0
            for data, rows in strips:
                if im2.crop((0, y, width, y + rows)).tobytes("raw", rm) != data:
                    ok = "MISMATCH"
                    break
                y += rows
        im2.close()

    return best_c, best_d, size, ok, blob


# ================================================================
# libdeflate (zlib wrapper = TIFF Compression 8)
# ================================================================
def bench_libdeflate(ld, strips, width, mode, level, runs):
    lib, _path, bound = ld
    rb = row_bytes_of(width, mode)
    max_cap = max(rb * rows for _, rows in strips)

    cctx = lib.libdeflate_alloc_compressor(level)
    dctx = lib.libdeflate_alloc_decompressor()
    if not cctx or not dctx:
        raise RuntimeError("libdeflate context allocation failed")

    need_max = max(bound(cctx, len(d)) for d, _ in strips)
    obuf = ctypes.create_string_buffer(need_max)
    optr = ctypes.cast(obuf, ctypes.c_void_p)
    dbuf = ctypes.create_string_buffer(max_cap)
    dptr = ctypes.cast(dbuf, ctypes.c_void_p)
    actual = ctypes.c_size_t()

    try:
        best_c, comp = float("inf"), None
        for _ in range(runs):
            t0 = time.perf_counter()
            out = []
            for data, rows in strips:
                # data is already bytes (from chunk_raw), no conversion needed
                need = bound(cctx, len(data))
                n = lib.libdeflate_zlib_compress(cctx, data, len(data), optr, need)
                if n == 0:
                    raise RuntimeError("libdeflate compress failed")
                out.append(ctypes.string_at(optr, n))
            dt = time.perf_counter() - t0
            if dt < best_c:
                best_c, comp = dt, out
        size = sum(len(c) for c in comp)

        for (data, rows), c in zip(strips, comp):
            cap = rb * rows
            rc = lib.libdeflate_zlib_decompress(dctx, c, len(c), dptr, cap, ctypes.byref(actual))
            if rc != 0 or actual.value != cap or ctypes.string_at(dptr, cap) != data:
                return best_c, None, size, "MISMATCH", None

        best_d = float("inf")
        for _ in range(runs):
            t0 = time.perf_counter()
            for (data, rows), c in zip(strips, comp):
                cap = rb * rows
                rc = lib.libdeflate_zlib_decompress(dctx, c, len(c), dptr, cap, ctypes.byref(actual))
                if rc != 0 or actual.value != cap:
                    raise RuntimeError("libdeflate decode failed")
            best_d = min(best_d, time.perf_counter() - t0)

        return best_c, best_d, size, "OK", comp
    finally:
        lib.libdeflate_free_compressor(cctx)
        lib.libdeflate_free_decompressor(dctx)


# ================================================================
# Per-file driver
# ================================================================
def measure_passes(functions, runs):
    """Warm-up and validation are separate from rotating timed passes."""
    samples = [[] for _ in functions]
    for i in range(runs):
        for j in range(len(functions)):
            k = (i + j) % len(functions)
            start = time.perf_counter_ns()
            functions[k]()
            samples[k].append((time.perf_counter_ns() - start) / 1e6)
    return [statistics.median(s) for s in samples]


def bench_stream(ct, args):
    """Process the original compressed source. Only strip-sized pixel buffers."""
    w, h, rb = ct.width, ct.height, ct.row_bytes
    rps = min(ct.rows_per_strip, h)
    data = ct.filedata
    n = len(ct.strip_offsets)
    one = _lib.tc_decompress_one_strip_checked
    one.restype = ctypes.c_int
    one.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t,
                    ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int, ctypes.c_int,
                    ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
    buffer = ctypes.create_string_buffer(rb * rps)
    ptr = ctypes.cast(buffer, ctypes.c_void_p)

    def classic():
        for i, (off, count) in enumerate(zip(ct.strip_offsets, ct.strip_byte_counts)):
            rows = min(rps, h - i * rps)
            if one(ct.compression, data, len(data), off, count, w, rows, ptr,
                   rb * rows, None, 0):
                raise ValueError(f"source decode failed at strip {i}")
            yield ptr, rows, False

    def reader():
        return tiffcodec._reader_blocks(ct)

    def decode(blocks):
        for _ in blocks():
            pass

    # Compare every decoded byte before timing, including the short last strip.
    hits = skipped = 0
    for i, ((a, rows, _), (b, actual, same)) in enumerate(zip(classic(), reader(), strict=True)):
        if rows != actual or _memcmp(a, b, rb * rows):
            raise ValueError(f"stream decode mismatch at strip {i}")
        hits += same
        if same:
            skipped += rb * rows
    print(f"  Stream | original {COMP_NAME[ct.compression]} | {hits}/{n} repeats | "
          f"{skipped/1e6:.2f} MB decode skipped | {rb*rps/1e6:.3f} MB/strip")
    print(f"  {'operation':<14}{'classic':>10}{'reader':>10}{'reuse':>10}{'gain':>9}   median ms, no I/O", flush=True)
    td, tr = measure_passes((lambda: decode(classic), lambda: decode(reader)), args.runs)
    print(f"  {'decode':<14}{td:10.3f}{tr:10.3f}{'-':>10}{td/tr:8.2f}x   OK")

    for name in args.stream_target or ('LZW', 'Deflate', 'G4'):
        codec = name.lower()

        def encode(blocks):
            for pixels, rows, _ in blocks():
                yield tiffcodec._encode_pixels(pixels, w, rows, codec, args.level)

        def pipeline():
            return tiffcodec.iter_transcoded_strips(ct, codec, args.level)

        # Reader pixels were checked above. Compare the actual encoded streams
        # without retaining an image-sized list of payloads.
        outputs = zip(encode(classic), encode(reader), pipeline(), strict=True)
        for i, (a, b, c) in enumerate(outputs):
            if a != b or a != c:
                raise ValueError(f"{name} transcode mismatch at strip {i}")
        del outputs, a, b, c
        tc, tr, tp = measure_passes((
            lambda: sum(map(len, encode(classic))),
            lambda: sum(map(len, encode(reader))),
            lambda: sum(map(len, pipeline()))), args.runs)
        print(f"  {'to ' + name:<14}{tc:10.3f}{tr:10.3f}{tp:10.3f}{tc/tp:8.2f}x   OK")

    # Use the same immutable snapshots in both arms. Only reuse of the
    # per-strip count changes, so the timing is comparable to ink.py.
    def packed(reuse):
        blocks = pipeline_api.iter_packed_strips(ct)
        return (pipeline_api.Strip(raw, rows, same and reuse) for raw, rows, same in blocks)

    def ink(reuse):
        return pipeline_api.ink_pixels(packed(reuse), w, ct.photometric)

    black = ink(False)
    if black != ink(True):
        raise ValueError("ink coverage mismatch")
    ti, tp = measure_passes((lambda: ink(False), lambda: ink(True)), args.runs)
    print(f"  {'ink':<14}{'-':>10}{ti:10.3f}{tp:10.3f}{ti/tp:8.2f}x   OK  {100*black/(w*h):.4f}% black")

    if not args.ops:
        return

    def grow(above, core, below):
        # Extend black vertically by one row. Replicate the image edges.
        prev = (above or core[:rb]) + core[:-rb]
        nxt = core[rb:] + (below or core[-rb:])
        a, b, c = (int.from_bytes(x, "little") for x in (prev, core, nxt))
        result = a & b & c if ct.photometric else a | b | c
        return result.to_bytes(len(core), "little")

    def scale(reuse):
        return pipeline_api.scale_rows(packed(reuse), w, 1, 2)

    def dilate(reuse):
        return pipeline_api.map_neighbors(packed(reuse), w, 1, grow)

    for label, operation, expected in (("scale Y 1/2", scale, (h+1)//2), ("grow Y 1px", dilate, h)):
        repeated = count = rows = 0
        for a, b in zip(operation(False), operation(True), strict=True):
            if a.rows != b.rows or a.data != b.data:
                raise ValueError(f"{label} mismatch at block {count}")
            repeated += b.same
            count += 1
            rows += b.rows
        if rows != expected:
            raise ValueError(f"{label} row count mismatch")
        t0, t1 = measure_passes((lambda: sum(x.rows for x in operation(False)),
                                 lambda: sum(x.rows for x in operation(True))), args.runs)
        print(f"  {label:<14}{'-':>10}{t0:10.3f}{t1:10.3f}{t0/t1:8.2f}x   OK  reused {repeated}/{count}")


def bench_file(path, args, ld):
    try:
        filedata, offsets, counts, src_rps, width, height, compression, mode, photo = get_strip_info(path)
    except Exception as e:
        print(f"[!] {os.path.basename(path)}: {e}")
        return

    if mode not in ("1", "L"):
        print(f"[!] {os.path.basename(path)}: mode {mode} not supported (need 1 or L)")
        return

    rb = row_bytes_of(width, mode)
    total_raw = rb * height
    raw_mb = total_raw / 1e6
    pixels = width * height
    # Pillow mode "1" = 1 byte/px. Peak is 1x width*height bytes because
    # bench_pillow closes the source image before opening the reloaded one.
    pil_bytes = pixels
    pil_peak_gb = pil_bytes / 1e9
    errors = []

    print("\n" + "=" * 96)
    print(f"File: {os.path.basename(path)}")
    print(f"Image: {width}x{height}, mode={mode}, source compression={compression} "
          f"({COMP_NAME.get(compression, '?')})")
    print(f"Raw packed: {raw_mb:.2f} MB | File: {len(filedata)/1e6:.2f} MB | "
          f"strips={len(offsets)}, rows/strip={src_rps}, strip buf={rb*src_rps/1e6:.2f} MB")

    can_stream = mode == "1" and compression in (4, 5, 8, 32946)
    if can_stream and args.show_stream:
        ct = CompressedTIFF(filedata, width, height, compression, photo, offsets, counts, src_rps, 1)
        bench_stream(ct, args)
        del ct
    elif args.show_stream:
        print("  Stream skipped (requires compressed 1-bit LZW/G4/Deflate source)")
    if args.stream_only:
        return can_stream

    t0 = time.perf_counter()
    try:
        if can_stream:
            strips, dec_only = read_source(CompressedTIFF(
                filedata, width, height, compression, photo, offsets, counts, src_rps, 1))
        else:
            strips, dec_only = decode_source(filedata, offsets, counts, src_rps,
                                             width, height, compression, mode)
    except Exception as e:
        print(f"  [source decode failed: {e}]")
        return
    src_dt = time.perf_counter() - t0
    del filedata, offsets, counts
    prep = src_dt - dec_only
    print(f"Source decode (not benchmarked): {dec_only*1000:.1f} ms ({raw_mb/dec_only:.0f} MB/s) "
          f"+ prep {prep*1000:.1f} ms  [{COMP_NAME.get(compression,'?')}] "
          f"-> {len(strips)} strips, {raw_mb:.2f} MB raw")
    print("=" * 96)

    codecs = ["LZW", "Deflate"] + (["G4"] if mode == "1" else [])
    rows = []
    full = {}
    repeat_note = None
    if mode != "1":
        repeat_note = "requires 1-bit strips"
    elif total_raw > args.repeat_ab_max_mb * 1e6:
        repeat_note = "raster exceeds --repeat-ab-max-mb"
    compare_full = args.details and not args.no_repeat_ab and not repeat_note

    run_pillow = (not args.no_pillow) and (pixels <= args.max_pillow_px)
    if not run_pillow and not args.no_pillow:
        print(f"  Pillow skipped: {pixels/1e9:.2f} Gpx needs ~{pil_peak_gb:.1f} GB "
              f"(limit {args.max_pillow_px/1e9:.2f} Gpx). Raise --max-pillow-px to force.")

    # One packed copy of the whole image; every codec re-chunks it into its OWN
    # preferred strip layout instead of inheriting the source file's.
    known = [i > 0 and data is strips[i-1][0] and n == strips[i-1][1]
             for i, (data, n) in enumerate(strips)]
    raw_all = b"".join(d for d, _ in strips)
    del strips

    def recut(rps):
        return chunk_raw(raw_all, width, mode, rps, known if rps == src_rps else ())

    peaks = {}

    def record_peak(impl, payloads, hits=0, hint=None):
        if not args.no_peak and payloads:
            try:
                peak = measure_peak(payloads, codec, impl, width, height, mode,
                                    codec_rps, hits, args.threads, hint)
                peaks[codec, impl] = peak
            except (OSError, ValueError, RuntimeError) as exc:
                print(f"  {codec} {impl} peak unavailable ({exc})")

    rps_used, reuse = {}, {}
    alternatives = {}
    for codec in codecs:
        base = preferred_rps(codec, width, height, rb, args.rps)
        candidate = base
        if mode == "1" and not args.rps and not args.fixed:
            if base not in alternatives:
                alternatives[base] = layout_candidate(raw_all, rb, height, base, src_rps)
            candidate = alternatives[base]
        codec_rps = base
        codec_strips = recut(base)
        try:
            result, hits, median, comp = bench_ours(
                codec, codec_strips, width, mode, args.level, args.runs, known, src_rps, args.trace_reuse)
            if candidate != base:
                del codec_strips
                codec_strips = recut(candidate)
                if any(a[0] == b[0] for a, b in zip(codec_strips, codec_strips[1:])):
                    alt, alt_hits, alt_median, alt_comp = bench_ours(
                        codec, codec_strips, width, mode, args.level, args.runs, known, src_rps, args.trace_reuse)
                    # Keep the original layout on a near-tie. A sampled match
                    # alone must never switch layouts or inflate the hit rate.
                    if alt_hits and alt_median < median * 0.97:
                        result, hits, comp, codec_rps = alt, alt_hits, alt_comp, candidate
                    del alt_comp
                if codec_rps == base:
                    del codec_strips
                    codec_strips = recut(base)
            if compare_full:
                full[codec] = bench_full(codec, codec_strips, comp, width, args.runs)
            record_peak("ours", comp, hits)
            del comp
            reuse[codec] = f"{100*hits/height:.1f}%" if mode == "1" else "-"
            rows.append((codec, "ours", *result))
        except Exception as e:
            rows.append((codec, "ours", None, None, None, f"ERR {type(e).__name__}"))

            errors.append(f"{codec}: {e}")
            codec_strips = recut(codec_rps)
        rps_used[codec] = codec_rps

        if codec == "Deflate" and ld[0] is not None:
            try:
                c, d, sz, ok, payloads = bench_libdeflate(ld, codec_strips, width, mode, args.level, args.runs)
                record_peak("libdeflate", payloads, hint=ld[1])
                del payloads
                rows.append((codec, "libdeflate", c, d, sz, ok))
            except Exception as e:
                rows.append((codec, "libdeflate", None, None, None, "ERR"))
                errors.append(f"libdeflate: {type(e).__name__}: {e}")

        if run_pillow:
            try:
                c, d, sz, ok, blob = bench_pillow(raw_all, width, height, mode, codec,
                                            args.runs, codec_strips, codec_rps)
                record_peak("Pillow", [blob])
                del blob
                rows.append((codec, "Pillow", c, d, sz, ok))
            except Exception as e:
                rows.append((codec, "Pillow", None, None, None, f"skip ({type(e).__name__})"))

        del codec_strips

    del raw_all

    print("rows/strip per codec: " + "  ".join(f"{c}={r}" for c, r in rps_used.items()))
    # MB/s uses 1e6 bytes (not 1048576) -- same convention as every earlier run,
    # so the numbers stay directly comparable across the whole session.
    peak_label = '' if args.no_peak else '  peak MiB'
    print(f"\n{'codec':<9}{'impl':<12}{'comp ms':>10}{'comp MB/s':>10}"
          f"{'dec ms':>10}{'dec MB/s':>10}{'size KB':>11}{'ratio':>9}{'reuse':>8}{peak_label}{'verify':>10}")
    print("-" * (99 + len(peak_label)))
    for codec, impl, c, d, sz, ok in rows:
        cm  = f"{c*1000:.1f}"    if c is not None else "-"
        cmr = f"{raw_mb/c:.0f}"  if c else "-"
        dm  = f"{d*1000:.1f}"    if d is not None else "-"
        dmr = f"{raw_mb/d:.0f}"  if d else "-"
        ss  = f"{sz/1024:.1f}"   if sz else "-"
        rr  = f"{sz/total_raw:.4f}" if sz else "-"
        used = reuse.get(codec, "-") if impl == "ours" else "-"
        peak = ""
        if peak_label:
            peak = f"{peaks[codec, impl]:10.1f}" if (codec, impl) in peaks else "-".rjust(10)
        print(f"{codec:<9}{impl:<12}{cm:>10}{cmr:>10}{dm:>10}{dmr:>10}{ss:>11}{rr:>9}{used:>8}{peak}{ok:>10}")

    for msg in errors:
        print("  " + msg)
    print()

    if any(row[1] == "Pillow" and row[-1] == "OK" for row in rows):
        print("  Pillow materializes the full raster. The reuse path does not. "
              "Ratios on repeating content compare different amounts of work.")
    for codec in codecs:
        mine = next((r for r in rows if r[0] == codec and r[1] == "ours"), None)
        pil = next((r for r in rows if r[0] == codec and r[1] == "Pillow"), None)
        if mine and pil and mine[2] and mine[3] and pil[2] and pil[3]:
            memory = ""
            if (codec, "Pillow") in peaks and peaks.get((codec, "ours")):
                memory = f"peak {peaks[codec, 'Pillow']/peaks[codec, 'ours']:.1f}x  "
            print(f"  {codec:<8} vs Pillow      : {memory}compress {pil[2]/mine[2]:6.2f}x   "
                  f"decode {pil[3]/mine[3]:6.2f}x   size {(mine[4]-pil[4])/pil[4]*100:+6.1f}%")
        if codec == "Deflate":
            ldr = next((r for r in rows if r[0] == codec and r[1] == "libdeflate"), None)
            if mine and ldr and mine[2] and mine[3] and ldr[2] and ldr[3]:
                print(f"  {codec:<8} vs libdeflate  : compress {ldr[2]/mine[2]:6.2f}x   "
                      f"decode {ldr[3]/mine[3]:6.2f}x   size {(mine[4]-ldr[4])/ldr[4]*100:+6.1f}%")
    if any(row[1] != "ours" for row in rows):
        print("  Ratios = reference / ours. Negative size delta = ours smaller.")

    if compare_full:
        print(f"  Full raster | re-encoded strips | loop vs batch (threads={args.threads}) | median ms")
        for codec, (loop, batch, dup, eligible, count) in full.items():
            print(f"  {codec:<8} {loop:9.3f} -> {batch:9.3f}  {loop/batch:6.2f}x   "
                  f"repeats {dup}/{count}, eligible {eligible}   OK")
    elif args.details and not args.no_repeat_ab:
        print(f"  Full raster skipped ({repeat_note})")
    return not errors and all(row[-1] == "OK" for row in rows if not row[-1].startswith("skip"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--level", type=int, default=9)
    ap.add_argument("--details", action="store_true", help="add stream and full-raster diagnostics")
    ap.add_argument("--fixed", action="store_true", help="use original 4/1/4 MiB targets, disable auto layout")
    ap.add_argument("--rps", type=int, default=0,
                    help="force this rows/strip for ALL codecs (0 = let each codec choose its own target)")
    ap.add_argument("--threads", type=int, default=1,
                    help="threads for OUR codecs only (Pillow/libdeflate stay single-threaded)")
    ap.add_argument("--libdeflate", default=None)
    ap.add_argument("--trace-reuse", action="store_true",
                    help="show actual encode calls and comparisons per layout (* = faster encoder)")
    ap.add_argument("--no-peak", action="store_true", help="skip separate decode peak memory runs")
    ap.add_argument("--no-pillow", action="store_true")
    ap.add_argument("--max-pillow-px", type=float, default=8e9,
                    help="skip Pillow above this many pixels (mode 1 = 1 byte/px, 1x for save+load)")
    ap.add_argument("--no-repeat-ab", action="store_true",
                    help="skip full-buffer comparisons")
    ap.add_argument("--repeat-ab-max-mb", type=float, default=2048.0,
                    help="skip the repeat A/B above this packed raster size (it allocates one more)")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--stream-only", action="store_true",
                       help="only process original strips, no full decoded image")
    group.add_argument("--no-stream", action="store_true", help="omit original-strip measurements")
    ap.add_argument("--ops", action="store_true",
                    help="also measure streaming vertical half-scale and 1px vertical dilation")
    ap.add_argument("--stream-target", action="append", choices=["LZW", "Deflate", "G4"],
                    type=lambda value: value.capitalize() if value.lower() == "deflate" else value.upper(),
                    help="limit streaming transcode targets (repeatable)")
    args = ap.parse_args()
    args.show_stream = not args.no_stream and (args.stream_only or args.details or args.ops or args.stream_target)
    if args.no_stream and (args.ops or args.stream_target):
        ap.error("--ops and --stream-target require streaming")
    if args.runs < 1 or args.threads < 1 or not 0 <= args.level <= 10 or args.rps < 0:
        ap.error("need positive runs and threads, nonnegative rps and level 0..10")

    tiffcodec.set_num_threads(args.threads)

    files = {}
    for arg in args.files or [".", str(Path(__file__).parent)]:
        path = Path(arg)
        if path.is_dir():
            paths = sorted(p for p in path.iterdir() if p.suffix.lower() in (".tif", ".tiff"))
        else:
            paths = [path] if path.is_file() else sorted(map(Path, glob.glob(arg)))
        if args.files and not paths:
            ap.error(f"No TIFF files matching {arg}")
        for p in paths:
            if p.is_file():
                files[p.resolve()] = None
    if not files:
        ap.error("No TIFF files found")
    ld = (None, None) if args.stream_only else load_libdeflate(args.libdeflate)

    print("=" * 96)
    print("BUILD INFO")
    print("  " + build_info())
    try:
        print("  dll: " + os.path.abspath(_lib._name))
    except (OSError, TypeError):
        pass
    print(f"  runs={args.runs}  deflate_level={args.level}  threads={args.threads}  files={len(files)}")
    if not args.stream_only:
        print(f"  libdeflate: {ld[1] if ld[0] else 'not found'} | best of {args.runs}")
        layout = args.rps or ("fixed" if args.fixed else "auto")
        print(f"  rows/strip={layout} | reuse = % of rows returned without re-decoding | MB/s includes reused rows")
        if not args.no_peak:
            print("  peak MiB = fresh decoder process peak RSS including Python and compressed input")
    if args.show_stream:
        print("  Stream: classic = every strip, reader = skip repeated decode, reuse = also reuse results")
        print("  Gain = first timed column / last. Ink and ops share the same reader. Times exclude disk I/O.")
    print("=" * 96)

    failed = 0
    for f in files:
        try:
            if not bench_file(str(f), args, ld):
                failed += 1
        except Exception as exc:
            print(f"[!] {f.name}: {type(exc).__name__}: {exc}")
            failed += 1
    if failed:
        raise SystemExit(f"{failed}/{len(files)} files failed or unsupported")


if __name__ == "__main__":
    if sys.argv[1:] == ["--memory-worker"]:
        memory_worker()
    else:
        main()
