"""Single-thread strip benchmark for trusted, packed 1-bit TIFF images."""
import csv
import random
from pathlib import Path
import os
import sys
import io
import time
import ctypes
import argparse


sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

sys.path.insert(0, os.path.dirname(__file__))

import tiffcodec
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

_lib = tiffcodec._lib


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
    cands = [hint]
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
        if int(img.tag_v2.get(266, 1)) != 1 or int(img.tag_v2.get(317, 1)) != 1:
            raise ValueError("requires MSB-first TIFF without predictor")
        width, height = img.size
        mode = img.mode
        tag = img.tag_v2
        compression = int(tag.get(259, 1))
        rps = int(tag.get(278, height))
        offsets = tag.get(273)
        counts = tag.get(279)
    if offsets is None or counts is None:
        raise ValueError("not a strip-based TIFF (no StripOffsets)")
    if isinstance(offsets, int):
        offsets = (offsets,)
    if isinstance(counts, int):
        counts = (counts,)
    return filedata, list(offsets), list(counts), rps, width, height, compression, mode


def row_bytes_of(width, mode):
    return (width + 7) // 8 if mode == "1" else width

# ================================================================
# Source decode -- UNTIMED, uses the FILE'S OWN rows-per-strip
# ================================================================
def decode_source(filedata, offsets, counts, rps, width, height, compression, mode):
    rb = row_bytes_of(width, mode)
    fsz = len(filedata)
    strips = []
    if len(offsets) != len(counts) or any(off > 0xffffffff or cnt > 0xffffffff for off, cnt in zip(offsets, counts)):
        raise ValueError("requires matching 32-bit strip arrays")
    if rps <= 0:
        raise ValueError("invalid rows per strip")
    if rps > height:
        rps = height
    max_cap = rb * rps
    buf = ctypes.create_string_buffer(max_cap)      # ONE buffer, reused across strips
    ptr = ctypes.cast(buf, ctypes.c_void_p)
    scratch = ctypes.create_string_buffer(max_cap)
    sptr = ctypes.cast(scratch, ctypes.c_void_p)
    mv = memoryview(buf).cast('B')
    pad = (8 - (width % 8)) % 8 if mode == "1" else 0
    mask = (0xFF << pad) & 0xFF if pad else 0xFF
    t_dec = 0.0
    y = 0
    for i in range(len(offsets)):
        rows = min(rps, height - y)
        if rows <= 0:
            break
        cap = rb * rows
        off, cnt = offsets[i], counts[i]
        if off < 0 or cnt < 0 or off > fsz or cnt > fsz - off or (compression == 1 and cnt < cap):
            raise RuntimeError(f"strip {i} lies outside the file")
        t0 = time.perf_counter()
        if compression == 1:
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


def chunk_raw(raw, width, mode, rps):
    """Slice one packed buffer into (bytes, rows) strips.
    Returns copies (slices), not views -- the 2x peak memory is the price
    of readable timing without bytes() conversions inside the timed loop."""
    rb = row_bytes_of(width, mode)
    out, off, total = [], 0, len(raw)
    while off < total:
        n = min(rps * rb, total - off)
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


def bench_ours(codec, strips, width, mode, level, runs):
    rb = row_bytes_of(width, mode)
    max_cap = max(rb * rows for _, rows in strips)
    buf = ctypes.create_string_buffer(max_cap)
    ptr = ctypes.cast(buf, ctypes.c_void_p)

    best_c, comp = float("inf"), None
    for _ in range(runs):
        t0 = time.perf_counter()
        out = [ours_compress(codec, d, width, r, level) for d, r in strips]
        dt = time.perf_counter() - t0
        if dt < best_c:
            best_c, comp = dt, out
    size = sum(len(c) for c in comp)

    # Byte-exact verification, untimed.
    for (data, rows), c in zip(strips, comp):
        cap = rb * rows
        got = ours_decompress(codec, c, ptr, cap, width, rows)
        if got != cap or ctypes.string_at(ptr, cap) != data:
            del comp
            return best_c, None, size, "MISMATCH"

    best_d = float("inf")
    for _ in range(runs):
        t0 = time.perf_counter()
        for (data, rows), c in zip(strips, comp):
            cap = rb * rows
            if ours_decompress(codec, c, ptr, cap, width, rows) != cap:
                raise RuntimeError(f"{codec} decode length mismatch")
        best_d = min(best_d, time.perf_counter() - t0)
    del comp
    return best_c, best_d, size, "OK"


# ================================================================
# Pillow / libtiff -- full buffer, ONE BYTE PER PIXEL for mode "1"
# ================================================================
PIL_COMP = {"LZW": "tiff_lzw", "Deflate": "tiff_adobe_deflate", "G4": "group4"}
# Per-file note guard: report a rows/strip mismatch once, not once per codec per run.
_PIL_RPS_NOTED = set()

def bench_pillow(raw, width, height, mode, codec, runs, strips, rps):
    """Measure TIFF save/load on the same input pixels. File sizes include
    metadata and Pillow may choose its own strip layout.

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
                      f"(size deltas are not like-for-like)", file=sys.stderr)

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

    return best_c, best_d, size, ok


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
                return best_c, None, size, "MISMATCH"
        best_d = float("inf")
        for _ in range(runs):
            t0 = time.perf_counter()
            for (data, rows), c in zip(strips, comp):
                cap = rb * rows
                rc = lib.libdeflate_zlib_decompress(dctx, c, len(c), dptr, cap, ctypes.byref(actual))
                if rc != 0 or actual.value != cap:
                    raise RuntimeError("libdeflate decode failed")
            best_d = min(best_d, time.perf_counter() - t0)
        del comp
        return best_c, best_d, size, "OK"
    finally:
        lib.libdeflate_free_compressor(cctx)
        lib.libdeflate_free_decompressor(dctx)

# ================================================================
# Per-file driver


def samples():
    # 8 MiB each. Same geometry, deliberately different spatial structure.
    width, height = 16384, 4096
    stride = width // 8
    raw = bytearray(stride * height)
    for y in range(height):
        start = y * stride + 100 + (y // 64) * 11
        raw[start:start + 64] = b'\xff' * 64
        raw[start + 128:start + 160] = bytes([0x55 if y % 2 else 0xaa]) * 32
    yield "bands", width, height, bytes(raw)
    yield "noise", width, height, random.Random(42).randbytes(len(raw))


def images(paths):
    if not paths:
        yield from samples()
    for i, name in enumerate(paths, 1):
        info = get_strip_info(name)
        w, h, mode = info[4], info[5], info[7]
        if mode != "1":
            raise ValueError("This benchmark requires 1-bit TIFFs")
        strips, _ = decode_source(*info)
        yield f"image-{i}", w, h, b"".join(d for d, _ in strips)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", help="trusted 1-bit stripped TIFFs, or omit for synthetic samples")
    parser.add_argument("--libdeflate", type=Path, help="path to a trusted libdeflate shared library")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--level", type=int, choices=range(1, 11), default=9)
    parser.add_argument("--pillow", action="store_true", help="also measure full TIFF save/load (high memory use)")
    parser.add_argument("--deflate-only", action="store_true")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    tiffcodec.set_num_threads(1)
    ld = load_libdeflate(str(args.libdeflate.resolve(strict=True))) if args.libdeflate else None
    if ld and not ld[0]:
        parser.error("could not load libdeflate")
    print(Path(_lib._name).name, build_info(), file=sys.stderr)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["sample", "width", "height", "packed_bytes", "codec", "implementation",
                     "level", "requested_rows_per_strip", "runs", "encode_ms", "decode_ms",
                     "encoded_bytes", "verify"])
    for name, w, h, raw in images(args.files):
        for codec in (["Deflate"] if args.deflate_only else ["LZW", "Deflate", "G4"]):
            rps = preferred_rps(codec, w, h, (w + 7) // 8)
            strips = chunk_raw(raw, w, "1", rps)

            def report(impl, result):
                enc, dec, size, status = result
                if status != "OK":
                    raise RuntimeError(f"{name} {codec} {impl} verification failed")
                level = args.level if codec == "Deflate" and impl != "Pillow" else ""
                writer.writerow([name, w, h, len(raw), codec, impl, level, rps, args.runs,
                                 f"{enc * 1000:.3f}", f"{dec * 1000:.3f}", size, status])
                sys.stdout.flush()

            report("tiffcodec", bench_ours(codec, strips, w, "1", args.level, args.runs))
            if codec == "Deflate" and ld:
                report("libdeflate", bench_libdeflate(ld, strips, w, "1", args.level, args.runs))
            if args.pillow:
                report("Pillow", bench_pillow(raw, w, h, "1", codec, args.runs, strips, rps))


if __name__ == "__main__":
    main()
