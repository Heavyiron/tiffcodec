"""
Streaming (strip-by-strip) canvas composition + texturing + compression.

At high DPI (4800+ on a large sheet) the full canvas -- and texturize()'s
internal same-size scratch buffer -- can easily exceed available memory
(e.g. ~207000x158000px at 4800 DPI on a 1097x838mm sheet is ~4.1GB packed,
so canvas+texturize-scratch alone is ~8GB+). This module never holds more
than a few strips' worth of the canvas in memory at once.

Correctness note: texturize() is a morphological operation (looks at
neighboring pixels up to `texture_radius` away), so naively texturizing
independent strips would get the boundary condition wrong for content
straddling a strip edge (small dots near a strip boundary could be
mis-protected). Each strip is therefore rendered with a `2*texture_radius`-
row halo above and below (closing = erode(dilate(x,r),r) has a total reach
of 2r, not r: dilate spreads a source up to r away, then erode looks up to
r further from THAT), texturized as a whole, and only the core (non-halo)
rows are kept for compression/output. The full 2r dependency halo makes
each retained core identical to whole-canvas processing.
"""

import struct
import os
from concurrent.futures import ThreadPoolExecutor
if __package__:
    from . import tiffcodec as tc
    from .tiff_container import _write_ifd, _COMPRESSION_TAG
else:
    import tiffcodec as tc
    from tiff_container import _write_ifd, _COMPRESSION_TAG


def _compress_strip(compression, chunk, width, h):
    if compression == "g4":
        return tc.g4_compress(chunk, width, h)
    elif compression == "lzw":
        return tc.lzw_compress(chunk)
    if compression == "deflate":
        return tc.deflate_compress(chunk, level=9)
    raise ValueError("Expected g4, lzw or deflate")


def _item_placed_bounds(item):
    """Returns (x0, y0, x1, y1) -- the item's bounding box on the canvas
    AFTER rotation (exclusive x1/y1), from an item dict with keys
    'x','y','w','h','rotation' (w/h are PRE-rotation, matching what
    tc.blit_or(..., angle_cw=rotation) expects)."""
    rotation = item.get("rotation", 0) % 360
    w, h = item["w"], item["h"]
    if rotation in (90, 270):
        w, h = h, w
    return item["x"], item["y"], item["x"] + w, item["y"] + h


def render_sheet_streaming(out_path, items, canvas_w, canvas_h,
                            compression="g4", dpi=None, miniswhite=True,
                            texture_radius=0, clean_dot_size=0, clean_cell_size=0,
                            rows_per_strip=None, workers=None, extratags=None):
    """
    items: list of dicts, each with:
        'packed': bytearray/bytes -- 1bpp source pixels, PRE-rotation
        'w', 'h': source dims, PRE-rotation
        'x', 'y': placement of the POST-rotation bounding box's top-left
                   corner on the canvas
        'rotation': 0/90/180/270 (optional, default 0)
    Streams the canvas top-to-bottom in strips; never materializes the
    full canvas or a full-size texturize()/clean_isolated_dots() scratch
    buffer. Independent strips are rendered in bounded parallel batches
    and written in their original order.

    clean_dot_size/clean_cell_size: if clean_dot_size > 0, runs
    tc.clean_isolated_dots() on each strip (with the halo it needs) before
    texturizing -- pass the same pixel values you'd pass directly to
    tc.clean_isolated_dots().
    """
    compression = compression.lower()
    if compression not in ("g4", "lzw", "deflate"):
        raise ValueError("Expected g4, lzw or deflate")
    row_bytes = tc.row_bytes(canvas_w)
    if rows_per_strip is None:
        rows_per_strip = max(1, min(canvas_h, (4 * 1024 * 1024) // max(1, row_bytes)))
    if workers is None:
        workers = os.cpu_count() or 1
    workers = max(1, int(workers))
    texture_halo = 2 * max(0, texture_radius)
    clean_halo = (clean_cell_size + clean_dot_size) if clean_dot_size > 0 else 0
    halo = max(texture_halo, clean_halo)

    # Precompute each item's placed bounding box once.
    placed = [(_item_placed_bounds(it), it) for it in items]

    def render_strip(y0, h):
        """Renders canvas rows [y0, y0+h) (compressed, ready for output),
        correctly accounting for texturize()/clean_isolated_dots()'s
        neighbor radius via a halo that is computed but then cropped
        away."""
        ext_y0 = max(0, y0 - halo)
        ext_y1 = min(canvas_h, y0 + h + halo)
        ext_h = ext_y1 - ext_y0

        strip = tc.new_canvas(canvas_w, ext_h)
        for (ix0, iy0, ix1, iy1), it in placed:
            if iy1 <= ext_y0 or iy0 >= ext_y1:
                continue  # item doesn't overlap this (extended) strip at all
            if ix1 <= 0 or ix0 >= canvas_w:
                continue
            tc.blit_or(strip, canvas_w, ext_h, it["packed"], it["w"], it["h"],
                       it["x"], it["y"] - ext_y0, angle_cw=it.get("rotation", 0))

        if clean_dot_size > 0:
            tc.clean_isolated_dots(strip, canvas_w, ext_h, clean_dot_size, clean_cell_size)

        if texture_radius > 0:
            tc.texturize_ex(strip, canvas_w, ext_h, texture_radius, ext_y0)

        core_off = y0 - ext_y0
        core = bytes(strip[core_off * row_bytes:(core_off + h) * row_bytes])
        return _compress_strip(compression, core, canvas_w, h)

    strip_ranges = []
    y = 0
    while y < canvas_h:
        h = min(rows_per_strip, canvas_h - y)
        strip_ranges.append((y, h))
        y += h

    def render_strip_range(yh):
        return render_strip(*yh)

    with open(out_path, "wb") as f:
        f.write(b"II")
        f.write(struct.pack("<H", 42))
        ifd_offset_pos = f.tell()
        f.write(struct.pack("<I", 0))

        strip_offsets, strip_byte_counts = [], []
        if workers > 1 and len(strip_ranges) > 1:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                for first in range(0, len(strip_ranges), workers):
                    batch = strip_ranges[first:first + workers]
                    for comp in ex.map(render_strip_range, batch):
                        strip_offsets.append(f.tell())
                        strip_byte_counts.append(len(comp))
                        f.write(comp)
        else:
            for yh in strip_ranges:
                comp = render_strip(*yh)
                strip_offsets.append(f.tell())
                strip_byte_counts.append(len(comp))
                f.write(comp)

        n_strips = len(strip_offsets)
        photometric = 0 if miniswhite else 1
        
        _write_ifd(f, ifd_offset_pos, canvas_w, canvas_h, compression,
                   strip_offsets, strip_byte_counts, rows_per_strip, dpi, 
                   photometric, extratags=extratags)

    return out_path