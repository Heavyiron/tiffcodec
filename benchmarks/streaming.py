"""Render and verify a 10-gigapixel sheet without allocating the whole raster."""
import argparse
import csv
from pathlib import Path
import sys
import tempfile
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import tiffcodec as tc
from streaming_canvas import render_sheet_streaming


def peak_bytes():
    if sys.platform == "win32":
        import psutil
        return psutil.Process().memory_info().peak_wset
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=128, choices=(1, 128, 512))
    args = parser.parse_args()
    tc.set_num_threads(1)
    width = height = 100_000
    stride = tc.row_bytes(width)
    # A 1000 x 1000 mark placed on each diagonal step. All placements
    # share the same packed source. No full-size input page is needed.
    mark = bytearray([255]) * 125_000 + b"\0"
    items = [dict(packed=mark, w=1000, h=1000, x=i, y=i) for i in range(0, height, 1000)]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "sheet.tif"
        start = perf_counter()
        render_sheet_streaming(path, items, width, height, compression="g4",
                               rows_per_strip=args.rows, workers=1)
        elapsed = perf_counter() - start
        write_peak = peak_bytes()
        src = tc.CompressedTiffSource(path)
        if (src.width, src.height, src.rows_per_strip) != (width, height, args.rows):
            raise ValueError("unexpected sheet geometry")
        seen = 0
        expected = bytearray(stride)
        for y, count, buf in src.iter_batches(budget_bytes=stride * args.rows):
            if y != seen:
                raise ValueError("non-contiguous rows")
            view = memoryview(buf)
            for i in range(count):
                if seen % 1000 == 0:
                    x = seen // 8
                    expected[:] = bytes(stride)
                    expected[x:x+125] = b"\xff" * 125
                if view[i*stride:(i+1)*stride] != expected:
                    raise ValueError(f"pixel mismatch on row {seen}")
                seen += 1
        if seen != height:
            raise ValueError("missing rows")
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(["rows_per_strip", "strips", "strip_bytes", "file_bytes",
                         "render_seconds", "peak_through_write_bytes", "peak_through_verify_bytes", "rows_verified"])
        writer.writerow([args.rows, src.strip_count, stride * args.rows, src.file_size,
                         f"{elapsed:.3f}", write_peak, peak_bytes(), seen])


if __name__ == "__main__":
    main()
