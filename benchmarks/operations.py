"""Packed raster operations. Run after building the library, with Pillow installed."""
import csv
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

from PIL import Image, ImageChops, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import tiffcodec as tc

W, H = 8192, 4096
RUNS = 7


def samples():
    # In the Pillow masks a set bit denotes ink, so getbbox() measures ink.
    for step in (512, 64):
        clean = Image.new("1", (W, H))
        draw = ImageDraw.Draw(clean)
        dots = []
        for y in range(129, H - 160, step):
            for x in range(259, W - 320, step):
                draw.rectangle((x, y, x + 31, y + 23), fill=255)
                # A pair that must survive the isolation test.
                draw.point([(x, y + 32), (x + 4, y + 32)], fill=255)
                dots.append((x + 48, y + 48))
        mask = clean.copy()
        ImageDraw.Draw(mask).point(dots, fill=255)
        yield f"grid-{step}", mask, clean


def compare(name, operation, native, reference, check):
    # Warm up both paths and validate outside the measured interval.
    def run(fn):
        t = perf_counter_ns()
        value = fn()
        return (perf_counter_ns() - t) / 1e6, value

    times = [[], []]
    for i in range(RUNS + 1):
        results = [None, None]
        for j in ([1, 0] if i % 2 else [0, 1]):
            fn = (native, reference)[j]
            if fn:
                dt, results[j] = run(fn)
                if i:
                    times[j].append(dt)
        if not check(*results):
            raise ValueError(f"{name} {operation} failed verification")
        del results
    a = median(times[0])
    b = median(times[1]) if reference else None
    csv.writer(sys.stdout, lineterminator="\n").writerow(
        [name, operation, RUNS, f"{a:.4f}", f"{b:.4f}" if b else "",
         f"{b/a:.2f}" if b else "", "OK"])


def benchmark(name, mask, clean):
    packed = mask.tobytes() + b"\0"
    box = mask.getbbox()
    compare(name, "bbox", lambda: tc.find_bbox(packed, W, H), mask.getbbox,
            lambda a, b: a == b)
    compare(name, "crop", lambda: tc.crop(packed, W, H, box), lambda: mask.crop(box),
            lambda a, b: a[1:] == b.size and a[0][:-1] == b.tobytes())

    for angle, transpose in [(90, Image.Transpose.ROTATE_270), (180, Image.Transpose.ROTATE_180),
                             (270, Image.Transpose.ROTATE_90)]:
        w, h = (W, H) if angle == 180 else (H, W)

        def rotate():
            dst = tc.new_canvas(w, h)
            tc.blit_or(dst, w, h, packed, W, H, 0, 0, angle_cw=angle)
            return dst

        compare(name, f"rotate-{angle}", rotate, lambda: mask.transpose(transpose),
                lambda a, b: b.size == (w, h) and a[:-1] == b.tobytes())

    # Pre-normalize polarity so ink is zero in both grayscale outputs.
    paper = Image.frombytes("1", (W, H), packed[:-1], "raw", "1;I")
    compare(name, "gray8", lambda: tc.expand_region(packed, W, H, 0, 0, W, H, W, H),
            lambda: paper.convert("L"),
            lambda a, b: a.mode == b.mode and a.size == b.size and a.tobytes() == b.tobytes())

    # Reuse an existing output buffer. Report absolute times only because
    # Pillow's convert() allocates a new image.
    gray = bytearray(W * H)
    expected_gray = paper.convert("L").tobytes()

    def expand_into():
        tc.expand_region_into(gray, packed, W, H, 0, 0, W, H, W, H)
        return gray

    compare(name, "gray8-reuse", expand_into, None, lambda a, b: a == expected_gray)
    del expected_gray, gray

    # At 4x reduction tiffcodec samples a clipped 6x6 neighborhood.
    # Cache identical scanlines for this independent scalar reference.
    rows = mask.convert("L").tobytes()
    sums = {}
    preview = bytearray()
    for y in range(0, H, 4):
        lines = []
        for sy in range(max(y - 1, 0), min(y + 5, H)):
            line = rows[sy * W:(sy + 1) * W]
            if line not in sums:
                sums[line] = [line.count(255, max(0, x - 1), x + 5) for x in range(0, W, 4)]
            lines.append(sums[line])
        for x, column in enumerate(zip(*lines)):
            area = len(lines) * (5 if x in (0, W // 4 - 1) else 6)
            preview.append(255 - (sum(column) * 255 + area // 2) // area)
    compare(name, "preview-4x", lambda: tc.expand_region(packed, W, H, 0, 0, W, H, W // 4, H // 4),
            None, lambda a, b: a.tobytes() == preview)

    def texture(radius):
        dst = bytearray(packed)
        tc.texturize(dst, W, H, radius)
        return dst

    pattern = Image.frombytes("1", (W, H), (b"\x33" * (W // 4) + b"\xcc" * (W // 4)) * (H // 4))
    compare(name, "texture-0", lambda: texture(0), lambda: ImageChops.logical_and(mask, pattern),
            lambda a, b: a[:-1] == b.tobytes())

    def cleanup():
        dst = bytearray(packed)
        tc.clean_isolated_dots(dst, W, H, dot_size=2, cell_size=8)
        return dst

    expected = clean.tobytes()
    compare(name, "clean-dots", cleanup, None, lambda a, b: a[:-1] == expected)

    # Protected texture should keep the isolated pixels and pairs in this fixture.
    solids = Image.new("1", (W, H))
    draw = ImageDraw.Draw(solids)
    step = int(name.split("-")[1])
    for y in range(129, H - 160, step):
        for x in range(259, W - 320, step):
            draw.rectangle((x, y, x + 31, y + 23), fill=255)
    expected = ImageChops.logical_or(ImageChops.logical_and(solids, pattern),
                                     ImageChops.logical_xor(mask, solids)).tobytes()
    compare(name, "texture-3", lambda: texture(3), None, lambda a, b: a[:-1] == expected)


if __name__ == "__main__":
    tc.set_num_threads(1)
    print("sample,operation,runs,tiffcodec_ms,pillow_ms,speedup,verify")
    for args in samples():
        benchmark(*args)
