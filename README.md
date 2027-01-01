# tiffcodec

A C library for large **1-bit TIFFs**, with Python bindings and helpers for reading and writing packed images. It supports TIFF LZW, CCITT Group 4 (T.6) and zlib-wrapped Deflate. Rows stay packed at eight pixels per byte during compression, cropping, rotation and copying.

[Streaming](#process-a-sheet-without-allocating-the-full-raster) · [Image operations](#working-directly-with-packed-1-bit-images) · [Benchmarks](benchmarks/README.md) · [Build](#build) · [Windows DLLs](https://github.com/Heavyiron/tiffcodec/releases/tag/v1.0.3)

## Install on Windows x64

Use 64-bit Python 3.11 or newer on an x86-64-v2 or newer CPU. The wheel includes both native DLLs. No compiler or additional Python dependencies are required for packed image operations.

~~~powershell
python -m pip install tiffcodec
~~~

For Pillow previews use `python -m pip install "tiffcodec[pillow]"`. The loader selects v3 when Windows reports AVX2. Set `$env:TIFFCODEC_CPU = "v2"` before importing the package on machines without full x86-64-v3 support.

For Linux or local development see [Build](#build). To run the examples against a source checkout after building, set `PYTHONPATH` to the repository's `python` directory and import `read_1bit_tiff` from `tiff_reader` and `write_tiff` from `tiff_container`.

## How much work can a TIFF reader skip?

In a single-thread Core i3-13100 run on two blank 1-bit sheets, **Pillow's peak working set was about 168× and 221× as large** as tiffcodec's during LZW decoding.

| Sheet | tiffcodec peak | Pillow peak | Pillow / tiffcodec |
| --- | ---: | ---: | ---: |
| 75,307 × 75,307 | 32.5 MiB | 5,445.2 MiB | 167.5× |
| 100,535 × 75,307 | 32.9 MiB | 7,257.7 MiB | 220.6× |

Each peak includes Python, libraries and compressed input in a fresh decoder process. Pillow materializes the full raster. The reuse path does not. Timing ratios on repeating content compare different amounts of work.

On the first sheet, the LZW reader decoded two strips and reused the previous buffer for 168 more. It delivered **99.3% of the rows** without decoding them again. On a detailed 44,409 × 64,252 raster, it reused **0%**. The first case took 1.2 ms in memory. The second took 90.1 ms despite having about half as many pixels.

On 37 packed **1-bit TIFFs** (Core i3-13100, one thread), the median per-file Deflate speedup over libdeflate was **2.85× for encoding and 1.59× for decoding** at level 9. Median payload reduction was **2.26%**. Among the 15 files reporting 0.0% decode reuse the corresponding results were 1.94×, 1.33× and 1.79%.

This was a single pass per tested method and layout, with automatic strip selection. Times exclude file I/O and tuning. The streaming reader can return the same buffer repeatedly. Applications materializing every pixel still pay for those writes.

[Why strip height changes the result, with an eight-row Python example](benchmarks/i3-13100.md) · [All 259 measurements](benchmarks/i3-13100.csv)

## Reuse repeated strips in 1.0.3

For stripped 1-bit LZW, Group 4 and Deflate input, the reader compares adjacent compressed strips of equal height. Identical strips share the decoded pixels. Direct transcoding also reuses the encoded bytes.

~~~python
import tiffcodec as tc

src = tc.read_compressed_tiff("input.tif")
black = tc.ink_pixels(tc.iter_packed_strips(src), src.width, src.photometric)
with open("output.tif", "xb") as out:
    tc.transcode_tiff(src, out, "deflate", dpi=1200)
~~~

Each operation above makes one pass. Compressed input stays in memory. The full decoded image is never allocated. Use FillOrder 1 and Predictor 1. The writer produces a single classic TIFF with the original dimensions and polarity. By default it keeps the source strip boundaries. Supply the desired DPI explicitly. Other metadata is omitted.

**Source checkout only.** Build the native library and Python bindings from the same revision. The published 1.0.3 wheel and DLLs do not include strip resizing. Pass a positive integer such as `rows_per_strip=256` to `iter_packed_strips`, `iter_transcoded_strips` or `transcode_tiff` to split or join input strips with one extra output buffer. The last strip may be shorter. Reuse refers to the previous **output** strip.

`iter_packed_strips` yields immutable blocks with a `same` flag. Keep them in order. `scale_rows` supports vertical nearest-neighbor scaling with a continuous phase. `map_neighbors` accepts a position-independent filter with a radius up to one regular strip. `encode_blocks` yields compressed payloads. The native API adds `tc_strip_reader_create`, `tc_strip_reader_read` and `tc_strip_reader_destroy`.

On a 709 MB packed 1-bit blank image with 168 repeated strips out of 170, in-memory transcoding on a Core i3-13100 took 14.89 → 1.27 ms for LZW, 13.43 → 1.28 ms for G4 and 30.77 → 1.49 ms for Deflate level 9. Both paths reused decoded pixels. The second also reused encoded output. These are single-thread medians of eight runs excluding disk I/O. Images without repeated strips should see little benefit from this optimization.

## Process a sheet without allocating the full raster

A **100,000 × 100,000** page needs 10 GB as Gray8 or 1.25 GB as packed bits. **You can skip both full-page allocations.** One packed row is just 12,500 bytes. Process each decoded row while its strip is in memory, or render and compress the output in strips.

On a [reproducible 10-gigapixel test](benchmarks/operations.md), a single worker wrote the sheet as a Group 4 TIFF and decoded it back for verification. The process peaked at **27.8 MiB** with 128 rows per strip. The test reuses a single 1,000 × 1,000 mark at 100 positions. All 100,000 rows were checked. Memory use depends on the source material and strip layout.

| Output rows per strip | Packed pixels per strip | Peak process working set | Write time |
| ---: | ---: | ---: | ---: |
| 1 | 12,500 B | 40.6 MiB | 3.95 s |
| 128 | 1,600,000 B | 27.8 MiB | 1.89 s |
| 512 | 6,400,000 B | 41.9 MiB | 1.10 s |

A one-row strip minimizes the pixel buffer, but it produces 100,000 strip records. The bookkeeping alone can outweigh the savings. Start with 128 rows and one worker if memory is tight.

### Read one row at a time

This example finds the first and last nonblank rows without decoding the entire page at once. Run it on a trusted, stripped 1-bit TIFF. A row is a view into a reused buffer. Consume it before advancing to the next batch.

```python
import tiffcodec as tc

src = tc.CompressedTiffSource("page.tif")
first = last = None
try:
    stride = src.row_bytes
    for top, count, buf in src.iter_batches(budget_bytes=128 * stride):
        tc.clear_pad_bits(buf, src.width, count)
        view = memoryview(buf)
        for i in range(count):
            row = view[i * stride:(i + 1) * stride]
            if any(row):
                if first is None:
                    first = top + i
                last = top + i
finally:
    src.close()
print(first, last)
```

For fast margin detection, call `tc.find_bbox(buf, src.width, count)` once per batch and add `top` to its vertical coordinates. The loop above illustrates individual row access.

**Input memory.** `CompressedTiffSource` reads the entire encoded file into memory. The decode buffer fits at least one complete source strip, even if it exceeds the budget. A single-strip TIFF can therefore require a full decoded page. For tiled images or a small region, see `read_1bit_tiff(path, crop_box=...)` in [tiff_reader.py](python/tiff_reader.py).

### Write one strip at a time

[render_sheet_streaming](python/streaming_canvas.py) places packed items onto a temporary band, compresses it with G4 or LZW and writes the strips in order. The item buffers remain resident. Reuse the same buffer for repeated placements. More workers can keep more bands in flight. Texture protection and dot cleanup also need neighboring rows, so the renderer includes overlap and writes just the core rows.

[Run the complete example](https://github.com/Heavyiron/tiffcodec/blob/9331bb21e9b6b3a8a14f60f6a49c6468b1367ebe/benchmarks/streaming.py) to generate and verify the 10-gigapixel TIFF. The benchmark was added after the `v1.0.0` tag, so it is not in that release's automatic source archive.

**Windows x64, no compiler required:**

1. Extract the [source ZIP at the benchmark commit](https://github.com/Heavyiron/tiffcodec/archive/9331bb21e9b6b3a8a14f60f6a49c6468b1367ebe.zip). Its native source and Python bindings match the v1.0.0 tag.
2. Download a DLL and `SHA256SUMS.txt` from the [v1.0.0 release](https://github.com/Heavyiron/tiffcodec/releases/tag/v1.0.0). Choose v2 if unsure; v3 requires full x86-64-v3 support. Verify the SHA-256 hash as described in the release notes, then place the DLL in the extracted ZIP's `python/` directory.
3. From the extracted source directory, run these commands with 64-bit Python 3.11 or newer:

```powershell
python -m pip install psutil
python benchmarks/streaming.py --rows 128
```

This benchmark uses the bindings in the checkout, not the installed PyPI package. On Linux, run `bash build-linux.sh` from the same source directory, then `python3 benchmarks/streaming.py --rows 128` (no `psutil` required).

The final CSV column, `rows_verified`, should be `100000`. Timing and peak memory vary by machine and operating system.

## Working directly with packed 1-bit images

| Task | Python | C | How it works |
| --- | --- | --- | --- |
| Find blank margins | `find_bbox`, `crop` | `tc_find_bbox`, `tc_crop` | Find the tight bounds of black pixels using early-exit scans and word-level operations. Python returns `None` for a blank page. Right and bottom coordinates are exclusive. |
| Rotate and place artwork | `blit_or`, `blit_or_rect` | `tc_blit_or_rotate`, `tc_blit_or_rect` | Use `blit_or` for 0°, 90°, 180° or 270° clockwise. The fused crop in `blit_or_rect` supports 0° and 180°. Quarter turns use tiled bit transposition with SIMD kernels. Placement clips at the sheet edges and needs no full-size rotated copy. |
| Render a preview | `expand_region_into`, `expand_region` | `tc_expand_region_into`, `tc_expand_region_checked` | Crop, scale and rotate into Gray8, RGB or RGBA. Strong reductions use area averaging. Reuse an output buffer with a custom stride and offset, or return a Pillow image with `expand_region`. |
| Texture solid areas | `texturize`, `texturize_ex` | `tc_texturize_ex`, `tc_texturize_pattern` | Apply a checkerboard mask in place. The radius controls protection of fine features. A row offset keeps the pattern aligned across strips. The C API also accepts a repeating 8×8 mask. |
| Remove stray dots | `clean_isolated_dots` | `tc_clean_isolated_dots` | Identify connected components from runs of black pixels. Remove a component only if its bounding box fits the size threshold and no neighboring component is within the configured clearance. Nearby halftone dots therefore help protect each other. |

### Trim, rotate and render a preview

This example uses the Python bindings and Pillow. It trims a page, rotates the artwork clockwise onto a blank sheet and produces a preview at one quarter of the rotated dimensions.

```python
import tiffcodec as tc
from tiffcodec import read_1bit_tiff

pixels, width, height = read_1bit_tiff("page.tif")
bounds = tc.find_bbox(pixels, width, height)
if bounds is None:
    raise SystemExit("Blank page")

art, w, h = tc.crop(pixels, width, height, bounds)
sheet = tc.new_canvas(h, w)
tc.blit_or(sheet, h, w, art, w, h, 0, 0, angle_cw=90)
preview = tc.expand_region(sheet, h, w, 0, 0, h, w, max(1, h // 4), max(1, w // 4))
preview.save("preview.png")
```

[Image benchmarks](benchmarks/operations.md) compare bounds, crop, rotation, expansion and masking against Pillow on two synthetic grids. Protected texturing and isolated-dot removal have separate timings and pixel checks.

## LZW in 1.0.2

The decoder chooses a dictionary layout for each strip. At an expansion ratio of 8:1 or higher it tracks repeated bytes so it can fill runs directly. For denser data it stores string positions and lengths together. The encoder has a separate path for uniform strips.

**Short strips now report an error.** If LZW produces fewer bytes than the strip dimensions require, the native strip functions return `-1` and zero-fill the missing suffix. Batch decoding reports the first affected strip. The Python strip wrappers raise `RuntimeError`. Previously, any nonempty prefix counted as success. For partial recovery use `tc_decompress_strip_preview_checked`, which reports complete rows. The length check does not require an end marker once the requested bytes are available.

On 33 production 1-bit TIFFs, the v3 DLL decoded 16 faster and 17 slower than the v1.0.0 DLL also used in 1.0.1. The sum of median times rose from 2.385 s to 2.481 s (+4.0%). All packed output bytes matched. [Per-file timings](benchmarks/lzw-1.0.2.csv) cover native single-thread decoding of the original strips in memory on a Xeon E5-2673 v3. Each DLL ran once to warm up and five times for measurement, alternating order and reusing the output buffer. The original files are not distributed.

A separate run on the four 1-bit images from the production benchmark used the same CPU, DLLs and thread count. Each pair shows **1.0.0 / 1.0.2** in milliseconds (median of five, lower is better). Encoding used strips of up to 4 MiB. Both versions emitted byte-identical streams on these images.

| Image | Decode original strips | Encode | Decode re-encoded strips |
| --- | ---: | ---: | ---: |
| 1 | 16.37 / 14.79 | 60.71 / 51.97 | 12.81 / 10.62 |
| 2 | 20.06 / 18.27 | 88.83 / 68.43 | 16.01 / 12.87 |
| 3 | 30.81 / 31.70 | 158.19 / 149.01 | 27.05 / 27.58 |
| 4 | 97.90 / 105.14 | 868.26 / 825.62 | 97.27 / 103.82 |

## Codec performance

Long runs of white or black pixels and repeated scanlines are common in print separations. The encoder has fast paths for these patterns. On four production 1-bit TIFFs, Deflate level 9 encoded **1.61–2.76×** and decoded **1.34–2.09×** as fast as libdeflate 1.26 at level 9 on the test machine.

**These results apply only to the tested packed 1-bit TIFFs.** Even at one bit per pixel, content matters. On reproducible random bits, tiffcodec took 386 ms to encode versus 128 ms for libdeflate. The measurements say nothing about grayscale, RGB or general file compression.

[Benchmark report](benchmarks/README.md) · [Raw measurements](benchmarks/production.csv) · [Run the benchmark](benchmarks/bench.py)

## Build

Use an x86-64 machine with at least the x86-64-v2 instruction set. The native library uses GCC and OpenMP. Python 3.11 or newer is recommended. The bindings use the standard library. Install Pillow for the image-returning preview helper and the image and codec benchmarks.

### Windows x64

Install WSL with a Linux distribution and the MinGW-w64 cross-compiler. On Ubuntu, install `gcc-mingw-w64-x86-64` inside WSL. Run these commands in PowerShell from the repository root.

```powershell
.\build.bat
python tests/test_checked_codec.py python/tiffcodec_v2.dll
python tests/test_python.py
```

The build produces `python/tiffcodec_v2.dll` and `python/tiffcodec_v3.dll`. The Windows wrapper prefers the v3 build when the OS reports AVX2. On an x86-64-v3 machine you can also run `python tests/test_checked_codec.py python/tiffcodec_v3.dll` directly. Keep only the v2 DLL on systems without full v3 support.

### Linux x86-64

Install GCC with OpenMP support and Python 3. The build writes `python/libtiffcodec.so`.

```sh
bash build-linux.sh
bash tests/check-linux.sh
```

## Python example

This creates a small TIFF with black and white stripes and reads it back.

```python
import tiffcodec
from tiffcodec import read_1bit_tiff, write_tiff

width, height = 1024, 512
row = b"\xff\x00" * (width // 16)
pixels = row * height

write_tiff("stripes.tif", pixels, width, height, compression="g4")
packed, w, h = read_1bit_tiff("stripes.tif")
assert (w, h) == (width, height)
assert packed[:-1] == pixels  # the reader appends one zero guard byte

stream = tiffcodec.deflate_compress(pixels)  # default level 9
assert tiffcodec.deflate_decompress(stream, len(pixels)) == pixels
```

- **G4** works on packed bilevel rows. Try it first for sparse line art.
- **LZW** uses TIFF early change. The reader also supports older streams.
- **Deflate** writes zlib streams. Level 0 stores data, levels 1–9 select normal compression and level 10 enables an opt-in archive parser. Use `deflate_compress(pixels, level=10)` to try it. The TIFF writer uses level 9.

The reader handles classic single-image bilevel TIFF strips and tiles. The writer emits classic stripped TIFF. Plan for 32-bit file offsets. The buffer convention is MSB first, with 1 representing black and `(width + 7) // 8` bytes per row. Clear unused bits in the last byte of each row.

## Native API and limits

Start with [src/tiffcodec.h](src/tiffcodec.h). Call `tc_init()` before starting worker threads. Release returned native allocations with `tc_free()`. Packed bit operations require an extra zero guard byte after the image, as described in [bitblit.h](src/bitblit.h).

Use trusted inputs and bound image dimensions and memory use in the calling application. Some decoding APIs can return a prefix. Check the returned byte count against the expected length. The Deflate decoder skips the Adler-32 check. Verify integrity separately when it matters.

## License

[MIT](LICENSE)
