# tiffcodec

A C library for large **1-bit TIFFs**, with Python bindings and helpers for reading and writing packed images. It supports TIFF LZW, CCITT Group 4 (T.6) and zlib-wrapped Deflate. Rows stay packed at eight pixels per byte during compression, cropping, rotation and copying.

## Where it helps

Long runs of white or black pixels and repeated scanlines are common in print separations. The encoder has fast paths for these patterns. On four production 1-bit TIFFs, Deflate level 9 encoded **1.61–2.76×** and decoded **1.34–2.09×** as fast as libdeflate 1.26 at level 9 on the test machine.

**These results apply only to the tested packed 1-bit TIFFs.** Even at one bit per pixel, content matters. On reproducible random bits, tiffcodec took 386 ms to encode versus 128 ms for libdeflate. The measurements say nothing about grayscale, RGB or general file compression.

[Benchmark report](benchmarks/README.md) · [Raw measurements](benchmarks/production.csv) · [Run the benchmark](benchmarks/bench.py)

## Build

Use an x86-64 machine with at least the x86-64-v2 instruction set. The native library uses GCC and OpenMP. Python 3.11 or newer is recommended. The bindings use the standard library. Pillow is only needed for benchmarking.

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

Run from the repository root. This creates a small TIFF with black and white stripes and reads it back.

```python
import sys
sys.path.insert(0, "python")

import tiffcodec
from tiff_container import write_tiff
from tiff_reader import read_1bit_tiff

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
