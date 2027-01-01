# Performance on packed 1-bit images

## Benchmark your own files

After building from source and installing Pillow, run `python benchmarks/bench_real.py image.tif --runs 5` from the repository root on trusted, stripped 1-bit TIFFs. Use `--rps 256` to fix the output strip height or `--details` to see additional comparisons.

Automatic selection shortlists at most one alternative per base layout, then compares adjacent strips byte for byte. It switches only if the share of repeated rows increases by at least five percentage points. Only the selected layout is timed. Use `--fixed` to keep the base layout.

The [published i3-13100 results](i3-13100.md) used the earlier timing-based selection rule. The current benchmark can choose different strip heights on the same files.

The reuse column reports the percentage of rows skipped during decoding. Pillow materializes the full raster. On repeating images the two paths perform different amounts of work. The benchmark prepares a packed raster in memory even when the timed decoder streams. Use `--stream-only` for the original strip layout without that preparation.

[Core i3-13100 experiment on 37 files](i3-13100.md) · [Measurements and decoder peak memory](i3-13100.csv)

See also [streaming memory use and image operations](operations.md), including a 10-gigapixel sheet and comparisons with Pillow.

**Scope.** These measurements describe four large 1-bit production TIFFs and two generated bilevel rasters. Long runs and repeated rows favor tiffcodec. Dense, irregular detail can erase that advantage. Do not extrapolate these timings to grayscale, RGB, arbitrary binary data or all bilevel TIFFs.

## Production TIFFs

Image IDs follow input order. The original images are omitted from this release. Their dimensions and exact packed byte counts are in [production.csv](production.csv). The synthetic cases below let anyone exercise the same harness without these files.

### Deflate level 9

Each pair shows **tiffcodec / libdeflate**. Lower is better for time and size. Speedup is libdeflate time divided by tiffcodec time.

| Sample | Encode ms | Decode ms | KiB | Encode speedup | Decode speedup |
|---|---:|---:|---:|---:|---:|
| image-1 | 250.02 / 689.77 | 9.34 / 19.55 | 910.93 / 916.14 | 2.76× | 2.09× |
| image-2 | 373.17 / 842.76 | 12.13 / 22.97 | 567.13 / 631.84 | 2.26× | 1.89× |
| image-3 | 699.75 / 1,124.96 | 18.70 / 33.90 | 2,891.56 / 2,931.67 | 1.61× | 1.81× |
| image-4 | 2,176.71 / 3,862.31 | 46.96 / 62.87 | 10,610.04 / 11,101.86 | 1.77× | 1.34× |

### Deflate level 10

Level 10 is optional. It spends more time searching for shorter encodings. Each library defines its own level scale. These single-run results are indicative.

| Sample | Encode ms | Decode ms | KiB | Encode speedup | Decode speedup |
|---|---:|---:|---:|---:|---:|
| image-1 | 2,801.49 / 5,163.97 | 9.96 / 20.06 | 804.23 / 850.57 | 1.84× | 2.01× |
| image-2 | 4,678.74 / 7,211.58 | 12.15 / 23.90 | 474.84 / 666.63 | 1.54× | 1.97× |
| image-3 | 6,612.30 / 8,137.90 | 20.58 / 35.48 | 2,671.97 / 2,765.23 | 1.23× | 1.72× |
| image-4 | 32,992.86 / 22,407.89 | 46.35 / 61.11 | 10,298.28 / 10,301.18 | 0.68× | 1.32× |

Image 4 is a useful trade-off. At level 10, tiffcodec took 33.0 s against 22.4 s for libdeflate and saved just 2,969 bytes. The [archive CSV](archive.csv) includes exact byte counts.

### LZW and Group 4

Single-thread tiffcodec strip throughput in decimal MB/s of packed pixels. G4 produced the smallest stream on images 1–3. On image 4 Deflate was smaller.

| Sample | LZW encode | LZW decode | G4 encode | G4 decode |
|---|---:|---:|---:|---:|
| image-1 | 1,887 | 8,446 | 5,394 | 8,594 |
| image-2 | 1,742 | 9,732 | 6,101 | 14,909 |
| image-3 | 1,004 | 5,399 | 2,423 | 3,540 |
| image-4 | 166 | 1,452 | 256 | 261 |

## Reproducible inputs

Both cases are 16,384 × 4,096 pixels, or 8 MiB packed. The generator is in [bench.py](bench.py). The bands sample has a solid stripe and a halftone stripe on an otherwise empty background. Noise comes from Python's seeded random generator. The benchmarks operate directly on these packed rows.

| Sample | Encode ms | Decode ms | KiB | Encode speedup | Decode speedup |
|---|---:|---:|---:|---:|---:|
| bands | 12.04 / 32.79 | 0.63 / 1.35 | 16.42 / 17.22 | 2.72× | 2.14× |
| noise | 385.86 / 128.27 | 0.66 / 0.94 | 8,193.30 / 8,192.75 | 0.33× | 1.44× |

On noise, the Deflate streams were both slightly larger than the input. G4 expanded 8 MiB to about 16.9 MiB. Check the [complete synthetic measurements](synthetic.csv) for LZW, G4 and Pillow.

**Pillow timing has a different scope.** The optional Pillow test measures saving a TIFF to memory and loading its pixels. Image creation and opening the header are outside the timer. Pillow expands 1-bit data to one byte per pixel internally. Its output size includes TIFF metadata, its strip layout can differ and its compression settings use Pillow defaults. The CSV records requested rows per strip. These results cannot establish a native codec speedup over libtiff.

## How to run

Build the library first using the [project instructions](../README.md). Install Pillow and supply your own libdeflate library to enable the reference measurements. Replace the example paths below. Omit `--libdeflate` to run only the built-in codecs. On Linux supply a path to the shared object.

```sh
python -m pip install Pillow==12.3.0
python benchmarks/bench.py --runs 3 --pillow --libdeflate ./libdeflate.dll
python benchmarks/bench.py --runs 3 --libdeflate ./libdeflate.dll a.tif b.tif c.tif d.tif
python benchmarks/bench.py --runs 1 --level 10 --deflate-only --libdeflate ./libdeflate.dll a.tif b.tif c.tif d.tif
```

Standard output is CSV. Build information goes to standard error. Use trusted classic TIFFs with MSB-first strips and no predictor. The harness disables Pillow's pixel limit for large files and keeps multiple buffers in memory. Avoid `--pillow` on large pages unless you have enough RAM.

## Measurement details

- Windows 11 x64, Intel Xeon E5-2673 v3 at 2.40 GHz, MinGW-w64 GCC 13, x86-64-v3, Haswell tuning, O3, LTO and OpenMP. CPython 3.14.6, Pillow 12.3.0, libdeflate 1.26 x64. One worker, one machine.
- Source decoding, row padding normalization, rechunking and verification are outside the timed sections. Deflate uses up to 1 MiB per strip. G4 and LZW use up to 4 MiB. Strips contain whole rows.
- The two Deflate implementations receive identical inputs and strip boundaries. Each produces independent zlib streams. Each decoder reads its own encoder's output. Encoded sizes sum the stream lengths. tiffcodec skips Adler-32 validation on decode. Both paths verify output against the input byte for byte outside the timer.
- Measurements include Python call overhead and copies of compressed bytes. tiffcodec allocates compressed output per strip. libdeflate reuses its contexts and destination buffers. Decode uses preallocated buffers. No disk I/O or TIFF parsing is timed in the native tests.
- Level 9 and synthetic results use the fastest encode and fastest decode of three runs independently. Level 10 uses one run. Small differences may reflect system load. The production corpus is small and results are per file.
