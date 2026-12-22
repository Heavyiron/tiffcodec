# Streaming and image operations

## A 100,000 × 100,000 sheet

The [streaming benchmark](streaming.py) places a solid 1,000 × 1,000 mark at 100 positions along the diagonal. Every row has ink. All placements share one 125,001-byte guarded buffer. The process never constructs a full raster or a full-size reference image.

| Rows per strip | Strip count | Bytes of pixels per strip | G4 TIFF bytes | Render and write | Peak working set |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 100,000 | 12,500 | 4,238,174 | 3.946 s | 40.6 MiB |
| 128 | 782 | 1,600,000 | 73,506 | 1.894 s | 27.8 MiB |
| 512 | 196 | 6,400,000 | 49,082 | 1.104 s | 41.9 MiB |

Each measurement uses a fresh process, one worker and one run. Timing covers rendering, G4 encoding and writing a temporary TIFF through file close. It excludes verification and does not guarantee a disk flush. The Windows peak working set includes Python, native allocations, strip metadata and source buffers. The process peak was unchanged after verification in these runs. See [streaming.csv](streaming.csv) for byte counts.

The verifier reopens the TIFF with `CompressedTiffSource`, holds the encoded file in memory and requests one strip per batch. It checks all 100,000 decoded rows against their expected packed bytes, including the last partial strip. Each G4 strip restarts compression. A one-row strip loses inter-row redundancy and creates more offset and byte-count records, which helps explain both the larger file and the higher memory peak compared with 128 rows.

This sparse, repetitive example demonstrates bounded output raster memory. A large collection of unique source buffers, a poorly compressible input file, additional workers or neighborhood filters will change the peak. The input decoder always needs room for at least one source strip.

## Packed operations versus Pillow

[operations.py](operations.py) generates two 8,192 × 4,096 ink masks. Both contain 32 × 24 rectangles, close pairs of dots and isolated pixels. The grid pitch is either 512 or 64 pixels. Both samples have white margins. These synthetic measurements do not predict performance on other image structures.

Times are medians in milliseconds. Each pair is **tiffcodec / Pillow**. Speedup is Pillow time divided by tiffcodec time.

| Operation | Grid 512 | Speedup | Grid 64 | Speedup |
| --- | ---: | ---: | ---: | ---: |
| Find ink bounds | 0.1040 / 3.5826 | 34.45× | 0.0900 / 2.1690 | 24.10× |
| Crop | 2.7041 / 7.3496 | 2.72× | 3.0540 / 8.3315 | 2.73× |
| Rotate 90° | 3.3102 / 61.6669 | 18.63× | 4.6621 / 61.0187 | 13.09× |
| Rotate 180° | 1.2914 / 24.5405 | 19.00× | 1.5817 / 24.7332 | 15.64× |
| Rotate 270° | 3.2960 / 63.9202 | 19.39× | 4.7736 / 63.8087 | 13.37× |
| Gray8, 1:1 | 32.3431 / 30.0728 | 0.93× | 30.7822 / 29.2851 | 0.95× |
| Texture without protection | 1.4329 / 26.6516 | 18.60× | 1.4409 / 34.1171 | 23.68× |

Pillow starts with a mode 1 image in memory. tiffcodec starts with a packed buffer and a guard byte. Input construction and polarity normalization are outside the timer. Packed ink bits correspond to nonzero pixels in Pillow for geometry and mask operations. For grayscale conversion, ink maps to zero. Every run checks the bounding box or all output pixels against Pillow outside the timer.

- Crop uses the same tight ink bounds. Rotation uses a fresh blank packed canvas and a rotated OR blit, compared with Pillow transpose. Both paths include result allocation.
- Gray8 includes constructing the returned Pillow image. At 1:1, Pillow's direct conversion was quicker on both grids. If the caller already has a destination buffer, see the separate timings below.
- The unprotected texture comparison applies the same checkerboard mask. tiffcodec copies the packed input before modifying it. Pillow uses a prebuilt mask and `ImageChops.logical_and`.

### Operations timed separately

| Operation | Grid 512, ms | Grid 64, ms |
| --- | ---: | ---: |
| Gray8, reused destination | 3.6938 | 3.8578 |
| Preview, 4× reduction | 7.5017 | 17.0039 |
| Clean isolated dots | 4.6003 | 9.5353 |
| Texture with protection | 6.3576 | 6.4661 |

The reusable Gray8 buffer is allocated before timing and checked against Pillow conversion. The 4× reduction builds a Pillow image and uses a clipped 6 × 6 neighborhood for interior samples. An independent scalar calculation verifies every output pixel. Pillow's `reduce(4)` uses a different footprint, so its time is omitted.

Protected texture uses radius 3. Its expected result masks the solid rectangles and leaves the dots intact. Cleanup uses `dot_size=2` and `cell_size=8`. The reference retains every close pair and removes each isolated pixel. Both timings include a packed input copy. See [operations.csv](operations.csv) for raw results.

## Reproduce

Windows 11 x64, Xeon E5-2673 v3, tiffcodec v1.0.0 x86-64-v3 DLL, CPython 3.14.6, Pillow 12.3.0 and psutil 7.2.2. One native thread. Each image operation has one warm-up and seven timed runs with alternating order.

From the repository root, [build the library](../README.md#build) or put the matching [Windows DLL](https://github.com/Heavyiron/tiffcodec/releases/tag/v1.0.0) in `python/`. Run each streaming case in its own process so previous allocations do not affect the peak.

```sh
python -m pip install Pillow==12.3.0 psutil==7.2.2
python benchmarks/streaming.py --rows 1
python benchmarks/streaming.py --rows 128
python benchmarks/streaming.py --rows 512
python benchmarks/operations.py
```

[Codec measurements](README.md) use a different harness and cover compression and decompression.
