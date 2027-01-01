#ifndef TIFFCODEC_H
#define TIFFCODEC_H

#include <stdint.h>
#include <stddef.h>

#if defined(_WIN32)
  #define TC_API __declspec(dllexport)
#else
  #define TC_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Generic byte-buffer LZW (TIFF6 / Adobe "early change" variant) ---- */
TC_API int tc_lzw_compress_strips_parallel_ex(const uint8_t *pixels, int width, int height,
                                    int rows_per_strip, uint8_t **out, size_t *out_len,
                                    uint32_t **offsets, uint32_t **counts,
                                    int *n_strips, int nthreads);

TC_API int  tc_lzw_compress(const uint8_t *data, size_t len, uint8_t **out, size_t *out_len);
/* Returns bytes written, up to out_cap, or -1 if no prefix can be decoded.
 * Fixed-width return preserves the negative error sentinel on Win64. */
TC_API int64_t tc_lzw_decompress_ex(const uint8_t *data, size_t len, uint8_t *out, size_t out_cap,
                                     int early_change);
/* file_size: length of the valid region starting at filedata. Strip
 * offsets/counts are untrusted IFD content; the codec validates every
 * strip's [offset, offset+count) against this and never reads outside.
 * Short LZW strips are zero-padded and return -1. failed_strip reports
 * the first failing strip, or -1 on success. */
TC_API int tc_lzw_decompress_strips(const uint8_t *filedata, size_t file_size,
                                     const uint32_t *strip_offsets, const uint32_t *strip_byte_counts,
                                     int n_strips, int rows_per_strip, int width, int height,
                                     uint8_t *out, int early_change, int *failed_strip);

/* ---- CCITT G4 / T.6 for 1bpp packed images (bit==1 => black) ---- */
TC_API int tc_g4_compress(const uint8_t *pixels, int width, int height,
                           uint8_t **out, size_t *out_len);
TC_API int tc_g4_decompress(const uint8_t *data, size_t data_len,
                             int width, int height, uint8_t *out);
/* Like tc_g4_decompress, taking a file-relative offset and count.
 * Returns 0 only for a complete strip; on truncation preserves whole rows
 * and zero-fills the remainder. */
TC_API int tc_g4_decompress_one_strip(const uint8_t *filedata, size_t file_size,
                                      uint32_t offset, uint32_t count,
                                      int width, int rows, uint8_t *out);
/* file_size: see tc_lzw_decompress_strips. */
TC_API int tc_g4_decompress_strips(const uint8_t *filedata, size_t file_size,
                                    const uint32_t *strip_offsets, const uint32_t *strip_byte_counts,
                                    int n_strips, int rows_per_strip, int width, int height,
                                    uint8_t *out, int *failed_strip);

/* Strip-level parallel G4 compression with an explicit OpenMP team size
 * (nthreads <= 0 = inherit the calling thread's width). */
TC_API int tc_g4_compress_strips_parallel_ex(const uint8_t *pixels, int width, int height,
                                              int rows_per_strip,
                                              uint8_t **out, size_t *out_len,
                                              uint32_t **strip_offsets,
                                              uint32_t **strip_byte_counts,
                                              int *n_strips, int nthreads);

/* Recommended rows_per_strip for G4-compressing a width x height 1bpp image with
 * up to nthreads threads: ~4 strips per thread, each 256 KB..4 MB of raw pixels
 * (single big strips when nthreads <= 1 or the image is <= 1 MB). In [1, height]. */
TC_API int tc_g4_suggest_rows_per_strip(int width, int height, int nthreads);

/* ---- 1bpp bit-level ops: bbox/crop/rotate/blit, no 8-bit expansion ---- */
TC_API int tc_find_bbox(const uint8_t *buf, int width, int height,
                         int *left, int *top, int *right, int *bottom);
TC_API uint8_t *tc_crop(const uint8_t *buf, int width, int height,
                         int left, int top, int right, int bottom,
                         int *out_width, int *out_height);
TC_API void tc_blit_or(uint8_t *dst, int dst_width, int dst_height,
                        const uint8_t *src, int src_width, int src_height,
                        int dst_x, int dst_y);
TC_API void tc_blit_or_rotate(uint8_t *dst, int dst_width, int dst_height,
                               const uint8_t *src, int src_width, int src_height,
                               int dst_x, int dst_y, int angle_cw);
/* Crop [left,top)-[right,bottom) of src, optionally rotate 0/180, and OR it
 * into dst at (dst_x,dst_y) in ONE call, with no intermediate buffers.
 * src needs the guard byte.
 * angle_cw other than 0/180 is a no-op. */
TC_API void tc_blit_or_rect(uint8_t *dst, int dst_width, int dst_height,
                             const uint8_t *src, int src_width, int src_height,
                             int left, int top, int right, int bottom,
                             int dst_x, int dst_y, int angle_cw);
TC_API void tc_invert(uint8_t *buf, int width, int height);
TC_API void tc_clear_pad_bits(uint8_t *buf, int width, int height);
/* Adds ink counts from row_count rows of stride bytes to width existing sums.
 * Each column has four slots: first and last byte offsets (inclusive, within
 * stride), a little-endian word mask (zero for wide spans), and the left/right
 * edge masks in the low/high 32 bits, respectively. */
TC_API void tc_accumulate_coverage(const uint8_t *packed, int stride, int row_count,
                                   const uint64_t *columns, int width, int64_t *sums);
/* Direct 1bpp packed region expansion with Crop, Scaling and Rotation */
TC_API void tc_expand_region(const uint8_t *packed, int src_w, int src_h,
                             int sx, int sy, int sw, int sh,
                             uint8_t *out, int out_w, int out_h,
                             int out_stride, int mode, int cr, int cg, int cb,
                             int angle_cw);
TC_API void tc_expand_region_into(const uint8_t *packed, int src_w, int src_h,
                                   int sx, int sy, int sw, int sh,
                                   uint8_t *out_base, size_t out_offset,
                                   int out_w, int out_h, int out_stride,
                                   int mode, int cr, int cg, int cb,
                                   int angle_cw);
/* These operations return 0 on success, -1 on allocation failure (the
 * canvas may be left partially processed in that case -- callers must
 * check the return value rather than assuming the operation happened). */
TC_API int tc_texturize_ex(uint8_t *canvas, int width, int height, int min_radius, int row_offset);
/* Repeating 8x8 mask, MSB first, origin at the top left of the sheet. */
TC_API int tc_texturize_pattern(uint8_t *canvas, int width, int height, int min_radius,
                                int row_offset, uint64_t pattern);
TC_API int tc_clean_isolated_dots(uint8_t *canvas, int width, int height, int dot_size, int cell_size);

/* Zero-copy variants for memory-mapped input: filedata is a raw pointer
 * into an mmap view (the C# side passes IntPtr directly; nothing is
 * marshaled or copied). Offsets are relative to filedata, same contract
 * as the byte[] versions. file_size is the number of valid bytes at
 * filedata: for an mmap view pass the REAL mapped length, not a
 * page-rounded view capacity -- the readable tail of the last page is
 * zero-fill, and an offset pointing into it would validate and silently
 * decode zeros instead of being rejected. */
TC_API int tc_g4_decompress_strips_ptr(const uint8_t *filedata, size_t file_size,
                                        const uint32_t *strip_offsets, const uint32_t *strip_byte_counts,
                                        int n_strips, int rows_per_strip, int width, int height,
                                        uint8_t *out, int *failed_strip);
TC_API int tc_lzw_decompress_strips_ptr(const uint8_t *filedata, size_t file_size,
                                         const uint32_t *strip_offsets, const uint32_t *strip_byte_counts,
                                         int n_strips, int rows_per_strip, int width, int height,
                                         uint8_t *out, int early_change, int *failed_strip);

/* Decode one LZW strip, retrying the alternate code-width rule if short.
 * scratch may be NULL or a separate buffer large enough for the strip.
 * Returns 0 only if the expected byte count is reached. A short decode
 * returns -1 and zero-pads the suffix. Use the preview API for partial rows. */
TC_API int tc_lzw_decompress_one_strip(const uint8_t *filedata, size_t file_size,
                                        uint32_t strip_offset, uint32_t strip_byte_count,
                                        int width, int rows,
                                        uint8_t *out, int early_change,
                                        uint8_t *scratch);

/* ---- Deflate (zlib wrapper) for TIFF Compression=8 (AdobeDeflate) ----
 * and 32946 (Deflate). Self-contained RFC 1950/1951 implementation, no
 * external zlib dependency.
 *
 * Each strip is an independent zlib stream (0x78 ... Adler-32), as TIFF
 * requires. Decompression auto-detects zlib-wrapped vs raw deflate by
 * the RFC 1950 header magic -- some writers emit bare RFC 1951 without
 * the zlib wrapper, and those files must still open.
 *
 * level: 0 = stored, 1..9 = compression level. Pass 9 for TIFF. */

TC_API int tc_deflate_compress(const uint8_t *data, size_t len, int level,
                                uint8_t **out, size_t *out_len);

/* Returns bytes written to out, up to out_cap, or -1 on decode failure.
 * The zlib Adler-32 trailer is not verified. */
TC_API int64_t tc_deflate_decompress_ex(const uint8_t *data, size_t len,
                                         uint8_t *out, size_t out_cap);

/* file_size: length of the valid region starting at filedata. Strip
 * offsets/counts are untrusted IFD content; every strip's
 * [offset, offset+count) is validated against file_size and never read
 * outside. A decoded prefix is retained and only the remainder is zero-padded.
 * failed_strip reports the first strip with no decoded bytes, or -1. */
TC_API int tc_deflate_decompress_strips(const uint8_t *filedata, size_t file_size,
                                         const uint32_t *strip_offsets,
                                         const uint32_t *strip_byte_counts,
                                         int n_strips, int rows_per_strip,
                                         int width, int height,
                                         uint8_t *out, int *failed_strip);

/* Zero-copy variant for memory-mapped input: filedata is a raw pointer
 * into an mmap view (the C# side passes IntPtr directly; nothing is
 * marshaled or copied). file_size is the number of valid bytes at
 * filedata -- for an mmap view pass the REAL mapped length, not a
 * page-rounded view capacity (see the G4/LZW _ptr comments above for
 * the full rationale). */
TC_API int tc_deflate_decompress_strips_ptr(const uint8_t *filedata, size_t file_size,
                                             const uint32_t *strip_offsets,
                                             const uint32_t *strip_byte_counts,
                                             int n_strips, int rows_per_strip,
                                             int width, int height,
                                             uint8_t *out, int *failed_strip);

/* Strip-level parallel Deflate compression. Each strip is its own zlib
 * stream, concatenated with even-byte alignment (same layout contract as
 * tc_g4_compress_strips_parallel_ex). Caller frees *out, *strip_offsets
 * and *strip_byte_counts with tc_free(). nthreads <= 0 = inherit the
 * calling thread's OpenMP width. */
TC_API int tc_deflate_compress_strips_parallel_ex(const uint8_t *pixels,
                                                   int width, int height,
                                                   int rows_per_strip, int level,
                                                   uint8_t **out, size_t *out_len,
                                                   uint32_t **strip_offsets,
                                                   uint32_t **strip_byte_counts,
                                                   int *n_strips, int nthreads);

/* Lean single-strip Deflate decode for row-by-row streaming callers.
 * filedata/file_size bound the whole file; strip_offset/count are
 * file-absolute. Returns 0 if any bytes decode (a short strip is zero-padded);
 * -1 if none decode. */
TC_API int tc_deflate_decompress_one_strip(const uint8_t *filedata, size_t file_size,
                                            uint32_t strip_offset, uint32_t strip_byte_count,
                                            int width, int rows, uint8_t *out);
											
TC_API int tc_accumulate_coverage_checked(const uint8_t *packed, size_t packed_cap, int stride,
    int row_count, const uint64_t *columns, int width, int64_t *sums);

/* Capacity-aware entry points for managed interop. Declared lengths must describe live buffers.
 * Full-image decode ignores extra strip entries and treats negative RowsPerStrip as an unsigned
 * TIFF value exceeding the image height. Invalid arguments zero the image if it fits out_cap. */
TC_API int tc_decompress_strips_checked(int compression, const uint8_t *filedata, size_t file_size,
    const uint32_t *offsets, size_t offsets_len, const uint32_t *counts, size_t counts_len,
    int rows_per_strip, int width, int height, uint8_t *out, size_t out_cap,
    int early_change, int *failed_strip);
/* One reader per traversal. Keep filedata immutable and alive up to destroy.
 * Pixels are raw packed MSB-first bytes (FillOrder=1); photometric handling
 * belongs to the caller. The returned read-only view expires on the next
 * read or destroy. No sharing a reader between concurrent traversals. */
typedef struct TCStripReader TCStripReader;
TC_API TCStripReader *tc_strip_reader_create(int compression, const uint8_t *filedata,
                                             size_t file_size, int width, int max_rows);
/* Returns 0 on decode, 1 on exact reuse, -1 on error (*pixels is NULL). */
TC_API int tc_strip_reader_read(TCStripReader *r, uint32_t offset, uint32_t count,
                                int rows, const uint8_t **pixels);
/* Optional streaming re-cut. After each successful read, call take until 2
 * (need next input) with a constant positive target and final=1 only on
 * the last input. 0 = new output, 1 = previous full output, -1 = error.
 * Output expires at next take or destroy. Stop on any read/take error. */
TC_API int tc_strip_reader_take(TCStripReader *r, int target, int final,
                                 const uint8_t **pixels, int *rows);
/* 1 if the packed strip is invariant under a cyclic shift by this many
 * rows, 0 otherwise, -1 for invalid dimensions or insufficient data. */
TC_API int tc_rows_repeat_at_shift(const uint8_t *data, size_t size, int width,
                                    int rows, int shift);
TC_API void tc_strip_reader_destroy(TCStripReader *r);

TC_API int tc_decompress_one_strip_checked(int compression, const uint8_t *filedata, size_t file_size,
    uint32_t offset, uint32_t count, int width, int rows, uint8_t *out, size_t out_cap,
    uint8_t *scratch, size_t scratch_cap);
/* 0: all rows decoded, even without a stream terminator; 1: short, retaining decoded_rows
 * and zeroing the suffix; -1: hard error. */
TC_API int tc_decompress_strip_preview_checked(int compression, const uint8_t *data, size_t len,
    int width, int rows, uint8_t *out, size_t out_cap, int *decoded_rows);
TC_API int tc_expand_region_checked(const uint8_t *packed, size_t packed_cap, int src_w, int src_h,
    int sx, int sy, int sw, int sh, uint8_t *out, size_t out_cap, size_t out_offset,
    int out_w, int out_h, int out_stride, int mode, int cr, int cg, int cb, int angle_cw);

/* source_rows has out_w entries in the decoded window; source_cols has out_h entries
 * in image width, monotonic in either direction. Modes: Gray8, Bgr24, Pbgra32 with
 * transparent paper, Pbgra32 with opaque paper, respectively. */
TC_API int tc_expand_nn_transposed_checked(const uint8_t *packed, size_t packed_cap, int src_w, int src_rows,
    const int *source_rows, const int *source_cols, uint8_t *out, size_t out_cap,
    int out_w, int out_h, int out_stride, int mode, uint8_t blue, uint8_t green, uint8_t red);

/* Exact pixel-area Gray8 downscale, rounding to nearest with ties up. Both
 * dimensions may stay equal or shrink, and buffers must not overlap. Capacities
 * cover at least (height - 1) * stride + width bytes; padding is untouched.
 * Returns 0 on success or -1 on invalid input or allocation failure. */
TC_API int tc_resize_gray8_area(const uint8_t *src, size_t src_capacity,
    int src_width, int src_height, int src_stride, uint8_t *dst, size_t dst_capacity,
    int dst_width, int dst_height, int dst_stride);

/* ---- Thread control / init ---- */
TC_API void tc_set_num_threads(int n);
TC_API void tc_warmup_omp(void);
/* Releases bitblit scratch for the caller, or for the caller's OpenMP team.
 * Call when idle. Neither function releases other independent workers' TLS. */
TC_API void tc_release_thread_caches(void);
TC_API void tc_release_all_caches(void);

/* Initializes the lazily-built Modified-Huffman lookup tables before
 * worker threads start using the G4 codec. */
TC_API void tc_init(void);

/* Frees a buffer allocated by tc_lzw_compress / tc_g4_compress. */
TC_API void tc_free(void *p);

#ifdef __cplusplus
}
#endif

#endif
