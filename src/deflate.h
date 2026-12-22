#ifndef TIFFCODEC_DEFLATE_H
#define TIFFCODEC_DEFLATE_H

#include <stdint.h>
#include <stddef.h>

/* Export attribute for the public API; a Windows DLL exports nothing
 * unmarked, hence dllexport there. The #ifndef keeps -DDF_EXPORT=...
 * from the build system working (it wins over this default). */
#ifndef DF_EXPORT
#if defined(_WIN32) || defined(__CYGWIN__)
#define DF_EXPORT __declspec(dllexport)
#else
#define DF_EXPORT __attribute__((visibility("default")))
#endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Self-contained RFC 1950 (zlib) + RFC 1951 (raw deflate) codec.
 * No external dependencies.
 *
 * Compression emits zlib-wrapped output (0x78 ... Adler-32).
 * Decompression auto-detects zlib vs raw deflate by header magic.
 *
 * level: 0 = stored, 1..9 = compression level, 10 = maximum compression
 * (optimal DP parse; window 131072; the strip entry gets a row-pitch
 * hint = row_bytes). For TIFF Compression=8/32946
 * use 9.
 *
 * All output buffers freed with tc_free() / free(). */

/* Builds the shared decode/encode tables. Idempotent and thread-safe; also called lazily. */
void deflate_init(void);

int deflate_compress(const uint8_t *data, size_t len, int level,
                     uint8_t **out, size_t *out_len);

/* zlib or bare deflate stream -> out (out_cap bound). Returns bytes
 * written; -1 on corrupt/truncated input. */
int64_t deflate_decompress_ex(const uint8_t *data, size_t len,
                              uint8_t *out, size_t out_cap);

/* Same, plus *produced gets the number of bytes successfully written even
 * when the stream is corrupt/truncated (0 on hard failure). This is what
 * the TIFF layer calls when a strip may end inside a symbol run. */
int64_t deflate_decompress_prefix(const uint8_t *data, size_t len,
                                   uint8_t *out, size_t out_cap, size_t *produced);

/* strip-level API used by the TIFF codec */
int deflate_compress_strips_parallel_ex(const uint8_t *pixels, int width, int height,
                                        int rows_per_strip, int level,
                                        uint8_t **out, size_t *out_len,
                                        uint32_t **strip_offsets,
                                        uint32_t **strip_byte_counts,
                                        int *n_strips, int nthreads);

int deflate_decompress_strips(const uint8_t *filedata, size_t file_size,
                              const uint32_t *strip_offsets,
                              const uint32_t *strip_byte_counts,
                              int n_strips, int rows_per_strip,
                              int width, int height, uint8_t *out,
                              int *failed_strip);

int deflate_decompress_one_strip(const uint8_t *filedata, size_t file_size,
                                 uint32_t strip_offset, uint32_t strip_byte_count,
                                 int width, int rows, uint8_t *out);

/* level-0 direct writer: deterministic size, writes into the caller's
 * buffer (pre-layout strip offsets, zero assembly copies). Exported for
 * the ctypes wrapper. */
DF_EXPORT int deflate_compress_stored_to(const uint8_t *data, size_t len,
                                        uint8_t *dst, size_t dst_cap);

/* Build provenance probe: returns a static string identifying which
 * source revision is linked in (with the SIMD dispatch compiled in).
 * The ORIGINAL deflate.c does not export it, so a missing symbol is
 * itself the diagnostic answer. Exported for the ctypes wrapper. */
DF_EXPORT const char *deflate_build_info(void);

#ifdef __cplusplus
}
#endif
#endif /* TIFFCODEC_DEFLATE_H */
