#ifndef TIFFCODEC_G4_H
#define TIFFCODEC_G4_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Initialize the Modified-Huffman lookup tables before concurrent use. */
void g4_init(void);

int g4_compress(const uint8_t *pixels, int width, int height,
                 uint8_t **out, size_t *out_len);

int g4_decompress_prefix(const uint8_t *data, size_t data_len,
                         int width, int height, uint8_t *out);
int g4_decompress(const uint8_t *data, size_t data_len,
                   int width, int height, uint8_t *out);

int g4_decompress_strips(const uint8_t *filedata, size_t file_size,
                          const uint32_t *strip_offsets, const uint32_t *strip_byte_counts,
                          int n_strips, int rows_per_strip, int width, int height,
                          uint8_t *out, int *failed_strip);

/* Recommended rows_per_strip for compressing a width x height 1bpp image with
 * up to nthreads threads (see g4.c for the policy). Always in [1, height]. */
int g4_suggest_rows_per_strip(int width, int height, int nthreads);

/* Strip-level parallel compression with an explicit OpenMP team size
 * (nthreads <= 0 = inherit the caller's width). */
int g4_compress_strips_parallel_ex(const uint8_t *pixels, int width, int height,
                                   int rows_per_strip,
                                   uint8_t **out, size_t *out_len,
                                   uint32_t **strip_offsets,
                                   uint32_t **strip_byte_counts,
                                   int *n_strips_out,
                                   int nthreads);

#ifdef __cplusplus
}
#endif

#endif
