#ifndef LZW_H
#define LZW_H
#include <stdint.h>
#include <stddef.h>

int lzw_compress_strips_parallel_ex(const uint8_t *pixels, int width, int height,
                                    int rows_per_strip, uint8_t **out, size_t *out_len,
                                    uint32_t **offsets, uint32_t **counts,
                                    int *n_strips, int nthreads);

int lzw_compress(const uint8_t *data, size_t len, uint8_t **out, size_t *out_len);
int64_t lzw_decompress_prefix(const uint8_t *data, size_t len, uint8_t *out, size_t cap,
                              int early_change, size_t *produced);
int64_t lzw_decompress_ex(const uint8_t *data, size_t len, uint8_t *out, size_t out_cap, int early_change);
int lzw_decompress_strips(const uint8_t *filedata, size_t file_size,
                           const uint32_t *strip_offsets, const uint32_t *strip_byte_counts,
                           int n_strips, int rows_per_strip, int width, int height,
                           uint8_t *out, int early_change, int *failed_strip);
int lzw_decompress_one_strip(const uint8_t *filedata, size_t file_size,
                              uint32_t strip_offset, uint32_t strip_byte_count,
                              int width, int rows, uint8_t *out,
                              int early_change, uint8_t *scratch);
#endif