#include "tiffcodec.h"
#include "lzw.h"
#include "g4.h"
#include "deflate.h"
#include "bitblit.h"
#include "mh_tables.h"
#include <stdlib.h>
#include <limits.h>
#include <stdint.h>
#include <string.h>
#ifdef _OPENMP
  #include <omp.h>
#endif

static int packed_fits(int width, int height, size_t capacity) {
    if (width <= 0 || width > INT_MAX - 7 || height <= 0) return 0;
    return (size_t)height <= capacity / (((size_t)width + 7) / 8);
}

static void zero_packed(uint8_t *out, int width, int height, size_t capacity) {
    if (out && packed_fits(width, height, capacity) && packed_fits(width, height, PTRDIFF_MAX))
        memset(out, 0, (((size_t)width + 7) / 8) * (size_t)height);
}

TC_API int tc_decompress_strips_checked(int compression, const uint8_t *filedata, size_t file_size,
    const uint32_t *offsets, size_t offsets_len, const uint32_t *counts, size_t counts_len,
    int rows_per_strip, int width, int height, uint8_t *out, size_t out_cap,
    int early_change, int *failed_strip) {
    int first_failed = 0;
    if (!filedata || !file_size || file_size > PTRDIFF_MAX || !offsets || !counts || !out ||
        rows_per_strip == 0 || !packed_fits(width, height, out_cap) ||
        !packed_fits(width, height, PTRDIFF_MAX)) goto invalid;
    /* TIFF RowsPerStrip is unsigned; values with the high bit set exceed height. */
    if (rows_per_strip < 0 || rows_per_strip > height) rows_per_strip = height;
    int n = 1 + (height - 1) / rows_per_strip;
    if (offsets_len < (size_t)n || counts_len < (size_t)n) {
        first_failed = (int)(offsets_len < counts_len ? offsets_len : counts_len);
        goto invalid;
    }
    if (compression == 5 && (size_t)rows_per_strip > UINT32_MAX / (((size_t)width + 7) / 8))
        goto invalid;
    switch (compression) {
    case 4: return g4_decompress_strips(filedata, file_size, offsets, counts, n, rows_per_strip, width, height, out, failed_strip);
    case 5: return lzw_decompress_strips(filedata, file_size, offsets, counts, n, rows_per_strip, width, height, out, early_change, failed_strip);
    case 8: case 32946: return deflate_decompress_strips(filedata, file_size, offsets, counts, n, rows_per_strip, width, height, out, failed_strip);
    }
invalid:
    zero_packed(out, width, height, out_cap);
    if (failed_strip) *failed_strip = first_failed;
    return -1;
}

TC_API int tc_decompress_one_strip_checked(int compression, const uint8_t *filedata, size_t file_size,
    uint32_t offset, uint32_t count, int width, int rows, uint8_t *out, size_t out_cap,
    uint8_t *scratch, size_t scratch_cap) {
    if (!filedata || !file_size || file_size > PTRDIFF_MAX || !out || !packed_fits(width, rows, out_cap)) return -1;
    switch (compression) {
    case 4:
        return tc_g4_decompress_one_strip(filedata, file_size, offset, count, width, rows, out);
    case 5:
        if (!packed_fits(width, rows, UINT32_MAX) ||
            (scratch && (scratch == out || !packed_fits(width, rows, scratch_cap)))) {
            zero_packed(out, width, rows, out_cap);
            return -1;
        }
        return lzw_decompress_one_strip(filedata, file_size, offset, count, width, rows, out, 1, scratch);
    case 8: case 32946:
        return deflate_decompress_one_strip(filedata, file_size, offset, count, width, rows, out);
    default: return -1;
    }
}

struct TCStripReader {
    const uint8_t *file;
    size_t size, capacity;
    uint8_t *out;
    int compression, width, max_rows, last_rows;
    uint32_t last_offset, last_count;
    uint8_t *band;
    int target, used, filled, have_full, equal, run_rows, period;
};

TC_API TCStripReader *tc_strip_reader_create(int compression, const uint8_t *filedata,
                                             size_t file_size, int width, int max_rows) {
    if (!filedata || !file_size || file_size > PTRDIFF_MAX ||
        !(compression == 5 || compression == 4 || compression == 8 || compression == 32946) ||
        !packed_fits(width, max_rows, PTRDIFF_MAX) ||
        !packed_fits(width, max_rows, UINT32_MAX)) return NULL;
    TCStripReader *r = (TCStripReader *)calloc(1, sizeof *r);
    if (!r) return NULL;
    r->capacity = (((size_t)width + 7) / 8) * (size_t)max_rows;
    r->out = (uint8_t *)malloc(r->capacity);
    if (!r->out) { free(r); return NULL; }
    r->file = filedata;
    r->size = file_size;
    r->width = width;
    r->max_rows = max_rows;
    r->compression = compression;
    return r;
}

TC_API int tc_strip_reader_read(TCStripReader *r, uint32_t offset, uint32_t count,
                                int rows, const uint8_t **pixels) {
    if (!pixels) return -1;
    *pixels = NULL;
    if (!r) return -1;
    const int previous = r->last_rows;
    r->last_rows = 0;
    if (r->target && r->used < previous) {
        r->run_rows = r->period = 0;
        r->filled = r->have_full = 0;
    }
    r->used = 0;
    if (rows <= 0 || rows > r->max_rows || !count ||
        offset > r->size || count > r->size - offset) return -1;
    const int same = rows == previous && count == r->last_count &&
        (offset == r->last_offset ||
         !memcmp(r->file + offset, r->file + r->last_offset, count));
    if (!same && tc_decompress_one_strip_checked(r->compression, r->file, r->size,
            offset, count, r->width, rows, r->out, r->capacity, NULL, 0)) return -1;
    if (!same) r->run_rows = r->period = 0;
    r->last_offset = offset;
    r->last_count = count;
    r->last_rows = rows;
    *pixels = r->out;
    return same;
}

/* A cyclic shift preserves a strip iff its rows repeat with period
 * gcd(rows, shift). One contiguous comparison covers all phases. */
TC_API int tc_rows_repeat_at_shift(const uint8_t *data, size_t size, int width,
                                    int rows, int shift) {
    if (!data || shift < 0 || !packed_fits(width, rows, size) ||
        !packed_fits(width, rows, PTRDIFF_MAX)) return -1;
    int period = rows;
    while (shift) {
        int rem = period % shift;
        period = shift;
        shift = rem;
    }
    if (period == rows) return 1;
    size_t stride = ((size_t)width + 7) / 8;
    return memcmp(data, data + stride * period, stride * (rows - period)) == 0;
}

TC_API int tc_strip_reader_take(TCStripReader *r, int target, int final,
                                 const uint8_t **pixels, int *rows) {
    if (!pixels || !rows) return -1;
    *pixels = NULL;
    *rows = 0;
    if (!r || !r->last_rows || (r->target && r->target != target)) return -1;
    const size_t stride = ((size_t)r->width + 7) / 8;
    if (!r->target) {
        if (!packed_fits(r->width, target, UINT32_MAX) ||
            !packed_fits(r->width, target, PTRDIFF_MAX)) return -1;
        r->band = (uint8_t *)malloc(stride * target);
        if (!r->band) return -1;
        r->target = target;
    }
    if (r->used < r->last_rows) {
        int n = r->last_rows - r->used;
        if (n > target - r->filled) n = target - r->filled;
        const uint8_t *src = r->out + stride * r->used;
        uint8_t *dst = r->band + stride * r->filled;
        if (!r->filled) r->equal = r->have_full;
        /* The reference segment must be entirely inside the same source run.
         * A transition or a short tail requires an independent comparison. */
        int proven = 0;
        if (r->equal && r->run_rows >= target) {
            if (!r->period)
                r->period = tc_rows_repeat_at_shift(r->out, r->capacity, r->width,
                                                     r->last_rows, target) == 1 ? 1 : -1;
            proven = r->period > 0;
        }
        if (!r->equal || (!proven && memcmp(dst, src, stride * n))) {
            memcpy(dst, src, stride * n);
            r->equal = 0;
        }
        r->used += n;
        r->filled += n;
        r->run_rows += n < target - r->run_rows ? n : target - r->run_rows;
    }
    if (!r->filled || (r->filled < target && !final)) return 2;
    *pixels = r->band;
    *rows = r->filled;
    r->have_full = r->filled == target;
    r->filled = 0;
    return r->have_full && r->equal;
}

TC_API void tc_strip_reader_destroy(TCStripReader *r) {
    if (r) { free(r->band); free(r->out); free(r); }
}

TC_API int tc_decompress_strip_preview_checked(int compression, const uint8_t *data, size_t len,
    int width, int rows, uint8_t *out, size_t out_cap, int *decoded_rows) {
    if (!data || !len || len > PTRDIFF_MAX || !out || !decoded_rows ||
        !packed_fits(width, rows, out_cap)) return -1;
    size_t stride = ((size_t)width + 7) / 8;
    size_t cap = stride * (size_t)rows;
    if (cap > PTRDIFF_MAX || cap > UINT32_MAX) return -1;
    size_t produced = 0;
    switch (compression) {
    case 4: {
        int got = g4_decompress_prefix(data, len, width, rows, out);
        if (got < 0) return -1;
        *decoded_rows = got;
        return got == rows ? 0 : 1;
    }
    case 5: {
        lzw_decompress_prefix(data, len, out, cap, 1, &produced);
        if (produced != cap) {
            uint8_t *alt = (uint8_t *)malloc(cap);
            if (!alt) return -1;
            size_t alt_produced = 0;
            int64_t alt_result = lzw_decompress_prefix(data, len, alt, cap, 0, &alt_produced);
            /* Prefer a complete legacy decode, or a longer prefix that actually reached EOI. */
            if (alt_produced == cap || (alt_result >= 0 && alt_produced > produced)) {
                memcpy(out, alt, alt_produced);
                produced = alt_produced;
            }
            free(alt);
        }
        break;
    }
    case 8: case 32946:
        deflate_decompress_prefix(data, len, out, cap, &produced);
        break;
    default:
        return -1;
    }
    *decoded_rows = (int)(produced / stride);
    size_t whole = (size_t)*decoded_rows * stride;
    memset(out + whole, 0, cap - whole);
    return produced == cap ? 0 : 1;
}

TC_API int tc_expand_region_checked(const uint8_t *packed, size_t packed_cap, int src_w, int src_h,
    int sx, int sy, int sw, int sh, uint8_t *out, size_t out_cap, size_t out_offset,
    int out_w, int out_h, int out_stride, int mode, int cr, int cg, int cb, int angle_cw) {
    if (!packed || !packed_cap || !packed_fits(src_w, src_h, packed_cap - 1) || !out ||
        out_w <= 0 || out_h <= 0 || out_stride <= 0 || mode < 0 || mode > 2 ||
        sw <= 0 || sh <= 0 || out_offset > out_cap) return -1;
    int channels = mode == 2 ? 4 : (mode == 1 ? 3 : 1);
    if (out_w > out_stride / channels ||
        (size_t)(out_h - 1) > (out_cap - out_offset) / (size_t)out_stride) return -1;
    size_t last = out_offset + (size_t)(out_h - 1) * (size_t)out_stride;
    if ((size_t)out_w * (size_t)channels > out_cap - last) return -1;
    tc_expand_region_into(packed, src_w, src_h, sx, sy, sw, sh, out, out_offset,
                          out_w, out_h, out_stride, mode, cr, cg, cb, angle_cw);
    return 0;
}

TC_API int tc_expand_nn_transposed_checked(const uint8_t *packed, size_t packed_cap, int src_w, int src_rows,
    const int *source_rows, const int *source_cols, uint8_t *out, size_t out_cap,
    int out_w, int out_h, int out_stride, int mode, uint8_t blue, uint8_t green, uint8_t red) {
    if (!packed || !packed_fits(src_w, src_rows, packed_cap) || !source_rows || !source_cols || !out ||
        out_w <= 0 || out_h <= 0 || out_stride <= 0 || mode < 0 || mode > 3) return -1;
    int channels = mode == 0 ? 1 : (mode == 1 ? 3 : 4);
    if (out_w > out_stride / channels || (size_t)(out_h - 1) > out_cap / (size_t)out_stride ||
        (size_t)out_w * (size_t)channels > out_cap - (size_t)(out_h - 1) * (size_t)out_stride) return -1;
    for (int x = 0; x < out_w; ++x)
        if ((unsigned)source_rows[x] >= (unsigned)src_rows) return -1;
    int ascending = source_cols[0] <= source_cols[out_h - 1];
    for (int y = 0; y < out_h; ++y) {
        int col = source_cols[y];
        if ((unsigned)col >= (unsigned)src_w ||
            (y > 0 && (ascending ? col < source_cols[y - 1] : col > source_cols[y - 1]))) return -1;
    }
    bb_expand_nn_transposed(packed, bb_row_bytes(src_w), out, out_w, out_h, out_stride, mode,
                            source_rows, source_cols, blue, green, red);
    return 0;
}

static size_t gray8_span(int width, int height, int stride, size_t capacity) {
    if (width <= 0 || height <= 0 || stride < width) return 0;
    if (capacity > PTRDIFF_MAX) capacity = PTRDIFF_MAX;
    if ((size_t)width > capacity ||
        (size_t)(height - 1) > (capacity - (size_t)width) / (size_t)stride) return 0;
    return (size_t)(height - 1) * (size_t)stride + (size_t)width;
}

typedef struct {
    int first, last;
    int first_weight, last_weight;
} gray8_area_span;

static void gray8_sum_row(const uint8_t *row, uint64_t *sums, int width,
    const gray8_area_span *spans) {
    if (!spans) {
        for (int x = 0; x < width; ++x) sums[x] = row[x];
        return;
    }
    for (int x = 0; x < width; ++x) {
        gray8_area_span span = spans[x];
        uint64_t interior = 0;
        for (int i = span.first + 1; i < span.last; ++i) interior += row[i];
        sums[x] = (uint64_t)row[span.first] * span.first_weight + interior * width
                + (uint64_t)row[span.last] * span.last_weight;
    }
}

TC_API int tc_resize_gray8_area(const uint8_t *src, size_t src_capacity,
    int src_width, int src_height, int src_stride, uint8_t *dst, size_t dst_capacity,
    int dst_width, int dst_height, int dst_stride) {
    if (!src || !dst || dst_width > src_width || dst_height > src_height) return -1;
    size_t src_span = gray8_span(src_width, src_height, src_stride, src_capacity);
    size_t dst_span = gray8_span(dst_width, dst_height, dst_stride, dst_capacity);
    if (!src_span || !dst_span) return -1;
    uintptr_t src_addr = (uintptr_t)src, dst_addr = (uintptr_t)dst;
    if (src_span - 1 > UINTPTR_MAX - src_addr || dst_span - 1 > UINTPTR_MAX - dst_addr ||
        (src_addr <= dst_addr ? dst_addr - src_addr < src_span : src_addr - dst_addr < dst_span)) return -1;

    if (src_width == dst_width && src_height == dst_height) {
        for (int y = 0; y < dst_height; ++y)
            memcpy(dst + (size_t)y * dst_stride, src + (size_t)y * src_stride, (size_t)dst_width);
        return 0;
    }

    int x_total = src_width == dst_width ? 1 : src_width;
    int y_total = src_height == dst_height ? 1 : src_height;
    int y_step = src_height == dst_height ? 1 : dst_height;
    uint64_t area = (uint64_t)x_total * y_total;
    if (area > (UINT64_MAX - area / 2) / UINT8_MAX ||
        (size_t)dst_width > SIZE_MAX / (2 * sizeof(uint64_t))) return -1;

    gray8_area_span *spans = NULL;
    if (src_width != dst_width) {
        if ((size_t)dst_width > SIZE_MAX / sizeof(*spans)) return -1;
        spans = malloc((size_t)dst_width * sizeof(*spans));
        if (!spans) return -1;
        /* In integer coordinates, source pixels have width dst_width and each
         * destination footprint has width src_width. Only its edges are partial. */
        uint64_t left = 0;
        for (int x = 0; x < dst_width; ++x) {
            uint64_t right = left + src_width;
            spans[x] = (gray8_area_span){
                (int)(left / dst_width), (int)((right - 1) / dst_width),
                dst_width - (int)(left % dst_width), 1 + (int)((right - 1) % dst_width)
            };
            left = right;
        }
    }

    uint64_t *row_sums = malloc((size_t)dst_width * 2 * sizeof(*row_sums));
    if (!row_sums) {
        free(spans);
        return -1;
    }
    uint64_t *sums = row_sums + dst_width;
    int sy = 0, cached_sy = -1, available = y_step;
    for (int y = 0; y < dst_height; ++y) {
        int remaining = y_total;
        do {
            int weight = remaining < available ? remaining : available;
            /* A source row split between adjacent footprints keeps its exact
             * horizontal sums so it need not be filtered twice. */
            if (cached_sy != sy) {
                gray8_sum_row(src + (size_t)sy * src_stride, row_sums, dst_width, spans);
                cached_sy = sy;
            }
            if (remaining == y_total) {
                for (int x = 0; x < dst_width; ++x) sums[x] = row_sums[x] * weight;
            } else {
                for (int x = 0; x < dst_width; ++x) sums[x] += row_sums[x] * weight;
            }
            remaining -= weight;
            available -= weight;
            if (available == 0) {
                ++sy;
                available = y_step;
            }
        } while (remaining != 0);
        uint8_t *out = dst + (size_t)y * dst_stride;
        for (int x = 0; x < dst_width; ++x) out[x] = (uint8_t)((sums[x] + area / 2) / area);
    }
    free(row_sums);
    free(spans);
    return 0;
}

TC_API void tc_set_num_threads(int n) {
#ifdef _OPENMP
    omp_set_num_threads(n);
#else
    (void)n;
#endif
}

TC_API void tc_release_thread_caches(void) {
    bb_release_thread_caches();
}

TC_API void tc_release_all_caches(void) {
#ifdef _OPENMP
    #pragma omp parallel num_threads(omp_get_max_threads())
#endif
    bb_release_thread_caches();
}

TC_API void tc_warmup_omp(void) {
#ifdef _OPENMP
    #pragma omp parallel
    {
    }
#endif
}

/* The modified-Huffman lookup tables are initialized once from the managed
 * static constructor before worker threads start. */
TC_API void tc_init(void) {
    g4_init();
}

TC_API int tc_lzw_compress(const uint8_t *data, size_t len, uint8_t **out, size_t *out_len) {
    return lzw_compress(data, len, out, out_len);
}

/* int64_t, NOT long: C# long is fixed at 8 bytes on every platform. */
TC_API int64_t tc_lzw_decompress_ex(const uint8_t *data, size_t len, uint8_t *out, size_t out_cap,
                                     int early_change) {
    return lzw_decompress_ex(data, len, out, out_cap, early_change);
}

/* file_size: length of the valid region starting at filedata. Strip
 * offsets/counts are untrusted IFD content; the codec below validates
 * every strip's [offset, offset+count) against this and never reads
 * outside. Both the byte[]-marshaled and the mmap _ptr variants take
 * it -- the zero-copy path is the one that used to have NO bounds
 * information crossing the boundary at all. */
TC_API int tc_lzw_decompress_strips(const uint8_t *filedata, size_t file_size,
                                     const uint32_t *strip_offsets, const uint32_t *strip_byte_counts,
                                     int n_strips, int rows_per_strip, int width, int height,
                                     uint8_t *out, int early_change, int *failed_strip) {
    return lzw_decompress_strips(filedata, file_size, strip_offsets, strip_byte_counts,
                                  n_strips, rows_per_strip, width, height,
                                  out, early_change, failed_strip);
}

/* Thin wrappers: identical to tc_lzw/g4_decompress_strips but exposed under
 * separate names so the managed side can declare them with an IntPtr
 * filedata parameter (memory-mapped, zero-copy) instead of a marshaled
 * byte[] copy. The underlying implementations already take const pointers;
 * no logic is duplicated here. file_size is the caller's span length --
 * for an mmap view the REAL mapped length, not a page-rounded capacity. */
TC_API int tc_g4_decompress_strips_ptr(const uint8_t *filedata, size_t file_size,
                                        const uint32_t *strip_offsets, const uint32_t *strip_byte_counts,
                                        int n_strips, int rows_per_strip, int width, int height,
                                        uint8_t *out, int *failed_strip)
{
    return tc_g4_decompress_strips(filedata, file_size, strip_offsets, strip_byte_counts,
                                    n_strips, rows_per_strip, width, height, out, failed_strip);
}

TC_API int tc_lzw_decompress_strips_ptr(const uint8_t *filedata, size_t file_size,
                                         const uint32_t *strip_offsets, const uint32_t *strip_byte_counts,
                                         int n_strips, int rows_per_strip, int width, int height,
                                         uint8_t *out, int early_change, int *failed_strip)
{
    return tc_lzw_decompress_strips(filedata, file_size, strip_offsets, strip_byte_counts,
                                     n_strips, rows_per_strip, width, height, out, early_change, failed_strip);
}

TC_API int tc_lzw_decompress_one_strip(const uint8_t *filedata, size_t file_size,
                                 uint32_t strip_offset, uint32_t strip_byte_count,
                                 int width, int rows,
                                 uint8_t *out, int early_change,
                                 uint8_t *scratch)
{
    return lzw_decompress_one_strip(filedata, file_size, strip_offset,
                                    strip_byte_count, width, rows,
                                    out, early_change, scratch);
}

TC_API int tc_g4_decompress_strips(const uint8_t *filedata, size_t file_size,
                                    const uint32_t *strip_offsets, const uint32_t *strip_byte_counts,
                                    int n_strips, int rows_per_strip, int width, int height,
                                    uint8_t *out, int *failed_strip) {
    return g4_decompress_strips(filedata, file_size, strip_offsets, strip_byte_counts,
                                 n_strips, rows_per_strip, width, height, out, failed_strip);
}

TC_API int tc_g4_compress(const uint8_t *pixels, int width, int height,
                           uint8_t **out, size_t *out_len) {
    return g4_compress(pixels, width, height, out, out_len);
}

TC_API int tc_g4_compress_strips_parallel_ex(const uint8_t *pixels, int width, int height,
                                              int rows_per_strip,
                                              uint8_t **out, size_t *out_len,
                                              uint32_t **strip_offsets,
                                              uint32_t **strip_byte_counts,
                                              int *n_strips, int nthreads) {
    return g4_compress_strips_parallel_ex(pixels, width, height, rows_per_strip,
                                           out, out_len, strip_offsets, strip_byte_counts,
                                           n_strips, nthreads);
}

TC_API int tc_g4_suggest_rows_per_strip(int width, int height, int nthreads) {
    return g4_suggest_rows_per_strip(width, height, nthreads);
}

TC_API int tc_g4_decompress(const uint8_t *data, size_t data_len,
                             int width, int height, uint8_t *out) {
    return g4_decompress(data, data_len, width, height, out);
}

TC_API int tc_g4_decompress_one_strip(const uint8_t *filedata, size_t file_size,
                                      uint32_t offset, uint32_t count,
                                      int width, int rows, uint8_t *out) {
    if (!filedata || file_size > PTRDIFF_MAX || !out || !packed_fits(width, rows, PTRDIFF_MAX) ||
        !count || offset > file_size || count > file_size - offset) {
        zero_packed(out, width, rows, PTRDIFF_MAX);
        return -1;
    }
    return g4_decompress(filedata + offset, count, width, rows, out);
}

TC_API int tc_find_bbox(const uint8_t *buf, int width, int height,
                         int *left, int *top, int *right, int *bottom) {
    return bb_find_bbox(buf, width, height, left, top, right, bottom);
}

TC_API uint8_t *tc_crop(const uint8_t *buf, int width, int height,
                         int left, int top, int right, int bottom,
                         int *out_width, int *out_height) {
    return bb_crop(buf, width, height, left, top, right, bottom, out_width, out_height);
}

TC_API void tc_blit_or(uint8_t *dst, int dst_width, int dst_height,
                        const uint8_t *src, int src_width, int src_height,
                        int dst_x, int dst_y) {
    bb_blit_or(dst, dst_width, dst_height, src, src_width, src_height, dst_x, dst_y);
}

TC_API void tc_blit_or_rotate(uint8_t *dst, int dst_width, int dst_height,
                               const uint8_t *src, int src_width, int src_height,
                               int dst_x, int dst_y, int angle_cw) {
    bb_blit_or_rotate(dst, dst_width, dst_height, src, src_width, src_height,
                       dst_x, dst_y, angle_cw);
}

TC_API void tc_blit_or_rect(uint8_t *dst, int dst_width, int dst_height,
                             const uint8_t *src, int src_width, int src_height,
                             int left, int top, int right, int bottom,
                             int dst_x, int dst_y, int angle_cw) {
    bb_blit_or_rect(dst, dst_width, dst_height, src, src_width, src_height,
                    left, top, right, bottom, dst_x, dst_y, angle_cw);
}

TC_API void tc_invert(uint8_t *buf, int width, int height) {
    bb_invert(buf, width, height);
}

TC_API void tc_clear_pad_bits(uint8_t *buf, int width, int height) {
    bb_clear_pad_bits(buf, width, height);
}

TC_API void tc_expand_region(const uint8_t *packed, int src_w, int src_h,
                             int sx, int sy, int sw, int sh,
                             uint8_t *out, int out_w, int out_h,
                             int out_stride, int mode, int cr, int cg, int cb,
                             int angle_cw) {
    uint8_t rgb[3] = {(uint8_t)cr, (uint8_t)cg, (uint8_t)cb};
    bb_expand_region(packed, src_w, src_h, sx, sy, sw, sh,
                     out, out_w, out_h, out_stride, mode, mode ? rgb : NULL, angle_cw);
}

TC_API void tc_expand_region_into(const uint8_t *packed, int src_w, int src_h,
                                   int sx, int sy, int sw, int sh,
                                   uint8_t *out_base, size_t out_offset,
                                   int out_w, int out_h, int out_stride,
                                   int mode, int cr, int cg, int cb,
                                   int angle_cw) {
    uint8_t rgb[3] = {(uint8_t)cr, (uint8_t)cg, (uint8_t)cb};
    bb_expand_region_into(packed, src_w, src_h, sx, sy, sw, sh,
                          out_base, out_offset, out_w, out_h, out_stride,
                          mode, mode ? rgb : NULL, angle_cw);
}

TC_API int tc_texturize_ex(uint8_t *canvas, int width, int height, int min_radius, int row_offset) {
    return bb_texturize_ex(canvas, width, height, min_radius, row_offset);
}

TC_API int tc_texturize_pattern(uint8_t *canvas, int width, int height, int min_radius,
                                int row_offset, uint64_t pattern) {
    return bb_texturize_pattern(canvas, width, height, min_radius, row_offset, pattern);
}

TC_API int tc_clean_isolated_dots(uint8_t *canvas, int width, int height, int dot_size, int cell_size) {
    return bb_clean_isolated_dots(canvas, width, height, dot_size, cell_size);
}

TC_API void tc_free(void *p) {
    free(p);
}

TC_API int tc_deflate_compress(const uint8_t *data, size_t len, int level,
                                uint8_t **out, size_t *out_len) {
    return deflate_compress(data, len, level, out, out_len);
}

TC_API int64_t tc_deflate_decompress_ex(const uint8_t *data, size_t len,
                                         uint8_t *out, size_t out_cap) {
    return deflate_decompress_ex(data, len, out, out_cap);
}

TC_API int tc_deflate_decompress_strips(const uint8_t *filedata, size_t file_size,
                                         const uint32_t *strip_offsets,
                                         const uint32_t *strip_byte_counts,
                                         int n_strips, int rows_per_strip,
                                         int width, int height,
                                         uint8_t *out, int *failed_strip) {
    return deflate_decompress_strips(filedata, file_size, strip_offsets,
                                      strip_byte_counts, n_strips, rows_per_strip,
                                      width, height, out, failed_strip);
}

TC_API int tc_deflate_decompress_strips_ptr(const uint8_t *filedata, size_t file_size,
                                             const uint32_t *strip_offsets,
                                             const uint32_t *strip_byte_counts,
                                             int n_strips, int rows_per_strip,
                                             int width, int height,
                                             uint8_t *out, int *failed_strip) {
    return tc_deflate_decompress_strips(filedata, file_size, strip_offsets,
                                         strip_byte_counts, n_strips, rows_per_strip,
                                         width, height, out, failed_strip);
}

TC_API int tc_deflate_compress_strips_parallel_ex(const uint8_t *pixels,
                                                   int width, int height,
                                                   int rows_per_strip, int level,
                                                   uint8_t **out, size_t *out_len,
                                                   uint32_t **strip_offsets,
                                                   uint32_t **strip_byte_counts,
                                                   int *n_strips, int nthreads) {
    return deflate_compress_strips_parallel_ex(pixels, width, height, rows_per_strip,
                                                level, out, out_len, strip_offsets,
                                                strip_byte_counts, n_strips, nthreads);
}

TC_API int tc_deflate_decompress_one_strip(const uint8_t *filedata, size_t file_size,
                                            uint32_t strip_offset, uint32_t strip_byte_count,
                                            int width, int rows, uint8_t *out) {
    return deflate_decompress_one_strip(filedata, file_size, strip_offset,
                                         strip_byte_count, width, rows, out);
}

TC_API int tc_lzw_compress_strips_parallel_ex(const uint8_t *pixels, int width, int height,
                                    int rows_per_strip, uint8_t **out, size_t *out_len,
                                    uint32_t **offsets, uint32_t **counts,
                                    int *n_strips, int nthreads) {
    return lzw_compress_strips_parallel_ex(pixels, width, height, rows_per_strip,
                                            out, out_len, offsets, counts, n_strips, nthreads);
}
