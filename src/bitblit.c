#include "bitblit.h"
#include "tiffcodec.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <limits.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#define BB_ROT_SIMD 1
#endif

#if defined(_MSC_VER)
#include <intrin.h>
#endif

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__SSSE3__)
#include <tmmintrin.h>
#endif

#if defined(__GNUC__) || defined(__clang__)
#define BB_TLS __thread
#elif defined(_MSC_VER)
#define BB_TLS __declspec(thread)
#else
#define BB_TLS _Thread_local
#endif

static const uint8_t BITREV[256] = {
    0x00,0x80,0x40,0xC0,0x20,0xA0,0x60,0xE0,0x10,0x90,0x50,0xD0,0x30,0xB0,0x70,0xF0,
    0x08,0x88,0x48,0xC8,0x28,0xA8,0x68,0xE8,0x18,0x98,0x58,0xD8,0x38,0xB8,0x78,0xF8,
    0x04,0x84,0x44,0xC4,0x24,0xA4,0x64,0xE4,0x14,0x94,0x54,0xD4,0x34,0xB4,0x74,0xF4,
    0x0C,0x8C,0x4C,0xCC,0x2C,0xAC,0x6C,0xEC,0x1C,0x9C,0x5C,0xDC,0x3C,0xBC,0x7C,0xFC,
    0x02,0x82,0x42,0xC2,0x22,0xA2,0x62,0xE2,0x12,0x92,0x52,0xD2,0x32,0xB2,0x72,0xF2,
    0x0A,0x8A,0x4A,0xCA,0x2A,0xAA,0x6A,0xEA,0x1A,0x9A,0x5A,0xDA,0x3A,0xBA,0x7A,0xFA,
    0x06,0x86,0x46,0xC6,0x26,0xA6,0x66,0xE6,0x16,0x96,0x56,0xD6,0x36,0xB6,0x76,0xF6,
    0x0E,0x8E,0x4E,0xCE,0x2E,0xAE,0x6E,0xEE,0x1E,0x9E,0x5E,0xDE,0x3E,0xBE,0x7E,0xFE,
    0x01,0x81,0x41,0xC1,0x21,0xA1,0x61,0xE1,0x11,0x91,0x51,0xD1,0x31,0xB1,0x71,0xF1,
    0x09,0x89,0x49,0xC9,0x29,0xA9,0x69,0xE9,0x19,0x99,0x59,0xD9,0x39,0xB9,0x79,0xF9,
    0x05,0x85,0x45,0xC5,0x25,0xA5,0x65,0xE5,0x15,0x95,0x55,0xD5,0x35,0xB5,0x75,0xF5,
    0x0D,0x8D,0x4D,0xCD,0x2D,0xAD,0x6D,0xED,0x1D,0x9D,0x5D,0xDD,0x3D,0xBD,0x7D,0xFD,
    0x03,0x83,0x43,0xC3,0x23,0xA3,0x63,0xE3,0x13,0x93,0x53,0xD3,0x33,0xB3,0x73,0xF3,
    0x0B,0x8B,0x4B,0xCB,0x2B,0xAB,0x6B,0xEB,0x1B,0x9B,0x5B,0xDB,0x3B,0xBB,0x7B,0xFB,
    0x07,0x87,0x47,0xC7,0x27,0xA7,0x67,0xE7,0x17,0x97,0x57,0xD7,0x37,0xB7,0x77,0xF7,
    0x0F,0x8F,0x4F,0xCF,0x2F,0xAF,0x6F,0xEF,0x1F,0x9F,0x5F,0xDF,0x3F,0xBF,0x7F,0xFF
};

uint8_t *bb_alloc_packed(int width, int height) {
    size_t n = (size_t)bb_row_bytes(width) * (size_t)height;
    /* calloc: for large buffers the zero pages come straight from the OS, no extra user-space write pass */
    return (uint8_t*)calloc(n + 1, 1);
}

/* ---- bb_find_bbox: early-exit scans + word-OR profile + clz/ctz ---- */

static inline int bb_clz8(uint8_t v) {
#if defined(__GNUC__) || defined(__clang__)
    return v ? __builtin_clz((unsigned)v) - 24 : 8;
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    unsigned long idx;
    if (_BitScanReverse(&idx, (unsigned long)v)) return (int)(7 - idx);
    return 8;
#else
    int n = 0; while (n < 8 && !(v & 0x80)) { v <<= 1; n++; } return n;
#endif
}

static inline int bb_ctz8(uint8_t v) {
#if defined(__GNUC__) || defined(__clang__)
    return v ? __builtin_ctz((unsigned)v) : 8;
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    unsigned long idx;
    if (_BitScanForward(&idx, (unsigned long)v)) return (int)idx;
    return 8;
#else
    int n = 0; while (n < 8 && !(v & 1)) { v >>= 1; n++; } return n;
#endif
}

static inline int bb_row_nonempty(const uint8_t *row, int rb, uint8_t last_mask) {
    int safe = (last_mask == 0xFF) ? rb : rb - 1;
    int i = 0;
    /* 32 bytes per iteration, one combined test: blank margins are the
     * common case and the loop is then pure streaming loads. */
    for (; i <= safe - 32; i += 32) {
#if defined(__AVX2__)
        __m256i v = _mm256_loadu_si256((const __m256i *)(row + i));
        if (!_mm256_testz_si256(v, v)) return 1;
#else
        uint64_t a, b, c, d;
        memcpy(&a, row + i, 8);
        memcpy(&b, row + i + 8, 8);
        memcpy(&c, row + i + 16, 8);
        memcpy(&d, row + i + 24, 8);
        if (a | b | c | d) return 1;
#endif
    }
    for (; i <= safe - 8; i += 8) {
        uint64_t w; memcpy(&w, row + i, 8);
        if (w) return 1;
    }
    for (; i < rb; i++) {
        uint8_t v = (i == rb - 1) ? (uint8_t)(row[i] & last_mask) : row[i];
        if (v) return 1;
    }
    return 0;
}

static inline uint64_t coverage_load_word(const uint8_t *src) {
    uint64_t word;
    memcpy(&word, src, sizeof(word));
    return word;
}

static inline uint64_t coverage_load_le_word(const uint8_t *src) {
#if defined(_WIN32) || (defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
    return coverage_load_word(src);
#elif defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    return __builtin_bswap64(coverage_load_word(src));
#else
    uint64_t word = 0;
    for (int i = 0; i < 8; i++) word |= (uint64_t)src[i] << (i * 8);
    return word;
#endif
}

static inline int coverage_popcount(uint64_t word) {
#if defined(__POPCNT__)
    return __builtin_popcountll(word);
#else
    word -= (word >> 1) & UINT64_C(0x5555555555555555);
    word = (word & UINT64_C(0x3333333333333333)) + ((word >> 2) & UINT64_C(0x3333333333333333));
    word = (word + (word >> 4)) & UINT64_C(0x0f0f0f0f0f0f0f0f);
    return (int)((word * UINT64_C(0x0101010101010101)) >> 56);
#endif
}

static int coverage_impl(const uint8_t *packed, int stride, int row_count,
                         const uint64_t *columns, int width, int64_t *sums) {
    if (width <= 0 || row_count <= 0 || stride <= 0) return -1;

    const uint64_t *end = columns + (size_t)width * 4;
    const uint64_t *word_end = columns;
    int first_byte = stride, last_byte = 0;
    for (const uint64_t *col = columns; col != end; col += 4) {
        if (col[0] > col[1] || col[1] >= (uint64_t)stride) return -1;
        if ((int)col[0] < first_byte) first_byte = (int)col[0];
        if ((int)col[1] > last_byte) last_byte = (int)col[1];
    }
    /* Only the prefix with a full readable word can avoid per-row bounds tests. */
    while (word_end != end && word_end[2] && (int)word_end[0] <= stride - 8)
        word_end += 4;

    int byte_count = last_byte - first_byte + 1;
    for (int y = 0; y < row_count; y++, packed += stride) {
        if (!bb_row_nonempty(packed + first_byte, byte_count, 0xff)) continue;
        const uint64_t *col = columns;
        int64_t *sum = sums;
        for (; col != word_end; col += 4, sum++)
            *sum += coverage_popcount(coverage_load_le_word(packed + col[0]) & col[2]);
        for (; col != end; col += 4, sum++) {
            int first = (int)col[0], last = (int)col[1];
            if (col[2] && first <= stride - 8) {
                *sum += coverage_popcount(coverage_load_le_word(packed + first) & col[2]);
                continue;
            }

            uint32_t left = (uint32_t)col[3], right = (uint32_t)(col[3] >> 32);
            if (first == last) {
                *sum += coverage_popcount(packed[first] & left & right);
                continue;
            }
            int64_t count = coverage_popcount((packed[first] & left) | ((packed[last] & right) << 8));
            int i = first + 1;
            for (; i <= last - 8; i += 8) count += coverage_popcount(coverage_load_word(packed + i));
            uint64_t tail = 0;
            for (int shift = 0; i < last; i++, shift += 8) tail |= (uint64_t)packed[i] << shift;
            *sum += count + coverage_popcount(tail);
        }
    }
    return 0;
}

TC_API void tc_accumulate_coverage(const uint8_t *packed, int stride, int row_count,
                                   const uint64_t *columns, int width, int64_t *sums) {
    (void)coverage_impl(packed, stride, row_count, columns, width, sums);
}

TC_API int tc_accumulate_coverage_checked(const uint8_t *packed, size_t packed_cap, int stride,
                                          int row_count, const uint64_t *columns, int width,
                                          int64_t *sums) {
    if (!packed || !columns || !sums || stride <= 0 || row_count <= 0 || width <= 0 ||
        (size_t)width > (size_t)PTRDIFF_MAX / (4 * sizeof(*columns)) ||
        (size_t)row_count > packed_cap / (size_t)stride ||
        (size_t)row_count > (size_t)PTRDIFF_MAX / (size_t)stride) return -1;
    return coverage_impl(packed, stride, row_count, columns, width, sums);
}

/* One row's contribution to the horizontal bounds. Pixels below *lp can
 * only be in bytes [0..*lp/8], pixels above *rp only in [*rp/8..last];
 * two ascending word-wise loops cover exactly that union. The left pass
 * stops at the first hit (nothing further left exists); the right pass
 * remembers the last nonzero word. */
static void bbox_scan_row(const uint8_t *row, int row_bytes,
                          uint8_t last_byte_mask,
                          int *lp, int *rp) {
    int l = *lp, r = *rp;
    int rb = row_bytes;

    /* ---- left: only pixels at x < l can improve l -> bytes [0, lim) ---- */
    {
        int lim = ((l < rb * 8) ? l : rb * 8 - 1) >> 3;
        lim++;
        if (lim > rb) lim = rb;

        int wl = (lim < rb - 1) ? lim : rb - 1;   /* word region excludes the masked last byte */
        int i = 0;

        for (; i + 32 <= wl; i += 32) {
            uint64_t a, b, c, d;
            memcpy(&a, row + i, 8);
            memcpy(&b, row + i + 8, 8);
            memcpy(&c, row + i + 16, 8);
            memcpy(&d, row + i + 24, 8);
            if (a | b | c | d) break;
        }
        for (; i + 8 <= wl; i += 8) {
            uint64_t w;
            memcpy(&w, row + i, 8);
            if (w) break;
        }
        for (; i < lim; i++) {
            uint8_t v = (i == rb - 1) ? (uint8_t)(row[i] & last_byte_mask) : row[i];
            if (v) {
                int x = i * 8 + bb_clz8(v);
                if (x < l) l = x;
                break;
            }
        }
    }

    /* ---- right: only pixels at x > r can improve r -> bytes [lo, rb) ----
     * Scanned DOWNWARD with early exit at the first non-zero byte: cost is
     * the distance from the right edge to the last ink, not to the end of
     * the whole remaining row. Byte-wise search inside a hit word keeps it
     * endian-independent. */
    {
        int lo = (r < 0) ? 0 : (r >> 3);
        int i = rb - 1;
        uint8_t v = (uint8_t)(row[i] & last_byte_mask);

        if (v) {
            int x = i * 8 + 7 - bb_ctz8(v);
            if (x > r) r = x;
        } else {
            i--;
            for (; i - 31 >= lo; i -= 32) {
                uint64_t a, b, c, d;
                memcpy(&a, row + i - 31, 8);
                memcpy(&b, row + i - 23, 8);
                memcpy(&c, row + i - 15, 8);
                memcpy(&d, row + i - 7, 8);
                if (a | b | c | d) break;
            }
            for (; i - 7 >= lo; i -= 8) {
                uint64_t w;
                memcpy(&w, row + i - 7, 8);
                if (w) break;
            }
            for (; i >= lo; i--) {
                if (row[i]) {
                    int x = i * 8 + 7 - bb_ctz8(row[i]);
                    if (x > r) r = x;
                    break;
                }
            }
        }
    }

    *lp = l;
    *rp = r;
}

/* ---- top / bottom row search ----
 * Both scans stop at the first ink, so on a normal page they are a few hundred KB. On a blank or nearly
 * blank huge page they stream the whole buffer on one core. The head of the range is therefore scanned
 * serially (cheap, and the common case ends there); only when it is still blank is the rest searched by
 * the whole OpenMP team in ~1 MB chunks that are handed out in scan order, so every row below the best
 * hit found so far is still examined and the result is exactly the first (last) non-empty row. */
#define BBOX_SERIAL_BYTES ((size_t)512 << 10)      /* serial head */
#define BBOX_PAR_MIN_BYTES ((size_t)4 << 20)       /* below this a team costs more than it saves */
#define BBOX_CHUNK_BYTES ((size_t)1 << 20)

static int bbox_first_row(const uint8_t *buf, int rb, uint8_t last_mask, int y0, int y1) {
    int head = (int)(BBOX_SERIAL_BYTES / (size_t)rb); if (head < 1) head = 1;
    int ys = y0 + head < y1 ? y0 + head : y1;
    for (int y = y0; y < ys; y++)
        if (bb_row_nonempty(buf + (size_t)y * rb, rb, last_mask)) return y;
    if (ys >= y1) return -1;
#ifdef _OPENMP
    if ((size_t)(y1 - ys) * (size_t)rb >= BBOX_PAR_MIN_BYTES && omp_get_max_threads() > 1 && !omp_in_parallel()) {
        int chunk = (int)(BBOX_CHUNK_BYTES / (size_t)rb); if (chunk < 1) chunk = 1;
        const int nch = (y1 - ys + chunk - 1) / chunk;
        int found = y1;
#pragma omp parallel for schedule(dynamic, 1)
        for (int c = 0; c < nch; c++) {
            int cur;
#pragma omp atomic read
            cur = found;
            const int ya = ys + c * chunk;
            if (ya >= cur) continue;               /* a hit above this chunk already exists */
            const int yb = ya + chunk < y1 ? ya + chunk : y1;
            for (int y = ya; y < yb && y < cur; y++) {
                if (bb_row_nonempty(buf + (size_t)y * rb, rb, last_mask)) {
#pragma omp critical(bbox_rows)
                    { if (y < found) found = y; }
                    break;
                }
            }
        }
        return found < y1 ? found : -1;
    }
#endif
    for (int y = ys; y < y1; y++)
        if (bb_row_nonempty(buf + (size_t)y * rb, rb, last_mask)) return y;
    return -1;
}

/* last non-empty row in [y0, y1), or -1 */
static int bbox_last_row(const uint8_t *buf, int rb, uint8_t last_mask, int y0, int y1) {
    int head = (int)(BBOX_SERIAL_BYTES / (size_t)rb); if (head < 1) head = 1;
    int ye = y1 - head > y0 ? y1 - head : y0;     /* serial part is [ye, y1) */
    for (int y = y1 - 1; y >= ye; y--)
        if (bb_row_nonempty(buf + (size_t)y * rb, rb, last_mask)) return y;
    if (ye <= y0) return -1;
#ifdef _OPENMP
    if ((size_t)(ye - y0) * (size_t)rb >= BBOX_PAR_MIN_BYTES && omp_get_max_threads() > 1 && !omp_in_parallel()) {
        int chunk = (int)(BBOX_CHUNK_BYTES / (size_t)rb); if (chunk < 1) chunk = 1;
        const int nch = (ye - y0 + chunk - 1) / chunk;
        int found = y0 - 1;
#pragma omp parallel for schedule(dynamic, 1)
        for (int c = 0; c < nch; c++) {
            int cur;
#pragma omp atomic read
            cur = found;
            const int yhi = ye - 1 - c * chunk;     /* chunks walk upward from the bottom */
            if (yhi <= cur) continue;
            const int ylo = yhi - chunk + 1 > y0 ? yhi - chunk + 1 : y0;
            for (int y = yhi; y >= ylo && y > cur; y--) {
                if (bb_row_nonempty(buf + (size_t)y * rb, rb, last_mask)) {
#pragma omp critical(bbox_rows)
                    { if (y > found) found = y; }
                    break;
                }
            }
        }
        return found >= y0 ? found : -1;
    }
#endif
    for (int y = ye - 1; y >= y0; y--)
        if (bb_row_nonempty(buf + (size_t)y * rb, rb, last_mask)) return y;
    return -1;
}

#ifndef BB_PF
#define BB_PF 32
#endif
int bb_find_bbox(const uint8_t *buf, int width, int height,
                 int *left, int *top, int *right, int *bottom) {
    int row_bytes = bb_row_bytes(width);
    if (row_bytes <= 0 || height <= 0) return 0;

    int pad_bits = row_bytes * 8 - width;
    uint8_t last_byte_mask = (uint8_t)(0xFF << pad_bits);

    /* top: first non-empty row */
    int t = bbox_first_row(buf, row_bytes, last_byte_mask, 0, height);
    if (t < 0) return 0;

    /* bottom: last non-empty row (row t is non-empty, so b >= t) */
    int b = bbox_last_row(buf, row_bytes, last_byte_mask, t, height);
    if (b < 0) b = t;

    int l = width, r = -1;
    int rows_to_scan = b - t + 1;

#ifdef _OPENMP
    if (rows_to_scan > 64 && omp_get_max_threads() > 1) {
        /* Serial warm-up: on most pages the bounds saturate within a few
         * rows, and then the whole parallel section is skipped. */
        int next_row = t;
        for (; next_row <= b &&
               next_row - t < 32 &&
               (l > 0 || r < width - 1);
             ++next_row) {
            bbox_scan_row(buf + (size_t)next_row * row_bytes,
                          row_bytes, last_byte_mask, &l, &r);
        }
        if (next_row <= b && !(l == 0 && r == width - 1)) {
            int nt = omp_get_max_threads();
            int *pl = (int*)malloc(sizeof(int) * 2 * (size_t)nt);
            if (pl) {
                for (int th = 0; th < nt; th++) {
                    pl[th] = l;
                    pl[nt + th] = r;
                }
#pragma omp parallel num_threads(nt)
                {
                    int tid = omp_get_thread_num();
                    int ml = l;
                    int mr = r;
#pragma omp for schedule(static)
                    for (int y = next_row; y <= b; ++y) {
                        bbox_scan_row(buf + (size_t)y * row_bytes,
                                      row_bytes, last_byte_mask, &ml, &mr);
                    }
                    pl[tid] = ml;
                    pl[nt + tid] = mr;
                }
                for (int th = 0; th < nt; th++) {
                    if (pl[th] < l) l = pl[th];
                    if (pl[nt + th] > r) r = pl[nt + th];
                }
                free(pl);
            } else {
                for (int y = next_row;
                     y <= b && (l > 0 || r < width - 1);
                     ++y) {
                    bbox_scan_row(buf + (size_t)y * row_bytes,
                                  row_bytes, last_byte_mask, &l, &r);
                }
            }
        }
    } else
#endif
    {
        for (int y = t; y <= b && (l > 0 || r < width - 1); ++y) {
#if defined(__GNUC__) || defined(__clang__)
            /* rows are a (usually 4 KB-class) stride apart: each scan touches a fresh line and page at
             * both ends, so latency, not bandwidth, is the cost. Fetch both ends BB_PF rows ahead. */
            if (y + BB_PF <= b) {
                const uint8_t *pr = buf + (size_t)(y + BB_PF) * row_bytes;
                __builtin_prefetch(pr, 0, 3);
                __builtin_prefetch(pr + (r < 0 ? 0 : (r >> 3)), 0, 3);
                __builtin_prefetch(pr + row_bytes - 1, 0, 3);
            }
#endif
            bbox_scan_row(buf + (size_t)y * row_bytes,
                          row_bytes, last_byte_mask, &l, &r);
        }
    }

    *left = l;
    *top = t;
    *right = r + 1;
    *bottom = b + 1;
    return 1;
}

/* ===================== portable byte-order helpers ===================== */

#if defined(__GNUC__) || defined(__clang__)
#  define BB_BSWAP64(x) __builtin_bswap64((uint64_t)(x))
#elif defined(_MSC_VER)
#  define BB_BSWAP64(x) _byteswap_uint64((uint64_t)(x))
#else
static inline uint64_t bb_bswap64(uint64_t x) {
    x = ((x & 0x00000000FFFFFFFFull) << 32) | ((x >> 32) & 0x00000000FFFFFFFFull);
    x = ((x & 0x0000FFFF0000FFFFull) << 16) | ((x >> 16) & 0x0000FFFF0000FFFFull);
    x = ((x & 0x00FF00FF00FF00FFull) << 8)  | ((x >> 8)  & 0x00FF00FF00FF00FFull);
    return x;
}
#  define BB_BSWAP64(x) bb_bswap64((uint64_t)(x))
#endif

/* Load 8 bytes as a uint64 where the result's MSB is the first bit of
 * the stream (MSB-first bit order). */
static inline uint64_t bb_load_be64(const uint8_t *p) {
    uint64_t v;
    memcpy(&v, p, 8);
    return BB_BSWAP64(v);
}

/* Store 64 bits of stream (MSB = first bit) into 8 consecutive bytes. */
static inline void bb_store_be64(uint8_t *p, uint64_t v, int or_mode) {
    if (or_mode) {
        uint64_t d;
        memcpy(&d, p, 8);
        d |= BB_BSWAP64(v);
        memcpy(p, &d, 8);
    } else {
        uint64_t n = BB_BSWAP64(v);
        memcpy(p, &n, 8);
    }
}

/* Top 8 bits of source starting at absolute bit position spos
 * (MSB-first). Reads at most one byte past the last byte needed --
 * same guard-byte contract as the old peek8. */
static inline uint8_t bb_src8(const uint8_t *src, long spos) {
    long bi = spos >> 3;
    unsigned sh = (unsigned)(spos & 7);
    if (sh == 0) return src[bi];
    return (uint8_t)(((unsigned)src[bi] << sh) |
                     ((unsigned)src[bi + 1] >> (8 - sh)));
}

/* Top 64 bits of source starting at bit position spos. Caller
 * guarantees >= 64 bits remain in the copy range, so every byte read
 * is a needed byte (no guard required). */
static inline uint64_t bb_src64(const uint8_t *src, long spos) {
    long bi = spos >> 3;
    unsigned sh = (unsigned)(spos & 7);
    uint64_t w = bb_load_be64(src + bi);
    if (sh == 0) return w;
    return (w << sh) | ((uint64_t)src[bi + 8] >> (8 - sh));
}

/* Copies `nbits` bits from src (starting at bit src_off) to dst (starting
 * at bit dst_off). or_mode: 0=overwrite, 1=OR-combine.
 * src and dst must not overlap (same as before). */
static void copy_bits(const uint8_t *restrict src, long src_off,
                      uint8_t *restrict dst, long dst_off,
                      long nbits, int or_mode) {
    if (nbits <= 0) return;

    /* ---- Fast path: both offsets byte-aligned ---- */
    if (((src_off | dst_off) & 7) == 0) {
        const uint8_t *restrict s = src + (src_off >> 3);
        uint8_t *restrict d = dst + (dst_off >> 3);

        size_t whole = (size_t)(nbits >> 3);
        long tail = nbits & 7;

        if (or_mode) {
            size_t i = 0;
#if defined(__AVX2__)
            for (; i + 32 <= whole; i += 32) {
                __m256i a = _mm256_loadu_si256((const __m256i *)(s + i));
                if (_mm256_testz_si256(a, a)) continue;
                __m256i b = _mm256_loadu_si256((const __m256i *)(d + i));
                _mm256_storeu_si256((__m256i *)(d + i), _mm256_or_si256(a, b));
            }
#endif
            for (; i + 8 <= whole; i += 8) {
                uint64_t a;
                memcpy(&a, s + i, 8);

                if (!a) continue;

                uint64_t b;
                memcpy(&b, d + i, 8);
                b |= a;
                memcpy(d + i, &b, 8);
            }

            for (; i < whole; i++) {
                uint8_t a = s[i];
                if (a) d[i] |= a;
            }
        } else {
            memcpy(d, s, whole);
        }

        if (tail) {
            uint8_t mask = (uint8_t)(0xFFu << (8 - tail));
            uint8_t sv = (uint8_t)(s[whole] & mask);

            if (or_mode) {
                if (sv) d[whole] |= sv;
            } else {
                d[whole] = (uint8_t)((d[whole] & ~mask) | sv);
            }
        }

        return;
    }

    /* ---- General path ---- */
    long spos = src_off, dpos = dst_off, rem = nbits;

    /* 1) leading partial destination byte */
    if (dpos & 7) {
        int take = 8 - (int)(dpos & 7);
        if ((long)take > rem) take = (int)rem;

        uint8_t v = (uint8_t)(bb_src8(src, spos) >> (8 - take));
        int lsh = 8 - (int)(dpos & 7) - take;

        uint8_t mask = (uint8_t)(((1u << take) - 1u) << lsh);
        uint8_t val = (uint8_t)(v << lsh);
        uint8_t bits = (uint8_t)(val & mask);

        uint8_t *p = &dst[dpos >> 3];

        if (or_mode) {
            if (bits) *p |= bits;
        } else {
            *p = (uint8_t)((*p & ~mask) | bits);
        }

        spos += take;
        dpos += take;
        rem -= take;
    }

#if defined(__AVX2__)
    /* 1b) 256-bit chunks: shift the MSB-first bit stream left by sh bits
     * using 16-bit lanes. Word i of the output = (W_i << sh) |
     * (W_{i+1} >> (16 - sh)), where W_i is the 16-bit big-endian value of
     * source bytes (2i, 2i+1) from the chunk start -- identical bits to the
     * scalar bb_src64/bb_store_be64 path below. The cross-word helper loads
     * s+2..s+33, so chunks run only while >= 512 bits remain: the helper
     * then never passes the one-guard-byte read contract. */
    if (rem >= 512) {
        const uint8_t *restrict s = src + (spos >> 3);
        uint8_t *restrict d = dst + (dpos >> 3);
        unsigned sh = (unsigned)(spos & 7);
        long left = rem;

        if (sh == 0) {
            while (left >= 512) {
                __m256i v = _mm256_loadu_si256((const __m256i *)s);

                if (!or_mode || !_mm256_testz_si256(v, v)) {
                    if (or_mode) {
                        __m256i b = _mm256_loadu_si256((const __m256i *)d);
                        _mm256_storeu_si256((__m256i *)d, _mm256_or_si256(v, b));
                    } else {
                        _mm256_storeu_si256((__m256i *)d, v);
                    }
                }
                s += 32; d += 32; left -= 256;
            }
        } else {
            /* AVX2 has no register-count 16-bit shift (that is AVX512VL),
             * so specialize on the 7 non-zero shift amounts. The result is
             * byte-swapped inside each 16-bit lane (vpshufb) so storeu
             * emits the stream MSB-first. */
            const __m256i sw = _mm256_setr_epi8(
                1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14,
                1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14);
            /* vpshufb BEFORE the shifts: the lanes must hold big-endian
             * 16-bit words first, because shifting a byte-swapped value is
             * not the same as byte-swapping the shifted result (carry bits
             * cross the byte boundary in the wrong direction otherwise).
             * Result is swapped back for the little-endian store. */
            #define BB_COPY_CHUNK(SH)                                            \
                do {                                                             \
                    __m256i v = _mm256_shuffle_epi8(                            \
                        _mm256_loadu_si256((const __m256i *)s), sw);            \
                    __m256i e = _mm256_shuffle_epi8(                            \
                        _mm256_loadu_si256((const __m256i *)(s + 2)), sw);      \
                    __m256i o = _mm256_shuffle_epi8(_mm256_or_si256(             \
                        _mm256_slli_epi16(v, (SH)),                            \
                        _mm256_srli_epi16(e, 16 - (SH))), sw);                  \
                    if (!or_mode || !_mm256_testz_si256(o, o)) {                \
                        if (or_mode) {                                          \
                            __m256i b = _mm256_loadu_si256((const __m256i *)d); \
                            _mm256_storeu_si256((__m256i *)d,                    \
                                                _mm256_or_si256(o, b));         \
                        } else {                                                \
                            _mm256_storeu_si256((__m256i *)d, o);               \
                        }                                                       \
                    }                                                           \
                    s += 32; d += 32; left -= 256;                              \
                } while (0)

            switch (sh) {
            case 1: while (left >= 512) BB_COPY_CHUNK(1); break;
            case 2: while (left >= 512) BB_COPY_CHUNK(2); break;
            case 3: while (left >= 512) BB_COPY_CHUNK(3); break;
            case 4: while (left >= 512) BB_COPY_CHUNK(4); break;
            case 5: while (left >= 512) BB_COPY_CHUNK(5); break;
            case 6: while (left >= 512) BB_COPY_CHUNK(6); break;
            default: while (left >= 512) BB_COPY_CHUNK(7); break;
            }
            #undef BB_COPY_CHUNK
        }
        long nchunk = (rem - 256) >> 8;   /* chunks run; leaves 256..511 bits */
        spos += nchunk << 8;
        dpos += nchunk << 8;
        rem  -= nchunk << 8;
    }
#endif

    /* 2) 64-bit blocks */
    while (rem >= 64) {
        uint64_t v = bb_src64(src, spos);

        if (v != 0 || !or_mode)
            bb_store_be64(dst + (dpos >> 3), v, or_mode);

        spos += 64;
        dpos += 64;
        rem -= 64;
    }

    /* 3) whole destination bytes */
    while (rem >= 8) {
        uint8_t v = bb_src8(src, spos);

        if (v != 0 || !or_mode) {
            uint8_t *p = &dst[dpos >> 3];

            if (or_mode)
                *p |= v;
            else
                *p = v;
        }

        spos += 8;
        dpos += 8;
        rem -= 8;
    }

    /* 4) trailing partial byte */
    if (rem > 0) {
        int take = (int)rem;

        uint8_t v = (uint8_t)(bb_src8(src, spos) >> (8 - take));
        int lsh = 8 - take;

        uint8_t mask = (uint8_t)(((1u << take) - 1u) << lsh);
        uint8_t val = (uint8_t)(v << lsh);
        uint8_t bits = (uint8_t)(val & mask);

        uint8_t *p = &dst[dpos >> 3];

        if (or_mode) {
            if (bits) *p |= bits;
        } else {
            *p = (uint8_t)((*p & ~mask) | bits);
        }
    }
}

uint8_t *bb_crop(const uint8_t *buf, int width, int height,
                  int left, int top, int right, int bottom,
                  int *out_width, int *out_height) {
    if (left < 0) left = 0;
    if (top < 0) top = 0;
    if (right > width) right = width;
    if (bottom > height) bottom = height;
    if (right <= left || bottom <= top) { *out_width = 0; *out_height = 0; return NULL; }
    int w = right - left;
    int h = bottom - top;

    int src_row_bytes = bb_row_bytes(width);
    uint8_t *dst = bb_alloc_packed(w, h);
    if (!dst) return NULL;
    int dst_row_bytes = bb_row_bytes(w);

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(h > 64)
#endif
    for (int y = 0; y < h; y++) {
        const uint8_t *srcrow = buf + (size_t)(top + y) * src_row_bytes;
        uint8_t *dstrow = dst + (size_t)y * dst_row_bytes;
        copy_bits(srcrow, left, dstrow, 0, w, 0);
    }

    *out_width = w; *out_height = h;
    return dst;
}

void bb_blit_or(uint8_t *dst, int dst_width, int dst_height,
                 const uint8_t *src, int src_width, int src_height,
                 int dst_x, int dst_y) {
    int dst_row_bytes = bb_row_bytes(dst_width);
    int src_row_bytes = bb_row_bytes(src_width);
    if ((int64_t)dst_x + src_width <= 0 || dst_x >= dst_width) return;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(src_height > 64)
#endif
    for (int y = 0; y < src_height; y++) {
        int64_t dy = (int64_t)dst_y + y;
        if (dy < 0 || dy >= dst_height) continue;

        int x0 = 0, w = src_width;
        if (dst_x < 0) { x0 = -dst_x; w -= x0; }
        if (w <= 0) continue;
        int avail = dst_width - (dst_x + x0);
        if (avail <= 0) continue;
        if (w > avail) w = avail;

        const uint8_t *srcrow = src + (size_t)y * src_row_bytes;
        uint8_t *dstrow = dst + (size_t)dy * dst_row_bytes;
        copy_bits(srcrow, x0, dstrow, dst_x + x0, w, 1);
    }
}

/* ===== bb_blit_or_rotate for 90/270: tiled transpose + clipped OR =====
 *
 * Each source tile is transposed with an 8x8 block kernel into a small
 * on-stack scratch image (L1-resident), and its rows are OR-ed into the canvas
 * with copy_bits (64-bit word ORs, clipped to the canvas). No full-size
 * temporary is allocated -- same memory contract as before.
 *
 * Threading: parallel over tile ROW-bands only. A band owns whole canvas rows,
 * and canvas bytes straddling two horizontally adjacent tiles (dst_x is an
 * arbitrary bit offset) are therefore only ever touched by one thread, so no
 * atomics are needed. */
#if defined(__GNUC__) || defined(__clang__)
#define ROT_INLINE static inline __attribute__((always_inline))
#else
#define ROT_INLINE static inline
#endif

#ifndef RB_TILE_G
#define RB_TILE_G    128                /* groups per tile (256 source rows) */
#endif
#ifndef BB_EXP_TB
#define BB_EXP_TB 64                     /* area path 90/270: output columns per block */
#endif
#ifndef RB_WIDE_MIN_SRCH
#define RB_WIDE_MIN_SRCH 4096
#endif
#ifndef RB_WIDE_MIN_DSTH
#define RB_WIDE_MIN_DSTH 0
#endif
#ifndef RB_TILE_XB_MAX
#define RB_TILE_XB_MAX 128              /* widest band (bytes) = scratch size; actual width chosen per call */
#endif
#ifndef RB_TILE_XB
#define RB_TILE_XB   8                  /* byte-columns per tile (64 cols): a sheet blits ONE item into many
                                         * consecutive haloed canvas strips, and a band is the unit of waste at each
                                         * strip edge -- measured 30 ms -> 17.6 ms per item vs 32 */
#endif
#define RB_SCR_STRIDE (RB_TILE_G + 8)   /* bytes per scratch row (+guard for copy_bits) */

/* Keeping the SIMD kernels out of the large rotation loop avoids register spills in GCC. */
#if defined(__GNUC__) || defined(__clang__)
#define ROT_KERNEL static __attribute__((noinline))
#elif defined(_MSC_VER)
#define ROT_KERNEL static __declspec(noinline)
#else
#define ROT_KERNEL static
#endif

#ifndef ROT_PF_UNITS
#define ROT_PF_UNITS 4
#endif

#if BB_ROT_SIMD
#if ROT_PF_UNITS > 0
ROT_INLINE void rot_prefetch_rows(const uint8_t *p, size_t rb, int nrows) {
    for (int k = 0; k < nrows; ++k)
        _mm_prefetch((const char *)(p + (size_t)k * rb), _MM_HINT_T0);
}
#endif

/* 16 source rows x 8 byte-columns -> 64 scratch rows of 16 bits (two adjacent
 * row groups). The 16 rows are loaded as 64-bit pieces and byte-transposed
 * with three rounds of unpacks into eight vectors N_b (lane j = byte b of row
 * ord[j]); each N_b yields its eight pixel columns with movemask + self-add.
 * Row order `ord` makes the 16-bit result match the scalar kernel exactly:
 * 90 deg  -> group g in the low byte, bit i = row i within the group
 * 270 deg -> BITREV'd bytes, bit 7-i = row i, group g in the low byte.
 * This contract was checked against the scalar transpose below. */
ROT_KERNEL void rot_unit16x8(const uint8_t *base, size_t rb, const int is90,
                             uint8_t *scr_g, int *any) {
    static const unsigned char ord90[16]  = { 8, 9,10,11,12,13,14,15,  0, 1, 2, 3, 4, 5, 6, 7 };
    static const unsigned char ord270[16] = { 7, 6, 5, 4, 3, 2, 1, 0, 15,14,13,12,11,10, 9, 8 };
    const unsigned char *ord = is90 ? ord90 : ord270;
    __m128i R[16];
    __m128i acc = _mm_setzero_si128();
    for (int j = 0; j < 16; ++j) {
        R[j] = _mm_loadl_epi64((const __m128i *)(base + (size_t)ord[j] * rb));
        acc = _mm_or_si128(acc, R[j]);
    }
    if (_mm_movemask_epi8(_mm_cmpeq_epi8(acc, _mm_setzero_si128())) == 0xFFFF)
        return;                                   /* blank unit: scratch already zero */
    *any = 1;

    __m128i Z[4], Y[4];
    for (int h = 0; h < 2; ++h) {
        const __m128i *r = &R[8 * h];
        __m128i S0 = _mm_unpacklo_epi8(r[0], r[1]), S1 = _mm_unpacklo_epi8(r[2], r[3]);
        __m128i S2 = _mm_unpacklo_epi8(r[4], r[5]), S3 = _mm_unpacklo_epi8(r[6], r[7]);
        __m128i Q0 = _mm_unpacklo_epi16(S0, S1), Q1 = _mm_unpackhi_epi16(S0, S1);
        __m128i Q2 = _mm_unpacklo_epi16(S2, S3), Q3 = _mm_unpackhi_epi16(S2, S3);
        __m128i *o = h ? Y : Z;
        o[0] = _mm_unpacklo_epi32(Q0, Q2); o[1] = _mm_unpackhi_epi32(Q0, Q2);
        o[2] = _mm_unpacklo_epi32(Q1, Q3); o[3] = _mm_unpackhi_epi32(Q1, Q3);
    }
    __m128i N[8];
    for (int m = 0; m < 4; ++m) {
        N[2 * m]     = _mm_unpacklo_epi64(Z[m], Y[m]);
        N[2 * m + 1] = _mm_unpackhi_epi64(Z[m], Y[m]);
    }
    for (int b = 0; b < 8; ++b) {
        __m128i x = N[b];
        uint8_t *out = scr_g + (size_t)(b * 8) * RB_SCR_STRIDE;
        for (int k = 0; k < 8; ++k) {
            uint16_t m16 = (uint16_t)_mm_movemask_epi8(x);
            memcpy(out + (size_t)k * RB_SCR_STRIDE, &m16, 2);
            x = _mm_add_epi8(x, x);
        }
    }
}

#if defined(__AVX2__)
/* 32 source rows x 8 byte-columns -> 64 scratch rows of 32 bits (four adjacent row groups g..g+3, group g in
 * the lowest byte). Same byte transpose as rot_unit16x8, but each ymm holds two independent 16-row halves
 * (one per 128-bit lane), so one vpmovmskb yields 32 columns' bits instead of 16: half the movemasks
 * (they all issue on one port) and half the scratch stores per source bit.
 * `base` is the first (lowest-y) row of the 32-row block. The lower lane carries groups g, g+1, the upper
 * lane g+2, g+3; for 90 deg group g has the HIGHEST y of the block, for 270 the lowest -- exactly the
 * 16-row kernel's row orders, applied per lane. */
ROT_KERNEL void rot_unit32x8(const uint8_t *base, size_t rb, const int is90,
                             uint8_t *scr_g, int *any) {
    static const unsigned char ord90[16]  = { 8, 9,10,11,12,13,14,15,  0, 1, 2, 3, 4, 5, 6, 7 };
    static const unsigned char ord270[16] = { 7, 6, 5, 4, 3, 2, 1, 0, 15,14,13,12,11,10, 9, 8 };
    const unsigned char *ord = is90 ? ord90 : ord270;
    const uint8_t *lo_base = is90 ? base + 16 * rb : base;
    const uint8_t *hi_base = is90 ? base : base + 16 * rb;
    __m256i R[16];
    __m256i acc = _mm256_setzero_si256();
    for (int j = 0; j < 16; ++j) {
        __m128i a = _mm_loadl_epi64((const __m128i *)(lo_base + (size_t)ord[j] * rb));
        __m128i b = _mm_loadl_epi64((const __m128i *)(hi_base + (size_t)ord[j] * rb));
        R[j] = _mm256_inserti128_si256(_mm256_castsi128_si256(a), b, 1);
        acc = _mm256_or_si256(acc, R[j]);
    }
    if (_mm256_testz_si256(acc, acc))
        return;                                   /* blank unit: scratch already zero */
    *any = 1;

    __m256i Z[4], Y[4];
    for (int h = 0; h < 2; ++h) {
        const __m256i *r = &R[8 * h];
        __m256i S0 = _mm256_unpacklo_epi8(r[0], r[1]), S1 = _mm256_unpacklo_epi8(r[2], r[3]);
        __m256i S2 = _mm256_unpacklo_epi8(r[4], r[5]), S3 = _mm256_unpacklo_epi8(r[6], r[7]);
        __m256i Q0 = _mm256_unpacklo_epi16(S0, S1), Q1 = _mm256_unpackhi_epi16(S0, S1);
        __m256i Q2 = _mm256_unpacklo_epi16(S2, S3), Q3 = _mm256_unpackhi_epi16(S2, S3);
        __m256i *o = h ? Y : Z;
        o[0] = _mm256_unpacklo_epi32(Q0, Q2); o[1] = _mm256_unpackhi_epi32(Q0, Q2);
        o[2] = _mm256_unpacklo_epi32(Q1, Q3); o[3] = _mm256_unpackhi_epi32(Q1, Q3);
    }
    __m256i N[8];
    for (int m = 0; m < 4; ++m) {
        N[2 * m]     = _mm256_unpacklo_epi64(Z[m], Y[m]);
        N[2 * m + 1] = _mm256_unpackhi_epi64(Z[m], Y[m]);
    }
    for (int b = 0; b < 8; ++b) {
        __m256i x = N[b];
        uint8_t *out = scr_g + (size_t)(b * 8) * RB_SCR_STRIDE;
        for (int k = 0; k < 8; ++k) {
            uint32_t m32 = (uint32_t)_mm256_movemask_epi8(x);
            memcpy(out + (size_t)k * RB_SCR_STRIDE, &m32, 4);
            x = _mm256_add_epi8(x, x);
        }
    }
}
#endif
#endif

ROT_INLINE void rotate_blit_impl(const uint8_t *src, int width, int height,
                                 uint8_t *dst, int dst_width, int dst_height,
                                 int dst_x, int dst_y, const int is90) {
    const size_t rb  = (size_t)bb_row_bytes(width);
    const size_t drb = (size_t)bb_row_bytes(dst_width);
    const int NG  = (height + 7) >> 3;
    const int NXB = (int)rb;
    /* Band width in bytes. Reading a band touches `height` source rows x 8*xbt px; with a row stride of
     * rb bytes (4 KB class) every row is its own cache line AND its own page, so for tall sources an
     * 8-byte band re-streams every line 8 times and thrashes the DTLB/STLB (full 32k x 35k page:
     * 250-340 ms at 8 B, ~125 ms at 32 B). A wide band costs edge waste when the destination is cut into
     * thin canvas strips (band = 8*xbt canvas rows are built, then clipped), so use it only when both the
     * source is tall and the destination is big. */
    const int xbt = (height >= RB_WIDE_MIN_SRCH && dst_height >= RB_WIDE_MIN_DSTH) ? RB_TILE_XB_MAX : RB_TILE_XB;
    const int nxt = (NXB + xbt - 1) / xbt;
    const int ngt = (NG  + RB_TILE_G  - 1) / RB_TILE_G;
    const int nfull = height >> 3, part = height & 7;
    const int rot_w = height;                 /* width of the rotated image */

#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic) \
        if((size_t)width * (size_t)height > ((size_t)1 << 20) && nxt > 1 && omp_get_max_threads() > 1)
#endif
    for (int xt = 0; xt < nxt; ++xt) {
        uint8_t scr[8 * 8 * RB_SCR_STRIDE];       /* one 8-byte sub-band */

        const int xb_lo = xt * xbt;
        int xb_hi = xb_lo + xbt; if (xb_hi > NXB) xb_hi = NXB;
        int nrows = (xb_hi - xb_lo) * 8;
        if (nrows > width - xb_lo * 8) nrows = width - xb_lo * 8;

        /* canvas rows this band covers: scratch row r <-> source column xb_lo*8 + r */
        long row_first, row_step;
        if (is90) { row_first = (long)dst_y + (long)xb_lo * 8;                row_step = 1;  }
        else      { row_first = (long)dst_y + (width - 1) - (long)xb_lo * 8;  row_step = -1; }
        long row_last = row_first + row_step * (nrows - 1);
        long rmin = row_first < row_last ? row_first : row_last;
        long rmax = row_first < row_last ? row_last  : row_first;
        if (rmax < 0 || rmin >= dst_height) continue;

        for (int gt = 0; gt < ngt; ++gt) {
            const int g_lo = gt * RB_TILE_G;
            int g_hi = g_lo + RB_TILE_G; if (g_hi > NG) g_hi = NG;

            long bit0 = (long)dst_x + 8L * g_lo;                  /* canvas bit column of tile start */
            long nbits = 8L * (g_hi - g_lo);
            if (nbits > rot_w - 8L * g_lo) nbits = rot_w - 8L * g_lo;
            if (bit0 + nbits <= 0 || bit0 >= dst_width) continue; /* tile fully off-canvas */

            /* composite window (clipped); identical for every sub-band of this tile */
            long x0 = bit0, nb = nbits, soff = 0;
            if (x0 < 0) { soff = -x0; nb += x0; x0 = 0; }
            if (x0 + nb > dst_width) nb = dst_width - x0;
            if (nb <= 0) continue;

            /* The BAND (xb_lo..xb_hi, up to RB_TILE_XB_MAX bytes) only fixes the loop order, so that the
             * source rows / pages of this row-tile are re-used by all its sub-bands while still hot in
             * the TLB. The scratch tile stays 8 bytes wide (64 rows x RB_SCR_STRIDE = 2.5 KB, L1). */
            for (int sb_lo = xb_lo; sb_lo < xb_hi; sb_lo += 8) {
                const int sb_hi = (sb_lo + 8 < xb_hi) ? sb_lo + 8 : xb_hi;
                int nrows_s = (sb_hi - sb_lo) * 8;
                if (nrows_s > width - sb_lo * 8) nrows_s = width - sb_lo * 8;

                long rf, rstep;
                if (is90) { rf = (long)dst_y + (long)sb_lo * 8;               rstep = 1;  }
                else      { rf = (long)dst_y + (width - 1) - (long)sb_lo * 8; rstep = -1; }
                {
                    long rl = rf + rstep * (nrows_s - 1);
                    long mn = rf < rl ? rf : rl, mx = rf < rl ? rl : rf;
                    if (mx < 0 || mn >= dst_height) continue;
                }

                memset(scr, 0, (size_t)nrows_s * RB_SCR_STRIDE);
                int any = 0;
                int g_done = g_lo;
                int simd_done = 0;
#if BB_ROT_SIMD
                if (sb_hi - sb_lo == 8 && (long)sb_hi * 8 <= width) {
                    const int gend  = g_hi < nfull ? g_hi : nfull;
                    int gcur = g_lo;
#if defined(__AVX2__)
                    for (; gcur + 4 <= gend; gcur += 4) {          /* 32 source rows per step */
                        const int yA = is90 ? part + 8 * (nfull - 4 - gcur) : 8 * gcur;
#if ROT_PF_UNITS > 0
                        const int gp = gcur + 4 * ROT_PF_UNITS;
                        if (gp + 4 <= gend) {
                            const int yp = is90 ? part + 8 * (nfull - 4 - gp) : 8 * gp;
                            rot_prefetch_rows(src + sb_lo + (size_t)yp * rb, rb, 32);
                        }
#endif
                        rot_unit32x8(src + sb_lo + (size_t)yA * rb, rb, is90,
                                     scr + (gcur - g_lo), &any);
                    }
#endif
                    for (; gcur + 2 <= gend; gcur += 2) {          /* 16 source rows */
                        const int yA = is90 ? part + 8 * (nfull - 2 - gcur) : 8 * gcur;
#if ROT_PF_UNITS > 0 && !defined(__AVX2__)
                        const int gp = gcur + 2 * ROT_PF_UNITS;
                        if (gp + 2 <= gend) {
                            const int yp = is90 ? part + 8 * (nfull - 2 - gp) : 8 * gp;
                            rot_prefetch_rows(src + sb_lo + (size_t)yp * rb, rb, 16);
                        }
#endif
                        rot_unit16x8(src + sb_lo + (size_t)yA * rb, rb, is90,
                                     scr + (gcur - g_lo), &any);
                    }
                    if (gcur > g_lo) { g_done = gcur; simd_done = 1; }
                }
#endif
                for (int xb = sb_lo; xb < sb_hi; ++xb) {
                    const int g_start = simd_done ? g_done : g_lo;
                    const int cols = (width - xb * 8 > 8) ? 8 : width - xb * 8;
                    uint8_t *pcol = scr + (size_t)(xb - sb_lo) * 8 * RB_SCR_STRIDE;
                    const uint8_t *scol = src + xb;

                    for (int g = g_start; g < g_hi; ++g) {
                        int y, rows;
                        if (is90) {
                            if (g < nfull) { y = part + 8 * (nfull - 1 - g); rows = 8; }
                            else           { y = 0; rows = part; }
                        } else {
                            y = 8 * g;
                            rows = height - y; if (rows > 8) rows = 8;
                        }

                        const uint8_t *sp = scol + (size_t)y * rb;
                        uint64_t v = 0;
                        if (rows == 8) {
                            v =  (uint64_t)sp[0]            | ((uint64_t)sp[rb]     << 8)  |
                                ((uint64_t)sp[2 * rb] << 16) | ((uint64_t)sp[3 * rb] << 24) |
                                ((uint64_t)sp[4 * rb] << 32) | ((uint64_t)sp[5 * rb] << 40) |
                                ((uint64_t)sp[6 * rb] << 48) | ((uint64_t)sp[7 * rb] << 56);
                        } else {
                            for (int k = 0; k < rows; ++k)
                                v |= (uint64_t)sp[(size_t)k * rb] << (8 * k);
                        }
                        if (!v) continue;
                        any = 1;

                        uint64_t t;
                        t = (v ^ (v >> 7))  & UINT64_C(0x00aa00aa00aa00aa);  v ^= t ^ (t << 7);
                        t = (v ^ (v >> 14)) & UINT64_C(0x0000cccc0000cccc);  v ^= t ^ (t << 14);
                        t = (v ^ (v >> 28)) & UINT64_C(0x00000000f0f0f0f0);  v ^= t ^ (t << 28);

                        uint8_t *p = pcol + (g - g_lo);
                        if (is90) {
                            const int sh = 8 - rows;
                            for (int c = 0; c < cols; ++c)
                                p[(size_t)c * RB_SCR_STRIDE] = (uint8_t)((uint8_t)(v >> (8 * (7 - c))) << sh);
                        } else {
                            for (int c = 0; c < cols; ++c)
                                p[(size_t)c * RB_SCR_STRIDE] = BITREV[(uint8_t)(v >> (8 * (7 - c)))];
                        }
                    }
                }
                if (!any) continue;

                for (int r = 0; r < nrows_s; ++r) {
                    long cy = rf + rstep * r;
                    if (cy < 0 || cy >= dst_height) continue;
                    copy_bits(scr + (size_t)r * RB_SCR_STRIDE, soff,
                              dst + (size_t)cy * drb, x0, nb, 1);
                }
            }
        }
    }
}

static void rotate_blit_90 (const uint8_t *s, int w, int h, uint8_t *d, int dw, int dh, int x, int y) { rotate_blit_impl(s, w, h, d, dw, dh, x, y, 1); }
static void rotate_blit_270(const uint8_t *s, int w, int h, uint8_t *d, int dw, int dh, int x, int y) { rotate_blit_impl(s, w, h, d, dw, dh, x, y, 0); }

/* ===== bb_blit_or_rotate for 180: per-row bit reversal + clipped OR =====
 * A per-set-bit scatter was ~185 MB/s on dense halftone, 17x slower than an unrotated blit.
 * A 180 rotation is just "rows in reverse order, each row
 * bit-reversed", so each source row is reversed into a small scratch row and OR-ed
 * into its canvas row with
 * copy_bits. Rows own disjoint canvas rows -> parallel without atomics; blank source rows
 * are skipped. */
static void bb_reverse_rect_row(const uint8_t *srow, int left, int rw,
                                uint8_t *out, size_t rect_rb);

/* Keep common rows in bounded TLS without a heap allocation that outlives the thread. */
static BB_TLS uint8_t bb_reverse_scratch[16384];

static uint8_t *bb_reverse_scratch_get(size_t row_bytes) {
    size_t bytes = row_bytes + 1;
    uint8_t *row = bytes <= sizeof(bb_reverse_scratch) ? bb_reverse_scratch : (uint8_t *)malloc(bytes);
    if (row) row[row_bytes] = 0;
    return row;
}

static void rotate_blit_180(const uint8_t *src, int width, int height,
                            uint8_t *dst, int dst_width, int dst_height,
                            int dst_x, int dst_y) {
    const size_t rb  = (size_t)bb_row_bytes(width);
    const size_t drb = (size_t)bb_row_bytes(dst_width);

    int64_t x0 = dst_x, nb = width, soff = 0;
    if (x0 < 0) { soff = -x0; nb += x0; x0 = 0; }
    if (x0 + nb > dst_width) nb = dst_width - x0;
    if (nb <= 0) return;

#ifdef _OPENMP
    #pragma omp parallel if((size_t)width * (size_t)height > ((size_t)1 << 20) && omp_get_max_threads() > 1)
#endif
    {
        uint8_t *tmp = bb_reverse_scratch_get(rb);

#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (int y = 0; y < height; ++y) {
            if (!tmp) continue;

            int64_t cy = (int64_t)dst_y + (height - 1 - y);
            if (cy < 0 || cy >= dst_height) continue;

            const uint8_t *srow = src + (size_t)y * rb;

            /* blank source row: nothing to OR */
            size_t i = 0; int any = 0;
            for (; i + 8 <= rb; i += 8) {
                uint64_t w; memcpy(&w, srow + i, 8);
                if (w) { any = 1; break; }
            }
            for (; !any && i < rb; i++) if (srow[i]) any = 1;
            if (!any) continue;

            bb_reverse_rect_row(srow, 0, width, tmp, rb);
            copy_bits(tmp, soff, dst + (size_t)cy * drb, x0, nb, 1);
        }
        if (rb >= sizeof(bb_reverse_scratch)) free(tmp);
    }
}

void bb_blit_or_rotate(uint8_t *dst, int dst_width, int dst_height,
                        const uint8_t *src, int src_width, int src_height,
                        int dst_x, int dst_y, int angle_cw) {
    angle_cw = ((angle_cw % 360) + 360) % 360;
    if (angle_cw == 0) {
        bb_blit_or(dst, dst_width, dst_height, src, src_width, src_height, dst_x, dst_y);
        return;
    }
    /* 90/180/270 use clipped bit-level paths: quarter-turns use tiled
     * transposes, while 180 reverses each source row into a small scratch
     * buffer. No full-size rotated image is allocated. */
    if (src_width > 0 && src_height > 0 && angle_cw == 180) {
        rotate_blit_180(src, src_width, src_height, dst, dst_width, dst_height, dst_x, dst_y);
        return;
    }
    if (src_width > 0 && src_height > 0 && (angle_cw == 90 || angle_cw == 270)) {
        if (angle_cw == 90)
            rotate_blit_90(src, src_width, src_height, dst, dst_width, dst_height, dst_x, dst_y);
        else
            rotate_blit_270(src, src_width, src_height, dst, dst_width, dst_height, dst_x, dst_y);
    }
}

/* ---- bb_blit_or_rect: crop + (0/180) rotate + clipped OR in one pass ----
 * Combines these operations without a crop allocation, managed copy, or
 * rotated temporary.
 * Rect semantics match bb_crop (clamped to src, right/bottom exclusive);
 * the (clamped) rect's top-left lands at (dst_x, dst_y). src carries the
 * usual guard byte. 90/270 are not supported here (no-op). */
static int bb_bytes_any(const uint8_t *p, size_t n) {
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
#if defined(__AVX2__)
        __m256i v = _mm256_loadu_si256((const __m256i *)(p + i));
        if (!_mm256_testz_si256(v, v)) return 1;
#else
        uint64_t a, b, c, d;
        memcpy(&a, p + i, 8);
        memcpy(&b, p + i + 8, 8);
        memcpy(&c, p + i + 16, 8);
        memcpy(&d, p + i + 24, 8);
        if (a | b | c | d) return 1;
#endif
    }
    for (; i + 8 <= n; i += 8) { uint64_t w; memcpy(&w, p + i, 8); if (w) return 1; }
    for (; i < n; i++) if (p[i]) return 1;
    return 0;
}

/* Reverses all 64 bits of v (bit 63 <-> bit 0). */
static inline uint64_t bb_rev64(uint64_t v) {
    v = BB_BSWAP64(v);
    v = ((v >> 1) & 0x5555555555555555ull) | ((v & 0x5555555555555555ull) << 1);
    v = ((v >> 2) & 0x3333333333333333ull) | ((v & 0x3333333333333333ull) << 2);
    v = ((v >> 4) & 0x0F0F0F0F0F0F0F0Full) | ((v & 0x0F0F0F0F0F0F0F0Full) << 4);
    return v;
}

/* Writes into out[0 .. rect_rb) the bit-reversed copy of source bits
 * [left, left+rw): out bit j == src bit (left+rw-1-j). Reads the source
 * row directly at any bit alignment (no extraction copy).
 *
 * Byte k of the result is BITREV of the 8-bit window starting at source bit
 * s_k = left+rw-8k-8. Eight consecutive result bytes are therefore the full
 * 64-bit reversal of the 64 source bits starting at s_{k+7}, fetched with one
 * bb_src64. Only the LAST result byte can hold a window reaching left of the
 * rect (s < left); those bits land in the pad bits (columns >= rw) of out,
 * which callers never copy (copy_bits is always given an exact bit count).
 * Every byte read lies inside the row: windows end at bit left+rw-1. */
static void bb_reverse_rect_row(const uint8_t *srow, int left, int rw,
                                uint8_t *out, size_t rect_rb) {
    const long end = (long)left + rw;           /* one past the last source bit */
    size_t k = 0;

#if defined(__SSSE3__) || (defined(_MSC_VER) && defined(__AVX2__))
    const __m128i nibble_reverse = _mm_setr_epi8(0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15);
    const __m128i mask = _mm_set1_epi8(15);
    const __m128i reverse_bytes = _mm_setr_epi8(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
    const unsigned sh = (unsigned)end & 7u;
    const __m128i left_shift = _mm_cvtsi32_si128(sh);
    const __m128i right_shift = _mm_cvtsi32_si128(8 - sh);
    const __m128i top_bits = _mm_set1_epi8((char)(0xffu << sh));
    for (; k + 16 <= rect_rb; k += 16) {
        long s = end - 8L * (long)(k + 16);
        if (s < 0) break;
        const uint8_t *p = srow + (s >> 3);
        __m128i v = _mm_loadu_si128((const __m128i *)p);
        if (sh) {
            /* Mask out bits crossing byte boundaries in the 16-bit shifts. */
            __m128i next = _mm_loadu_si128((const __m128i *)(p + 1));
            v = _mm_or_si128(_mm_and_si128(_mm_sll_epi16(v, left_shift), top_bits),
                              _mm_andnot_si128(top_bits, _mm_srl_epi16(next, right_shift)));
        }
        __m128i lo = _mm_shuffle_epi8(nibble_reverse, _mm_and_si128(v, mask));
        __m128i hi = _mm_shuffle_epi8(nibble_reverse, _mm_and_si128(_mm_srli_epi16(v, 4), mask));
        v = _mm_or_si128(_mm_slli_epi16(lo, 4), hi);
        _mm_storeu_si128((__m128i *)(out + k), _mm_shuffle_epi8(v, reverse_bytes));
    }
#endif

    for (; k + 8 <= rect_rb; k += 8) {
        long s = end - 8L * (long)(k + 7) - 8L; /* start of the lowest window */
        if (s < 0) break;
        bb_store_be64(out + k, bb_rev64(bb_src64(srow, s)), 0);
    }
    for (; k < rect_rb; k++) {
        long s = end - 8L * (long)k - 8L;
        uint8_t w = (s >= 0) ? bb_src8(srow, s)
                             : (uint8_t)(srow[0] >> (unsigned)(-s));   /* -s in 1..7 */
        out[k] = BITREV[w];
    }
}

void bb_blit_or_rect(uint8_t *dst, int dst_width, int dst_height,
                     const uint8_t *src, int src_width, int src_height,
                     int left, int top, int right, int bottom,
                     int dst_x, int dst_y, int angle_cw) {
    if (!dst || !src || src_width <= 0 || src_height <= 0 ||
        dst_width <= 0 || dst_height <= 0) return;
    angle_cw = ((angle_cw % 360) + 360) % 360;
    if (angle_cw != 0 && angle_cw != 180) return;

    if (left < 0) left = 0;
    if (top < 0) top = 0;
    if (right > src_width) right = src_width;
    if (bottom > src_height) bottom = src_height;
    if (right <= left || bottom <= top) return;
    const int rw = right - left, rh = bottom - top;

    /* horizontal clip against dst; soff = bits skipped at the rect's start */
    int64_t x0 = dst_x, nb = rw, soff = 0;
    if (x0 < 0) { soff = -x0; nb += x0; x0 = 0; }
    if (x0 + nb > dst_width) nb = dst_width - x0;
    if (nb <= 0) return;

    const size_t src_rb  = (size_t)bb_row_bytes(src_width);
    const size_t dst_rb  = (size_t)bb_row_bytes(dst_width);
    const size_t rect_rb = (size_t)bb_row_bytes(rw);
    const int rev = (angle_cw == 180);

#ifdef _OPENMP
    #pragma omp parallel if((size_t)rw * (size_t)rh > ((size_t)1 << 20) && omp_get_max_threads() > 1)
#endif
    {
        uint8_t *t2 = rev ? bb_reverse_scratch_get(rect_rb) : NULL;
        const size_t b_first = (size_t)(left >> 3);
        const size_t b_last  = (size_t)((right - 1) >> 3);
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (int y = 0; y < rh; y++) {
            int64_t cy = (int64_t)dst_y + y;
            if (cy < 0 || cy >= dst_height) continue;
            uint8_t *drow = dst + (size_t)cy * dst_rb;

            if (!rev) {
                copy_bits(src + (size_t)(top + y) * src_rb, left + soff,
                          drow, x0, nb, 1);
            } else {
                if (!t2) continue;
                const uint8_t *srow = src + (size_t)(top + rh - 1 - y) * src_rb;
                /* cheap blank-row skip (whole bytes: edge bits may give a false
                 * "non-blank", never a false "blank") */
                if (!bb_bytes_any(srow + b_first, b_last - b_first + 1)) continue;
                bb_reverse_rect_row(srow, left, rw, t2, rect_rb);
                copy_bits(t2, soff, drow, x0, nb, 1);
            }
        }
        if (rect_rb >= sizeof(bb_reverse_scratch)) free(t2);
    }
}

/* ---- bb_invert: 64-bit word-wise ---- */

void bb_invert(uint8_t *buf, int width, int height) {
    int rb = bb_row_bytes(width);
    if (rb <= 0 || height <= 0) return;

    int pad_bits = rb * 8 - width;
    uint8_t pad_mask = (pad_bits > 0 && pad_bits < 8)
                       ? (uint8_t)(0xFF << pad_bits)
                       : 0xFF;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) \
        if((size_t)rb * (size_t)height > (1u << 20))
#endif
    for (int y = 0; y < height; y++) {
        uint8_t *row = buf + (size_t)y * rb;

        int i = 0;

        for (; i + 8 <= rb; i += 8) {
            uint64_t w;
            memcpy(&w, row + i, 8);
            w = ~w;
            memcpy(row + i, &w, 8);
        }

        for (; i < rb; i++)
            row[i] = (uint8_t)~row[i];

        if (pad_bits > 0)
            row[rb - 1] &= pad_mask;
    }
}

void bb_clear_pad_bits(uint8_t *buf, int width, int height) {
    int rb = bb_row_bytes(width);
    int pad_bits = rb * 8 - width;
    if (pad_bits <= 0 || rb <= 0) return;
    uint8_t mask = (uint8_t)(0xFF << pad_bits);
    for (int y = 0; y < height; y++) {
        buf[(size_t)y * rb + rb - 1] &= mask;
    }
}

/* MSVC's intrinsics emit POPCNT even when the target does not require it. */
#if defined(_MSC_VER) && (defined(__AVX2__) || defined(BB_ASSUME_POPCNT))
#  define BB_MSVC_POPCNT 1
#endif

#ifndef BB_POPCOUNT32
#  if defined(__GNUC__) || defined(__clang__)
#    define BB_POPCOUNT32(x) __builtin_popcount((unsigned)(x))
#  elif defined(BB_MSVC_POPCNT) && (defined(_M_X64) || defined(_M_IX86))
#    define BB_POPCOUNT32(x) ((int)__popcnt((unsigned)(x)))
#  else
     static inline int bb_popcount32(uint32_t x) {
         x = x - ((x >> 1) & 0x55555555u);
         x = (x & 0x33333333u) + ((x >> 2) & 0x33333333u);
         return (int)((((x + (x >> 4)) & 0x0F0F0F0Fu) * 0x01010101u) >> 24);
     }
#    define BB_POPCOUNT32(x) bb_popcount32(x)
#  endif
#endif

#ifndef BB_POPCOUNT64
#  if defined(__GNUC__) || defined(__clang__)
#    define BB_POPCOUNT64(x) __builtin_popcountll((unsigned long long)(x))
#  elif defined(BB_MSVC_POPCNT) && defined(_M_X64)
#    define BB_POPCOUNT64(x) ((int)__popcnt64((uint64_t)(x)))
#  else
     static inline int bb_popcount64(uint64_t x) {
         uint32_t lo = (uint32_t)(x & 0xFFFFFFFFu);
         uint32_t hi = (uint32_t)(x >> 32);
         return BB_POPCOUNT32(lo) + BB_POPCOUNT32(hi);
     }
#    define BB_POPCOUNT64(x) bb_popcount64((uint64_t)(x))
#  endif
#endif

/* ---- bb_count_span_rows: popcount of rows ylo..yhi over byte span [b1, b2]
 * The span, its edge masks and its word mask are precomputed by the caller
 * (per output column for 0/180, per output row for 90/270).
 *
 * span < 8 bytes: one length-clamped word load per source row. The load
 * never leaves the row (b1 <= b2 <= src_rb-1 => n >= 1 and n <= src_rb-b1),
 * and the zero-filled tail of the word lines up with the zeroed tail of
 * the word mask, so no separate row-bound check is needed. Mask and data
 * are assembled through the same byte layout, so it is endian independent.
 * Identical bit counts to byte-wise counting. */
static inline uint32_t bb_count_span_rows(const uint8_t *packed, int src_rb,
                                          int ylo, int yhi,
                                          int b1, int b2,
                                          uint32_t lo_mask, uint32_t hi_mask,
                                          uint64_t word_mask)
{
    uint32_t sum = 0;
    const uint8_t *row = packed + (size_t)ylo * src_rb;

    if (b2 - b1 < 8) {
        /* Narrow span. The mask word_mask already zeroes every byte
         * outside [b1..b2], so reading exactly 8 bytes and masking gives
         * the same result as reading only the span -- and lets the
         * compiler emit a single 8-byte load instead of a variable-length
         * memcpy. The fallback branch handles the last few b1 positions
         * of a row, where 8 bytes would read past src_rb. */
        if (b1 + 8 <= src_rb) {
            for (int y = ylo; y <= yhi; y++, row += src_rb) {
                uint64_t bits;
                memcpy(&bits, row + b1, 8);
                sum += BB_POPCOUNT64(bits & word_mask);
            }
        } else {
            for (int y = ylo; y <= yhi; y++, row += src_rb) {
                uint64_t bits = 0;
                size_t n = (size_t)(src_rb - b1);
                memcpy(&bits, row + b1, n);
                sum += BB_POPCOUNT64(bits & word_mask);
            }
        }
    } else {
        /* Leftover bytes [b_tail, b2) are counted with ONE masked 8-byte
         * load instead of up to 7 separate byte popcounts. The window
         * [b2-7, b2] lies inside the row: b2-b1 >= 8 => b2-7 >= b1+1 >= 1.
         * The mask is assembled through a byte array, so it stays endian
         * independent like the narrow-span path. POPCNT is 1/cycle on
         * recent x86, so removing popcounts removes cycles directly. */
        int b_tail = b1 + 1;
        while (b_tail + 8 <= b2) b_tail += 8;
        unsigned k = (unsigned)(b2 - b_tail);        /* 0..7 leftover bytes */
        uint64_t tmask = 0;
        if (k) {
            uint8_t mb[8] = {0};
            for (unsigned j = 7 - k; j < 7; j++) mb[j] = 0xFF;
            memcpy(&tmask, mb, 8);
        }
        for (int y = ylo; y <= yhi; y++, row += src_rb) {
            sum += BB_POPCOUNT32((unsigned)(row[b1] & lo_mask));
            for (int b = b1 + 1; b + 8 <= b2; b += 8) {
                uint64_t w;
                memcpy(&w, row + b, 8);
                sum += BB_POPCOUNT64(w);
            }
            if (k) {
                uint64_t w;
                memcpy(&w, row + b2 - 7, 8);
                sum += BB_POPCOUNT64(w & tmask);
            }
            sum += BB_POPCOUNT32((unsigned)(row[b2] & hi_mask));
        }
    }
    return sum;
}
/* ================================================================ */
/* NN-mode bit-to-gray lookup table (avoids shift+mask per pixel)   */
/* ================================================================ */

/* expand_bit_lut[byte_val][bit_pos] = 0 if bit is set (black), 255 otherwise */
static const uint8_t bb_expand_bit_lut[256][8] = {
    /* Generated: for each byte value, for each bit position 0..7 (MSB-first),
     * output 0 if bit==1, 255 if bit==0. */
#define E(b) ((b) ? 0 : 255)
#define ROW(v) { \
    E((v)>>7 & 1), E((v)>>6 & 1), E((v)>>5 & 1), E((v)>>4 & 1), \
    E((v)>>3 & 1), E((v)>>2 & 1), E((v)>>1 & 1), E((v)    & 1)  }
    ROW(0x00), ROW(0x01), ROW(0x02), ROW(0x03), ROW(0x04), ROW(0x05), ROW(0x06), ROW(0x07),
    ROW(0x08), ROW(0x09), ROW(0x0A), ROW(0x0B), ROW(0x0C), ROW(0x0D), ROW(0x0E), ROW(0x0F),
    ROW(0x10), ROW(0x11), ROW(0x12), ROW(0x13), ROW(0x14), ROW(0x15), ROW(0x16), ROW(0x17),
    ROW(0x18), ROW(0x19), ROW(0x1A), ROW(0x1B), ROW(0x1C), ROW(0x1D), ROW(0x1E), ROW(0x1F),
    ROW(0x20), ROW(0x21), ROW(0x22), ROW(0x23), ROW(0x24), ROW(0x25), ROW(0x26), ROW(0x27),
    ROW(0x28), ROW(0x29), ROW(0x2A), ROW(0x2B), ROW(0x2C), ROW(0x2D), ROW(0x2E), ROW(0x2F),
    ROW(0x30), ROW(0x31), ROW(0x32), ROW(0x33), ROW(0x34), ROW(0x35), ROW(0x36), ROW(0x37),
    ROW(0x38), ROW(0x39), ROW(0x3A), ROW(0x3B), ROW(0x3C), ROW(0x3D), ROW(0x3E), ROW(0x3F),
    ROW(0x40), ROW(0x41), ROW(0x42), ROW(0x43), ROW(0x44), ROW(0x45), ROW(0x46), ROW(0x47),
    ROW(0x48), ROW(0x49), ROW(0x4A), ROW(0x4B), ROW(0x4C), ROW(0x4D), ROW(0x4E), ROW(0x4F),
    ROW(0x50), ROW(0x51), ROW(0x52), ROW(0x53), ROW(0x54), ROW(0x55), ROW(0x56), ROW(0x57),
    ROW(0x58), ROW(0x59), ROW(0x5A), ROW(0x5B), ROW(0x5C), ROW(0x5D), ROW(0x5E), ROW(0x5F),
    ROW(0x60), ROW(0x61), ROW(0x62), ROW(0x63), ROW(0x64), ROW(0x65), ROW(0x66), ROW(0x67),
    ROW(0x68), ROW(0x69), ROW(0x6A), ROW(0x6B), ROW(0x6C), ROW(0x6D), ROW(0x6E), ROW(0x6F),
    ROW(0x70), ROW(0x71), ROW(0x72), ROW(0x73), ROW(0x74), ROW(0x75), ROW(0x76), ROW(0x77),
    ROW(0x78), ROW(0x79), ROW(0x7A), ROW(0x7B), ROW(0x7C), ROW(0x7D), ROW(0x7E), ROW(0x7F),
    ROW(0x80), ROW(0x81), ROW(0x82), ROW(0x83), ROW(0x84), ROW(0x85), ROW(0x86), ROW(0x87),
    ROW(0x88), ROW(0x89), ROW(0x8A), ROW(0x8B), ROW(0x8C), ROW(0x8D), ROW(0x8E), ROW(0x8F),
    ROW(0x90), ROW(0x91), ROW(0x92), ROW(0x93), ROW(0x94), ROW(0x95), ROW(0x96), ROW(0x97),
    ROW(0x98), ROW(0x99), ROW(0x9A), ROW(0x9B), ROW(0x9C), ROW(0x9D), ROW(0x9E), ROW(0x9F),
    ROW(0xA0), ROW(0xA1), ROW(0xA2), ROW(0xA3), ROW(0xA4), ROW(0xA5), ROW(0xA6), ROW(0xA7),
    ROW(0xA8), ROW(0xA9), ROW(0xAA), ROW(0xAB), ROW(0xAC), ROW(0xAD), ROW(0xAE), ROW(0xAF),
    ROW(0xB0), ROW(0xB1), ROW(0xB2), ROW(0xB3), ROW(0xB4), ROW(0xB5), ROW(0xB6), ROW(0xB7),
    ROW(0xB8), ROW(0xB9), ROW(0xBA), ROW(0xBB), ROW(0xBC), ROW(0xBD), ROW(0xBE), ROW(0xBF),
    ROW(0xC0), ROW(0xC1), ROW(0xC2), ROW(0xC3), ROW(0xC4), ROW(0xC5), ROW(0xC6), ROW(0xC7),
    ROW(0xC8), ROW(0xC9), ROW(0xCA), ROW(0xCB), ROW(0xCC), ROW(0xCD), ROW(0xCE), ROW(0xCF),
    ROW(0xD0), ROW(0xD1), ROW(0xD2), ROW(0xD3), ROW(0xD4), ROW(0xD5), ROW(0xD6), ROW(0xD7),
    ROW(0xD8), ROW(0xD9), ROW(0xDA), ROW(0xDB), ROW(0xDC), ROW(0xDD), ROW(0xDE), ROW(0xDF),
    ROW(0xE0), ROW(0xE1), ROW(0xE2), ROW(0xE3), ROW(0xE4), ROW(0xE5), ROW(0xE6), ROW(0xE7),
    ROW(0xE8), ROW(0xE9), ROW(0xEA), ROW(0xEB), ROW(0xEC), ROW(0xED), ROW(0xEE), ROW(0xEF),
    ROW(0xF0), ROW(0xF1), ROW(0xF2), ROW(0xF3), ROW(0xF4), ROW(0xF5), ROW(0xF6), ROW(0xF7),
    ROW(0xF8), ROW(0xF9), ROW(0xFA), ROW(0xFB), ROW(0xFC), ROW(0xFD), ROW(0xFE), ROW(0xFF)
#undef ROW
#undef E
};

/* First / last byte index in [b0, b1] holding any ink in `row`, with the sub-rectangle's
 * edge masks applied to the end bytes; -1 if none. Used by the area path to skip blank
 * rows and blank column ranges (most of a scanned page). */
static int bb_row_first_ink(const uint8_t *row, int b0, int b1, uint8_t m0, uint8_t m1) {
    if (b0 == b1) return (row[b0] & m0 & m1) ? b0 : -1;
    if (row[b0] & m0) return b0;
    int b = b0 + 1;
    while (b + 8 <= b1) {
        uint64_t w; memcpy(&w, row + b, 8);
        if (w) {
#if (defined(__GNUC__) || defined(__clang__)) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
            return b + (__builtin_ctzll(w) >> 3);
#elif defined(_MSC_VER) && defined(_M_X64)
            unsigned long bit;
            _BitScanForward64(&bit, w);
            return b + (int)(bit >> 3);
#else
            while (!row[b]) b++;
            return b;
#endif
        }
        b += 8;
    }
    for (; b < b1; b++) if (row[b]) return b;
    return (row[b1] & m1) ? b1 : -1;
}

static int bb_row_last_ink(const uint8_t *row, int b0, int b1, uint8_t m0, uint8_t m1) {
    if (b0 == b1) return (row[b0] & m0 & m1) ? b0 : -1;
    if (row[b1] & m1) return b1;
    int b = b1 - 1;
    while (b - 7 > b0) {
        uint64_t w; memcpy(&w, row + b - 7, 8);
        if (w) {
#if (defined(__GNUC__) || defined(__clang__)) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
            return b - (__builtin_clzll(w) >> 3);
#elif defined(_MSC_VER) && defined(_M_X64)
            unsigned long bit;
            _BitScanReverse64(&bit, w);
            return b - 7 + (int)(bit >> 3);
#else
            while (!row[b]) b--;
            return b;
#endif
        }
        b -= 8;
    }
    for (; b > b0; b--) if (row[b]) return b;
    return (row[b0] & m0) ? b0 : -1;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
static void bb_nn_mark_blank_rows(const uint8_t *packed, int src_rb, int sx, int sw,
                                  int *ty_tab, int out_h) {
    const int first_byte = sx >> 3, last_byte = (sx + sw - 1) >> 3;
    const uint8_t first_mask = (uint8_t)(0xFFu >> (sx & 7));
    const uint8_t last_mask = (uint8_t)(0xFFu << (7 - ((sx + sw - 1) & 7)));

    /* Sample before committing to a full scan so dense pages keep the hot path. */
    const int step = out_h / 8;
    int found_blank = 0;
    for (int ty = step / 2; ty < out_h; ty += step) {
        int rc = ty_tab[ty];
        if (rc >= 0 && bb_row_first_ink(packed + (size_t)rc * src_rb,
                                        first_byte, last_byte, first_mask, last_mask) < 0) {
            found_blank = 1;
            break;
        }
    }
    if (!found_blank) return;

    int prev_rc = -2, blank = 0;
    for (int ty = 0; ty < out_h; ty++) {
        int rc = ty_tab[ty];
        if (rc != prev_rc) {
            prev_rc = rc;
            blank = rc >= 0 && bb_row_first_ink(packed + (size_t)rc * src_rb,
                                                first_byte, last_byte, first_mask, last_mask) < 0;
        }
        if (blank) ty_tab[ty] = -1;
    }
}


/* ---- NN expand at 90/270: blocked over output rows ----
 *
 * With xy_swap an output row is one SOURCE COLUMN, and every output pixel of it comes from a different
 * source row (stride src_rb, typically 1-4 KB: a cache line, often a page, per pixel). The row-at-a-time
 * loop therefore touches out_w lines for EVERY output row, and 8 consecutive output rows re-fetch the
 * same lines (L1 set conflicts at power-of-two strides, DTLB misses on top). Here up to NNS_B output rows
 * are produced together, one pixel column at a time: a source row is fetched once per block and the bits
 * for all rows of the block come from the same <= 8 bytes (consecutive output rows read adjacent source
 * columns), so line and page traffic drops by ~NNS_B.
 *
 * Output is bit-identical to the row-wise code. Rows that repeat the previous row's source column
 * (zoom-in) are copied instead of recomputed, rows with an invalid column are plain white.
 *
 * Gather: with BMI2 one pext pulls the block's bits out of a 64-bit window of the source row, giving a
 * <= 32-bit mask per pixel column (bit i = output row i of the block). Eight pixel columns of masks are
 * 8x8-bit-transposed into per-row bytes, which expand to 8 pixels at once through a table. Without BMI2 a
 * scalar per-pixel gather into a contiguous tile is used. */
#ifndef NNS_B
#define NNS_B 32                                    /* output rows per block */
#endif
#ifndef NNS_T
#define NNS_T 64                                    /* pixel columns per tile (multiple of 8) */
#endif
#define NNS_SPAN 56                                 /* max source-column span of a block: fits a 64-bit window */

#if defined(__BMI2__) && (defined(__GNUC__) || defined(__clang__))
#define NNS_PEXT 1
/* transposes an 8x8 bit matrix: byte r bit c of x -> byte c bit r of the result */
static inline uint64_t nns_transpose8(uint64_t x) {
    uint64_t t;
    t = (x ^ (x >> 7))  & UINT64_C(0x00AA00AA00AA00AA); x ^= t ^ (t << 7);
    t = (x ^ (x >> 14)) & UINT64_C(0x0000CCCC0000CCCC); x ^= t ^ (t << 14);
    t = (x ^ (x >> 28)) & UINT64_C(0x00000000F0F0F0F0); x ^= t ^ (t << 28);
    return x;
}
#else
#define NNS_PEXT 0
#endif

static void bb_nn_swap_blocked(const uint8_t *packed, int src_rb,
                               uint8_t *out, int out_stride, int out_w, int out_h,
                               int mode, const int *tx_tab, const int *ty_tab,
                               const uint8_t *blk, const uint8_t *wht) {
    const int bpp = (mode == 0) ? 1 : (mode == 1 ? 3 : 4);
    const size_t row_len = (size_t)out_w * (size_t)bpp;
    uint32_t blk4 = 0, wht4 = 0, wht3v = 0, dif3v = 0;
    if (mode == 2) { memcpy(&blk4, blk, 4); memcpy(&wht4, wht, 4); }
    if (mode == 1) {                         /* 3 colour bytes + 1 scratch byte */
        uint8_t b[4] = { blk[0], blk[1], blk[2], 0 }, w[4] = { wht[0], wht[1], wht[2], 0 };
        uint32_t bv, wv;
        memcpy(&bv, b, 4); memcpy(&wv, w, 4);
        wht3v = wv; dif3v = bv ^ wv;
    }
#if NNS_PEXT
    /* nibble -> up to 4 pixels, same trick as the 1:1 colour path */
    uint8_t color_lut[16][16];
    if (mode != 0) {
        for (int i = 0; i < 16; i++)
            for (int j = 0; j < 4; j++)
                memcpy(color_lut[i] + j * bpp, (i & (8 >> j)) ? blk : wht, (size_t)bpp);
    }
    const int fast_ok = src_rb >= 8;
#endif

    int ty = 0;
    while (ty < out_h) {
        uint8_t *rows[NNS_B];
        int      rcs[NNS_B];
        int      n = 0, rcmin = INT_MAX, rcmax = -1;
        const int ty0 = ty;

        /* ---- build a block: invalid rows are white right away, repeats wait for their source row ---- */
        while (ty < out_h && n < NNS_B) {
            uint8_t *dst = out + (size_t)ty * out_stride;
            const int rc = ty_tab[ty];
            if (rc < 0) {
                if (mode != 2) {
                    memset(dst, 255, row_len);
                } else {
                    for (int tx = 0; tx < out_w; tx++) memcpy(dst + (size_t)tx * 4, &wht4, 4);
                }
                ty++;
                continue;
            }
            if (ty > 0 && rc == ty_tab[ty - 1]) { ty++; continue; }   /* copied below */
            const int nmin = rc < rcmin ? rc : rcmin, nmax = rc > rcmax ? rc : rcmax;
            if (n > 0 && nmax - nmin > NNS_SPAN) break;               /* next block starts here */
            rcmin = nmin; rcmax = nmax;
            rows[n] = dst;
            rcs[n] = rc;
            n++;
            ty++;
        }
        const int ty1 = ty;

        if (n > 0) {
            int done = 0;
#if NNS_PEXT
            if (fast_ok) {
                /* 64-bit window [wbyte, wbyte + 8) of every source row; BE bit 63 = first column of it */
                int wbyte = rcmin >> 3;
                if (wbyte + 8 > src_rb) wbyte = src_rb - 8;
                const int wcol = wbyte * 8;
                /* pext returns bits in ascending bit order = DESCENDING source column: order the rows so */
                uint8_t *rp[NNS_B];
                uint64_t M = 0;
                const int inc = (n > 1 && rcs[n - 1] > rcs[0]);
                for (int k = 0; k < n; k++) {
                    M |= UINT64_C(1) << (63 - (rcs[k] - wcol));
                    rp[inc ? n - 1 - k : k] = rows[k];
                }
                uint8_t tile[NNS_B][NNS_T * 4];
                const int ngrp = (n + 7) >> 3;
                for (int tx0 = 0; tx0 < out_w; tx0 += NNS_T) {
                    const int cnt = (out_w - tx0 < NNS_T) ? out_w - tx0 : NNS_T;
                    for (int j0 = 0; j0 < cnt; j0 += 8) {
                        uint32_t m[8];
                        for (int t = 0; t < 8; t++) {
                            const int tx = tx0 + j0 + t;
                            uint32_t v = 0;
                            if (tx < out_w) {
                                const int tc = tx_tab[tx];
                                if (tc >= 0) {
                                    uint64_t w;
                                    memcpy(&w, packed + (size_t)tc * src_rb + wbyte, 8);
                                    v = (uint32_t)_pext_u64(BB_BSWAP64(w), M);
                                }
                            }
                            m[t] = v;
                        }
                        for (int g = 0; g < ngrp; g++) {
                            uint64_t x = 0;
                            for (int t = 0; t < 8; t++)
                                x |= (uint64_t)((m[t] >> (8 * g)) & 0xFFu) << (8 * (7 - t));
                            x = nns_transpose8(x);
                            const int jmax = (n - 8 * g < 8) ? n - 8 * g : 8;
                            for (int j = 0; j < jmax; j++) {
                                const unsigned b = (unsigned)(x >> (8 * j)) & 0xFFu;
                                uint8_t *d = &tile[8 * g + j][(size_t)j0 * (size_t)bpp];
                                if (mode == 0) {
                                    memcpy(d, bb_expand_bit_lut[b], 8);
                                } else if (mode == 1) {
                                    memcpy(d, color_lut[b >> 4], 12);
                                    memcpy(d + 12, color_lut[b & 15], 12);
                                } else {
                                    memcpy(d, color_lut[b >> 4], 16);
                                    memcpy(d + 16, color_lut[b & 15], 16);
                                }
                            }
                        }
                    }
                    const size_t off = (size_t)tx0 * (size_t)bpp, len = (size_t)cnt * (size_t)bpp;
                    for (int i = 0; i < n; i++) memcpy(rp[i] + off, tile[i], len);
                }
                done = 1;
            }
#endif
            if (!done) {
                /* scalar gather into a contiguous tile, then line-wise copy out: writing 1-4 bytes per row per
                 * pixel straight to the output would hit NNS_B different lines (a power-of-two out_stride maps
                 * them all to ONE L1 set) over and over */
                int      rbyte[NNS_B], rshift[NNS_B];
                uint8_t  tile[NNS_B][NNS_T * 4];
                for (int k = 0; k < n; k++) { rbyte[k] = rcs[k] >> 3; rshift[k] = 7 - (rcs[k] & 7); }
                for (int tx0 = 0; tx0 < out_w; tx0 += NNS_T) {
                    const int cnt = (out_w - tx0 < NNS_T) ? out_w - tx0 : NNS_T;
                    for (int j = 0; j < cnt; j++) {
                        const int tc = tx_tab[tx0 + j];
                        if (mode == 0) {
                            if (tc < 0) { for (int k = 0; k < n; k++) tile[k][j] = 255; continue; }
                            const uint8_t *p = packed + (size_t)tc * src_rb;
                            for (int k = 0; k < n; k++)
                                tile[k][j] = (uint8_t)(((p[rbyte[k]] >> rshift[k]) & 1u) - 1u);   /* ink -> 0 */
                        } else if (mode == 1) {
                            const size_t o = (size_t)j * 3;
                            if (tc < 0) { for (int k = 0; k < n; k++) memcpy(&tile[k][o], &wht3v, 4); continue; }
                            const uint8_t *p = packed + (size_t)tc * src_rb;
                            for (int k = 0; k < n; k++) {
                                /* the 4th byte is scratch, overwritten by the next pixel (the last
                                 * one still fits: NNS_T * 3 + 1 <= NNS_T * 4) */
                                const uint32_t mk = 0u - (uint32_t)((p[rbyte[k]] >> rshift[k]) & 1u);
                                const uint32_t v = wht3v ^ (mk & dif3v);
                                memcpy(&tile[k][o], &v, 4);
                            }
                        } else {
                            const size_t o = (size_t)j * 4;
                            if (tc < 0) { for (int k = 0; k < n; k++) memcpy(&tile[k][o], &wht4, 4); continue; }
                            const uint8_t *p = packed + (size_t)tc * src_rb;
                            for (int k = 0; k < n; k++) {
                                const uint32_t mk = 0u - (uint32_t)((p[rbyte[k]] >> rshift[k]) & 1u);
                                const uint32_t v = wht4 ^ (mk & (blk4 ^ wht4));
                                memcpy(&tile[k][o], &v, 4);
                            }
                        }
                    }
                    const size_t off = (size_t)tx0 * (size_t)bpp, len = (size_t)cnt * (size_t)bpp;
                    for (int k = 0; k < n; k++) memcpy(rows[k] + off, tile[k], len);
                }
            }
        }

        /* ---- repeated rows, in order (a repeat may follow a repeat) ---- */
        for (int y = ty0; y < ty1; y++) {
            const int rc = ty_tab[y];
            if (rc >= 0 && y > 0 && rc == ty_tab[y - 1])
                memcpy(out + (size_t)y * out_stride, out + (size_t)(y - 1) * out_stride, row_len);
        }
    }
}

void bb_expand_nn_transposed(const uint8_t *packed, int src_rb, uint8_t *out,
                             int out_w, int out_h, int out_stride, int mode,
                             const int *source_rows, const int *source_cols,
                             uint8_t blue, uint8_t green, uint8_t red) {
    const uint8_t ink[4] = { blue, green, red, 255 };
    const uint8_t paper[4] = { 255, 255, 255, 255 };
    const uint8_t clear[4] = { 0, 0, 0, 0 };
    bb_nn_swap_blocked(packed, src_rb, out, out_stride, out_w, out_h,
                       mode == 3 ? 2 : mode, source_rows, source_cols,
                       ink, mode == 2 ? clear : paper);
}

static BB_TLS uint8_t *tl_block = NULL;
static BB_TLS size_t tl_block_cap = 0;

static void bb_expand_region_core(const uint8_t *packed, int src_w, int src_h,
                                   int sx, int sy, int sw, int sh,
                                   uint8_t *out_base, size_t out_offset,
                                   int out_w, int out_h,
                                   int out_stride, int mode,
                                   const uint8_t *rgb_color, int angle_deg) {
    uint8_t *out = out_base + out_offset;
    if (!packed || !out) return;
    if (out_w <= 0 || out_h <= 0 || sw <= 0 || sh <= 0) return;
    if (src_w <= 0 || src_h <= 0) return;

    int src_rb = bb_row_bytes(src_w);
    if (sx < 0) sx = 0;
    if (sy < 0) sy = 0;
    if (sx >= src_w) sx = src_w - 1;
    if (sy >= src_h) sy = src_h - 1;
    if (sw > src_w - sx) sw = src_w - sx;
    if (sh > src_h - sy) sh = src_h - sy;
    if (sw <= 0 || sh <= 0) return;

    int angle = (angle_deg % 360 + 360) % 360;
    if (angle != 0 && angle != 90 && angle != 180 && angle != 270) angle = 0;

    uint8_t cr = rgb_color ? rgb_color[0] : 0;
    uint8_t cg = rgb_color ? rgb_color[1] : 0;
    uint8_t cb = rgb_color ? rgb_color[2] : 0;

    int map_sw = (angle == 90 || angle == 270) ? sh : sw;
    int map_sh = (angle == 90 || angle == 270) ? sw : sh;

    float display_scale_x = (float)out_w / map_sw;
    float display_scale_y = (float)out_h / map_sh;
    float display_scale = fmaxf(display_scale_x, display_scale_y);
    int use_nn = (display_scale >= 0.5f);

    uint8_t lut_r[256], lut_g[256], lut_b[256];
    /* Only the area-averaging path produces intermediate grays; NN output
     * is pure black/white and uses constant pixels below, so skip the
     * 768 divisions per call (this runs once per tile, thousands of times). */
    if (mode == 1 && display_scale < 0.5f) {
        for (int i = 0; i < 256; i++) {
            uint32_t inv = 255 - i;
            lut_r[i] = (uint8_t)((cr * inv + 255u * i) / 255);
            lut_g[i] = (uint8_t)((cg * inv + 255u * i) / 255);
            lut_b[i] = (uint8_t)((cb * inv + 255u * i) / 255);
        }
    }

    int xy_swap = (angle == 90 || angle == 270);

    /* ---- Precomputed per-axis mapping tables ----
     * The mapping is separable for every angle: one source coordinate
     * (NN) or source range (area mode) depends only on tx, the other
     * only on ty. For 0/180 the tx-driven axis is source X and the
     * ty-driven axis is source Y; for 90/270 the axes are exchanged.
     *
     * tx_mapdim / ty_mapdim are the extents of the source axes driven
     * by fx / fy, i.e. map_sw / map_sh: f is a map-space coordinate
     * spanning [0, map_sw), and the source axis it drives has exactly
     * that extent (map_sw already encodes the 90/270 exchange), so the
     * flip must mirror within it: tx_mapdim == tx_lim - tx_base.
     *
     * NN:   tx_tab[tx] / ty_tab[ty] hold the source coordinate along
     *       the driven axis, or -1 when it falls outside the sub-rect
     *       (pixel renders white).
     * Area: the tab pair holds the clamped [lo,hi] range; the pixel
     *       renders white when lo > hi. Clamping to the sub-rect is
     *       equivalent to two-stage clamping because the sub-rect is
     *       always inside the source. */
    int tx_base   = xy_swap ? sy : sx;
    int tx_flip   = (angle == 180 || angle == 270);
    int tx_mapdim = map_sw;                /* == tx_lim - tx_base */
    int tx_lo     = xy_swap ? sy : sx;
    int tx_lim    = tx_lo + (xy_swap ? sh : sw);

    int ty_base   = xy_swap ? sx : sy;
    int ty_flip   = (angle == 90 || angle == 180);
    int ty_mapdim = map_sh;                /* == ty_lim - ty_base */
    int ty_lo     = xy_swap ? sx : sy;
    int ty_lim    = ty_lo + (xy_swap ? sw : sh);

    /* Area mode: one source-X span per output coordinate that drives
     * source X (output column for 0/180, output row for 90/270). */
    int n_span = use_nn ? 0 : (xy_swap ? out_h : out_w);

    size_t span_bytes = (size_t)n_span * 24;
    size_t tab_bytes  = sizeof(int) * 2 * ((size_t)out_w + (size_t)out_h);
    size_t ink_bytes = use_nn ? 0 : sizeof(int) * 2 * ((size_t)sh + (xy_swap ? (size_t)out_w : 0));
    size_t block_bytes = span_bytes + tab_bytes + ink_bytes;
    /* Reusable per-thread table block: expand runs per tile thousands of
     * times; malloc/free of the mapping tables per call costs more than
     * filling them for small tiles. Grown on demand, never shrunk. */
    if (block_bytes > tl_block_cap) {
        uint8_t *new_block = (uint8_t *)realloc(tl_block, block_bytes);
        if (!new_block && ink_bytes) {
            block_bytes -= ink_bytes;
            ink_bytes = 0;
            if (block_bytes > tl_block_cap)
                new_block = (uint8_t *)realloc(tl_block, block_bytes);
        }
        if (new_block) {
            tl_block = new_block;
            tl_block_cap = block_bytes;
        } else if (block_bytes > tl_block_cap) {
            return;
        }
    }
    uint8_t *block = tl_block;

    uint64_t *sp_w  = (uint64_t *)block;                          /* word mask, span < 8 */
    uint32_t *sp_lo = (uint32_t *)(block + (size_t)n_span * 8);   /* edge mask, first byte */
    uint32_t *sp_hi = (uint32_t *)(block + (size_t)n_span * 12);  /* edge mask, last byte */
    int      *sp_b1 = (int *)(block + (size_t)n_span * 16);
    int      *sp_b2 = (int *)(block + (size_t)n_span * 20);
    int      *tabs  = (int *)(block + (size_t)n_span * 24);
    int *tx_tab  = tabs;
    int *tx_tab2 = tabs + out_w;
    int *ty_tab  = tabs + 2 * out_w;
    int *ty_tab2 = tabs + 2 * out_w + out_h;

    if (use_nn) {
        for (int t = 0; t < out_w; t++) {
            int f = (int)floorf((t + 0.5f) / display_scale_x - 0.5f);
            if (f < 0) f = 0;                                  /* NEW: clamp phase */
            if (f >= tx_mapdim) f = tx_mapdim - 1;             /* NEW: clamp phase */
            int c = tx_flip ? (tx_base + tx_mapdim - 1 - f) : (tx_base + f);
            tx_tab[t] = (c >= tx_lo && c < tx_lim) ? c : -1;
        }
        for (int t = 0; t < out_h; t++) {
            int f = (int)floorf((t + 0.5f) / display_scale_y - 0.5f);
            if (f < 0) f = 0;                                  /* NEW */
            if (f >= ty_mapdim) f = ty_mapdim - 1;             /* NEW */
            int c = ty_flip ? (ty_base + ty_mapdim - 1 - f) : (ty_base + f);
            ty_tab[t] = (c >= ty_lo && c < ty_lim) ? c : -1;
        }
    } else {
        float scale_x = (float)map_sw / out_w;
        float scale_y = (float)map_sh / out_h;
        const float prefilter = 0.5f;
        for (int t = 0; t < out_w; t++) {
            int f1 = (int)floorf(t * scale_x - prefilter);
            int f2 = (int)ceilf((t + 1) * scale_x + prefilter) - 1;
            int lo = tx_flip ? (tx_base + tx_mapdim - 1 - f2) : (tx_base + f1);
            int hi = tx_flip ? (tx_base + tx_mapdim - 1 - f1) : (tx_base + f2);
            if (lo < tx_lo) lo = tx_lo;
            if (hi >= tx_lim) hi = tx_lim - 1;
            tx_tab[t] = lo; tx_tab2[t] = hi;
        }
        for (int t = 0; t < out_h; t++) {
            int f1 = (int)floorf(t * scale_y - prefilter);
            int f2 = (int)ceilf((t + 1) * scale_y + prefilter) - 1;
            int lo = ty_flip ? (ty_base + ty_mapdim - 1 - f2) : (ty_base + f1);
            int hi = ty_flip ? (ty_base + ty_mapdim - 1 - f1) : (ty_base + f2);
            if (lo < ty_lo) lo = ty_lo;
            if (hi >= ty_lim) hi = ty_lim - 1;
            ty_tab[t] = lo; ty_tab2[t] = hi;
        }

        /* Pre-build the byte range + masks of every source-X span.
         * Entries of invalid spans (lo > hi) are never read: the pixel
         * loop rejects them through the very same lo/hi check. */
        for (int si = 0; si < n_span; si++) {
            int xlo = xy_swap ? ty_tab[si]  : tx_tab[si];
            int xhi = xy_swap ? ty_tab2[si] : tx_tab2[si];
            if (xlo > xhi) {
                sp_b1[si] = 0; sp_b2[si] = -1;
                sp_lo[si] = 0; sp_hi[si] = 0; sp_w[si] = 0;
                continue;
            }
            int b1 = xlo >> 3, b2 = xhi >> 3;
            uint32_t lom = 0xFFu >> (xlo & 7);
            uint32_t him = 0xFFu << (7 - (xhi & 7));
            sp_b1[si] = b1; sp_b2[si] = b2;
            sp_lo[si] = lom; sp_hi[si] = him;
            if (b2 - b1 < 8) {
                uint8_t mb[8] = {0};
                for (int b = 0; b <= b2 - b1; b++) mb[b] = 0xFF;
                mb[0] &= (uint8_t)lom;
                mb[b2 - b1] &= (uint8_t)him;
                memcpy(&sp_w[si], mb, 8);
            } else {
                sp_w[si] = 0;   /* unused on the byte-wise path */
            }
        }
    }


    /* ---------------- area-averaging path (strong downscale) ----------------
     * Output rows are independent and every table is read-only here, so the
     * row loop parallelizes with no synchronization. Gated on the CALLER's
     * thread width, so a worker pool that pins OMP to 1 (tile decode) stays
     * serial automatically. */
    if (!use_nn) {
        /* 0/180: per source row, where the ink is (byte range) -- one cheap pass that finds
         * blank rows and blank column ranges. A scanned page is mostly empty, and the old loop
         * paid the full per-pixel popcount cost (~30 ns) for every pixel of every blank
         * region. Output is unchanged: an output pixel whose byte span lies outside the ink
         * range of all its source rows sums to 0 -> white, exactly what the popcount gave.
         * (Measured the alternative -- row-major accumulation -- slower on dense halftone:
         * adjacent pixels already share their rows in cache.) */
        int *rfirst = ink_bytes ? (int *)(block + span_bytes + tab_bytes) : NULL;
        int *rlast = rfirst ? rfirst + sh : NULL;
        int *cink_lo = NULL, *cink_hi = NULL;
        int g_lo = INT32_MAX, g_hi = -1;
        const int b_first = sx >> 3, b_last = (sx + sw - 1) >> 3;
        const uint8_t m_first = (uint8_t)(0xFFu >> (sx & 7));
        const uint8_t m_last  = (uint8_t)(0xFFu << (7 - ((sx + sw - 1) & 7)));
        if (rfirst) {
            for (int r = 0; r < sh; r++) {
                const uint8_t *row = packed + (size_t)(sy + r) * src_rb;
                int f = bb_row_first_ink(row, b_first, b_last, m_first, m_last);
                rfirst[r] = f;
                rlast[r] = (f < 0) ? -1 : bb_row_last_ink(row, b_first, b_last, m_first, m_last);
            }
        }

        if (rfirst && xy_swap) {
            /* tx drives source rows [tx_tab[tx], tx_tab2[tx]]: fold their
             * ink byte ranges once per output column. */
            cink_lo = rlast + sh;
            cink_hi = cink_lo + out_w;
            for (int tx = 0; tx < out_w; tx++) {
                int lo = INT32_MAX, hi = -1;
                for (int y = tx_tab[tx]; y <= tx_tab2[tx]; y++) {
                    int f = rfirst[y - sy];
                    if (f < 0) continue;
                    if (f < lo) lo = f;
                    if (rlast[y - sy] > hi) hi = rlast[y - sy];
                }
                cink_lo[tx] = lo;           /* lo=INT32_MAX, hi=-1 => no ink */
                cink_hi[tx] = hi;
                if (lo < g_lo) g_lo = lo;
                if (hi > g_hi) g_hi = hi;
            }
        }

        /* At 90/270, an output column block uses only a band of source rows.
         * Keep that band local while sweeping it instead of sharing every
         * band across all workers in a separate parallel region. */
        const int tb_cols = xy_swap ? BB_EXP_TB : out_w;
        const int bpp_a = (mode == 0) ? 0 : (mode == 1 ? 3 : 4);
        const int tb_rows = xy_swap ? 32 : 1;
        const int n_col_blocks = 1 + (out_w - 1) / tb_cols;
        const int n_row_blocks = 1 + (out_h - 1) / tb_rows;
        const int64_t n_blocks = (int64_t)n_col_blocks * n_row_blocks;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) \
            if((size_t)out_w * (size_t)out_h > 65536 && omp_get_max_threads() > 1)
#endif
        for (int64_t block_id = 0; block_id < n_blocks; block_id++) {
            const int txb = xy_swap ? (int)(block_id / n_row_blocks) * tb_cols : 0;
            const int txe = txb + ((out_w - txb < tb_cols) ? out_w - txb : tb_cols);
            const int tyb = xy_swap ? (int)(block_id % n_row_blocks) * tb_rows : (int)block_id;
            const int tye = tyb + ((out_h - tyb < tb_rows) ? out_h - tyb : tb_rows);
            for (int ty = tyb; ty < tye; ty++) {
                uint8_t *dst = out + (size_t)ty * out_stride + (size_t)bpp_a * (size_t)txb;

                int rlo = ty_tab[ty], rhi = ty_tab2[ty];
                int rvalid = (rlo <= rhi);

                /* ink byte range over this output row's source rows */
                int ink_lo = 0, ink_hi = INT32_MAX;
                if (rfirst && rvalid && !xy_swap) {
                    ink_lo = INT32_MAX; ink_hi = -1;
                    for (int y = rlo; y <= rhi; y++) {
                        int f = rfirst[y - ty_lo];
                        if (f < 0) continue;
                        if (f < ink_lo) ink_lo = f;
                        int l = rlast[y - ty_lo];
                        if (l > ink_hi) ink_hi = l;
                    }
                    if (ink_hi < 0) rvalid = 0;            /* every source row blank -> white row */
                }

                /* 90/270: the source-X span depends only on ty -- load it
                 * once per output row. 0/180: it depends only on tx and is
                 * read from the sp_* tables inside the pixel loop. */
                int rb1 = 0, rb2 = -1;
                uint32_t rlom = 0, rhim = 0;
                uint64_t rwm = 0;
                if (xy_swap && rvalid) {
                    rb1 = sp_b1[ty]; rb2 = sp_b2[ty];
                    rlom = sp_lo[ty]; rhim = sp_hi[ty];
                    rwm = sp_w[ty];
                    /* whole output row lies outside every ink column range -> white */
                    if (cink_lo && (rb2 < g_lo || rb1 > g_hi)) rvalid = 0;
                }

                for (int tx = txb; tx < txe; tx++) {
                    int tlo = tx_tab[tx], thi = tx_tab2[tx];
                    uint8_t gray = 255;
                    int ink_ok = !rfirst || (xy_swap
                        ? (rb2 >= cink_lo[tx] && rb1 <= cink_hi[tx])
                        : (sp_b2[tx] >= ink_lo && sp_b1[tx] <= ink_hi));
                    if (rvalid && tlo <= thi && ink_ok) {
                        int xlo = xy_swap ? rlo : tlo;
                        int xhi = xy_swap ? rhi : thi;
                        int ylo = xy_swap ? tlo : rlo;
                        int yhi = xy_swap ? thi : rhi;

                        int b1 = xy_swap ? rb1 : sp_b1[tx];
                        int b2 = xy_swap ? rb2 : sp_b2[tx];
                        uint32_t lom = xy_swap ? rlom : sp_lo[tx];
                        uint32_t him = xy_swap ? rhim : sp_hi[tx];
                        uint64_t wm = xy_swap ? rwm : sp_w[tx];

                        uint32_t sum = bb_count_span_rows(packed, src_rb, ylo, yhi,
                                                          b1, b2, lom, him, wm);
                        uint64_t area = (uint64_t)(yhi - ylo + 1) * (uint64_t)(xhi - xlo + 1);

                        if (sum > 0) {
                            if ((uint64_t)sum == area) {
                                gray = 0;
                            } else if (xy_swap && area <= UINT32_MAX / 256u) {
                                /* sum <= area, so the rounded numerator fits in 32 bits. */
                                uint32_t a = (uint32_t)area;
                                gray = (uint8_t)(255 - (sum * 255u + a / 2) / a);
                            } else {
                                gray = (uint8_t)(255 - ((uint64_t)sum * 255 + area / 2) / area);
                            }
                        }
                    }
                    if (mode == 0) {
                        dst[tx] = gray;
                    } else if (mode == 1) {
                        dst[0] = lut_r[gray];
                        dst[1] = lut_g[gray];
                        dst[2] = lut_b[gray];
                        dst += 3;
                    } else {
                        dst[0] = cr;
                        dst[1] = cg;
                        dst[2] = cb;
                        dst[3] = (uint8_t)(255 - gray);
                        dst += 4;
                    }
                }
            }
        }
        return;
    }

    if (!xy_swap && out_w >= 64 && out_h >= 16 && sw / 2 <= out_w)
        bb_nn_mark_blank_rows(packed, src_rb, sx, sw, ty_tab, out_h);

    /* ---------------- nearest-neighbour path ----------------
     * Output is pure black/white, so pixels are two constants per mode.
     * mode is unswitched out of the pixel loops, and rows that map to the
     * same source row (every zoom-in) are copied from the previous output
     * row instead of recomputed. */
    const uint8_t blk3[3] = { cr, cg, cb }, wht3[3] = { 255, 255, 255 };
    const uint8_t blk4[4] = { cr, cg, cb, 255 }, wht4[4] = { cr, cg, cb, 0 };
    const int bpp = (mode == 0) ? 1 : (mode == 1 ? 3 : 4);
    const size_t row_len = (size_t)out_w * (size_t)bpp;
    /* scale exactly 1:1 horizontally, no flip, no rotation: tx_tab[t] == tx_tab[0] + t */
    const int identity_x = (!xy_swap && !tx_flip && out_w == map_sw);

    if (xy_swap) {
        bb_nn_swap_blocked(packed, src_rb, out, out_stride, out_w, out_h, mode,
                           tx_tab, ty_tab, mode == 1 ? blk3 : blk4, mode == 1 ? wht3 : wht4);
        return;
    }

    uint8_t *prev_dst = NULL;
    int prev_rc = -2;

    /* Above 2^23 columns the NN float mapping can round t + 0.5f.
     * Small regions do not amortize the color table setup. */
    const int color_groups = identity_x && mode != 0 && out_w <= (1 << 23) &&
                             (uint64_t)out_w * out_h >= 128 ? out_w >> 3 : 0;
    uint8_t color_lut[16][16];
    if (color_groups) {
        /* Two nibble lookups per byte keep the color-dependent table small. */
        const uint8_t *black = mode == 1 ? blk3 : blk4;
        const uint8_t *white = mode == 1 ? wht3 : wht4;
        for (int i = 0; i < 16; i++) {
            for (int j = 0; j < 4; j++)
                memcpy(color_lut[i] + j * bpp, (i & (8 >> j)) ? black : white, (size_t)bpp);
        }
    }

#define NN_ROW(FIRST, BLACK_EXPR)                                                      \
    do {                                                                        \
        if (mode == 0) {                                                        \
            for (int tx = (FIRST); tx < out_w; tx++) {                          \
                int tc = tx_tab[tx];                                            \
                dst[tx] = (BLACK_EXPR) ? 0 : 255;                               \
            }                                                                   \
        } else if (mode == 1) {                                                 \
            uint8_t *d_ = dst + (size_t)(FIRST) * 3;                            \
            for (int tx = (FIRST); tx < out_w; tx++, d_ += 3) {                 \
                int tc = tx_tab[tx];                                            \
                memcpy(d_, (BLACK_EXPR) ? blk3 : wht3, 3);                      \
            }                                                                   \
        } else {                                                                \
            uint8_t *d_ = dst + (size_t)(FIRST) * 4;                            \
            for (int tx = (FIRST); tx < out_w; tx++, d_ += 4) {                 \
                int tc = tx_tab[tx];                                            \
                memcpy(d_, (BLACK_EXPR) ? blk4 : wht4, 4);                      \
            }                                                                   \
        }                                                                       \
    } while (0)

    for (int ty = 0; ty < out_h; ty++) {
        uint8_t *dst = out + (size_t)ty * out_stride;
        int rc = ty_tab[ty];                     /* -1: axis invalid -> white */

        if (prev_dst && rc == prev_rc) {
            memcpy(dst, prev_dst, row_len);
            continue;
        }
        prev_dst = dst;
        prev_rc = rc;

        if (rc < 0) {
            if (mode == 0) {
                memset(dst, 255, row_len);
            } else if (mode == 1) {
                memset(dst, 255, row_len);
            } else {
                uint8_t *d_ = dst;
                for (int tx = 0; tx < out_w; tx++, d_ += 4)
                    memcpy(d_, wht4, 4);
            }
            continue;
        }

        if (!xy_swap) {
            const uint8_t *rrow = packed + (size_t)rc * src_rb;

            if (mode == 0 && identity_x) {
                /* 1:1 gray: 8 output pixels per source byte via the
                 * bit->gray LUT (bb_src8 handles any bit alignment). */
                int c0 = tx_tab[0];
                int groups = out_w >> 3;
                for (int g = 0; g < groups; g++)
                    memcpy(dst + 8 * g, bb_expand_bit_lut[bb_src8(rrow, c0 + 8 * g)], 8);
                for (int tx = groups * 8; tx < out_w; tx++) {
                    int tc = tx_tab[tx];
                    dst[tx] = bb_expand_bit_lut[rrow[tc >> 3]][tc & 7];
                }
            } else {
                int c0 = tx_tab[0];
                if (color_groups && mode == 1) {
                    for (int g = 0; g < color_groups; g++) {
                        unsigned bits = bb_src8(rrow, c0 + 8 * g);
                        uint8_t *d = dst + (size_t)g * 24;
                        memcpy(d, color_lut[bits >> 4], 12);
                        memcpy(d + 12, color_lut[bits & 15], 12);
                    }
                } else if (color_groups) {
                    for (int g = 0; g < color_groups; g++) {
                        unsigned bits = bb_src8(rrow, c0 + 8 * g);
                        uint8_t *d = dst + (size_t)g * 32;
                        memcpy(d, color_lut[bits >> 4], 16);
                        memcpy(d + 16, color_lut[bits & 15], 16);
                    }
                }
                NN_ROW(color_groups * 8, (tc >= 0) && ((rrow[tc >> 3] >> (7 - (tc & 7))) & 1));
            }
        } else {
            int rbyte = rc >> 3, rshift = 7 - (rc & 7);
            NN_ROW(0, (tc >= 0) && ((packed[(size_t)tc * src_rb + rbyte] >> rshift) & 1));
        }
    }
#undef NN_ROW
}
void bb_expand_region(const uint8_t *packed, int src_w, int src_h,
                      int sx, int sy, int sw, int sh,
                      uint8_t *out, int out_w, int out_h,
                      int out_stride, int mode,
                      const uint8_t *rgb_color, int angle_deg) {
    bb_expand_region_core(packed, src_w, src_h, sx, sy, sw, sh,
                          out, 0, out_w, out_h, out_stride, mode,
                          rgb_color, angle_deg);
}

void bb_expand_region_into(const uint8_t *packed, int src_w, int src_h,
                            int sx, int sy, int sw, int sh,
                            uint8_t *out_base, size_t out_offset,
                            int out_w, int out_h, int out_stride,
                            int mode, const uint8_t *rgb_color, int angle_deg) {
    bb_expand_region_core(packed, src_w, src_h, sx, sy, sw, sh,
                          out_base, out_offset, out_w, out_h, out_stride,
                          mode, rgb_color, angle_deg);
}
/* ---- 1bpp morphological ops (in-place), radius-based (window = 2r+1) ---- */

/* Horizontal dilate/erode (radius 1..7 per pass), 64 pixels per step.
 *
 * Each ROW is independent (disjoint byte ranges), so parallelizing over y needs no
 * synchronization. The old implementation walked one BYTE at a time with a serial
 * dependency (~11 cycles/byte) and was ~14x slower than the vertical passes, i.e. it was
 * essentially the whole cost of texturize. This one processes 8 bytes per step.
 *
 * Semantics are bit-identical to the byte version: out(x) = OR (dilate) / AND (erode) of
 * in(x-r .. x+r), pixels beyond the row ends read as 0, pad bits are read as stored and
 * cleared again after the row. Radii > 7 are decomposed by the callers.
 *
 * Erode is computed as ~dilate(~in): with m = ~0 every input word (including the
 * out-of-row neighbours, which become all-ones) is complemented, which is exactly "outside
 * reads as 0" for the original image.
 *
 * Word layout: MSB-first, bit 63 = first pixel (little-endian host, same assumption as
 * the rest of this file via BB_BSWAP64). r <= 7 < 8, so a neighbour word only ever
 * contributes through its first/last r pixels. */
static inline uint64_t bb_load_be64_partial(const uint8_t *p, size_t n) {
    uint64_t v = 0;
    memcpy(&v, p, n);                 /* n < 8: lands in the low bytes ... */
    return BB_BSWAP64(v);             /* ... and ends up in the high (first-pixel) bytes */
}

static inline uint64_t morph64(uint64_t cur, uint64_t prev, uint64_t next, const int r) {
    /* in-word window: OR over t = 0..r of (cur >> t) and (cur << t), by doubling */
    uint64_t a = cur, b = cur;
    for (int s = 1; s < r + 1; ) {
        int st = (s <= r + 1 - s) ? s : (r + 1 - s);
        a |= a >> st;
        b |= b << st;
        s += st;
    }
    /* carries from the neighbouring words: prev pixel (63-j) reaches cur pixels 0..r-1-j,
     * next pixel y reaches cur pixels 64+y-r..63 */
    uint64_t cl = prev << (64 - r);
    uint64_t cn = next >> (64 - r);
    for (int s = 1; s < r; ) {
        int st = (s <= r - s) ? s : (r - s);
        cl |= cl << st;
        cn |= cn >> st;
        s += st;
    }
    return a | b | cl | cn;
}

#if defined(__AVX2__)
/* morph64 on four 64-bit words at once; identical arithmetic, lane k = word k. */
static inline __m256i morph64v(__m256i cur, __m256i prev, __m256i next, const int r) {
    __m256i a = cur, b = cur;
    for (int s = 1; s < r + 1; ) {
        int st = (s <= r + 1 - s) ? s : (r + 1 - s);
        a = _mm256_or_si256(a, _mm256_srli_epi64(a, st));
        b = _mm256_or_si256(b, _mm256_slli_epi64(b, st));
        s += st;
    }
    __m256i cl = _mm256_slli_epi64(prev, 64 - r);
    __m256i cn = _mm256_srli_epi64(next, 64 - r);
    for (int s = 1; s < r; ) {
        int st = (s <= r - s) ? s : (r - s);
        cl = _mm256_or_si256(cl, _mm256_slli_epi64(cl, st));
        cn = _mm256_or_si256(cn, _mm256_srli_epi64(cn, st));
        s += st;
    }
    return _mm256_or_si256(_mm256_or_si256(a, b), _mm256_or_si256(cl, cn));
}
#endif

ROT_INLINE void morph_row_impl(uint8_t *row, size_t rb, const int r,
                               const uint64_t m, const uint8_t pad_mask) {
    uint64_t prev = 0;                                   /* ORIGINAL previous word (0 = outside) */
    size_t i = 0;

#if defined(__AVX2__)
    /* 32 bytes (4 words) per step while the word after the block is still a whole word of the row, so the
     * scalar epilogue below always owns the last word (partial word and pad bits). The neighbours of each
     * lane come from lane permutes of the ORIGINAL block plus the saved previous / freshly loaded next word,
     * so the in-place update never reads an already rewritten word. */
    {
        const __m256i bswap = _mm256_setr_epi8(7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8,
                                               7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8);
        const __m256i mv = _mm256_set1_epi64x((long long)m);
        for (; i + 40 <= rb; i += 32) {
            const __m256i cur = _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i *)(row + i)), bswap);
            const uint64_t nw = bb_load_be64(row + i + 32);
            const __m256i pv = _mm256_blend_epi32(_mm256_permute4x64_epi64(cur, _MM_SHUFFLE(2, 1, 0, 3)),
                                                  _mm256_set1_epi64x((long long)prev), 0x03);
            const __m256i nv = _mm256_blend_epi32(_mm256_permute4x64_epi64(cur, _MM_SHUFFLE(0, 3, 2, 1)),
                                                  _mm256_set1_epi64x((long long)nw), 0xC0);
            const uint64_t last = (uint64_t)_mm256_extract_epi64(cur, 3);
            const __m256i out = _mm256_xor_si256(
                morph64v(_mm256_xor_si256(cur, mv), _mm256_xor_si256(pv, mv), _mm256_xor_si256(nv, mv), r), mv);
            _mm256_storeu_si256((__m256i *)(row + i), _mm256_shuffle_epi8(out, bswap));
            prev = last;
        }
    }
#endif

    size_t rem = rb - i;
    uint64_t cur = (rem >= 8) ? bb_load_be64(row + i) : bb_load_be64_partial(row + i, rem);

    for (; i < rb; i += 8) {
        rem = rb - i;
        uint64_t next = 0;                               /* outside the row */
        if (rem > 8) {
            size_t rem2 = rem - 8;
            next = (rem2 >= 8) ? bb_load_be64(row + i + 8)
                               : bb_load_be64_partial(row + i + 8, rem2);
        }
        uint64_t out = morph64(cur ^ m, prev ^ m, next ^ m, r) ^ m;

        if (rem >= 8) {
            bb_store_be64(row + i, out, 0);
        } else {
            uint64_t n = BB_BSWAP64(out);
            memcpy(row + i, &n, rem);
        }
        prev = cur;
        cur = next;
    }
    row[rb - 1] &= pad_mask;
}

static void morph_h_r(uint8_t *buf, int width, int height, int radius, int is_erode) {
    if (!buf || width <= 0 || height <= 0) return;
    int rb = bb_row_bytes(width);
    if (radius < 0) radius = 0;
    if (radius == 0) return;
    if (radius > 7) radius = 7;       /* single pass supports 1..7; callers decompose larger radii */
    int pad = rb * 8 - width;
    uint8_t pad_mask = (pad > 0 && pad < 8) ? (uint8_t)(0xFF << pad) : 0xFF;
    const uint64_t m = is_erode ? ~(uint64_t)0 : 0;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(height > 32)
#endif
    for (int y = 0; y < height; y++) {
        uint8_t *row = buf + (size_t)y * rb;
        switch (radius) {
            case 1: morph_row_impl(row, (size_t)rb, 1, m, pad_mask); break;
            case 2: morph_row_impl(row, (size_t)rb, 2, m, pad_mask); break;
            case 3: morph_row_impl(row, (size_t)rb, 3, m, pad_mask); break;
            case 4: morph_row_impl(row, (size_t)rb, 4, m, pad_mask); break;
            case 5: morph_row_impl(row, (size_t)rb, 5, m, pad_mask); break;
            case 6: morph_row_impl(row, (size_t)rb, 6, m, pad_mask); break;
            default: morph_row_impl(row, (size_t)rb, 7, m, pad_mask); break;
        }
    }
}

static void bb_dilate_h_r(uint8_t *buf, int width, int height, int radius) {
    if (radius < 0) radius = 0;
    while (radius > 7) {
        morph_h_r(buf, width, height, 7, 0);
        radius -= 7;
    }
    if (radius > 0)
        morph_h_r(buf, width, height, radius, 0);
}

static void bb_erode_h_r(uint8_t *buf, int width, int height, int radius) {
    if (radius < 0) radius = 0;
    while (radius > 7) {
        morph_h_r(buf, width, height, 7, 1);
        radius -= 7;
    }
    if (radius > 0)
        morph_h_r(buf, width, height, radius, 1);
}

/* ---- Vertical dilate/erode: byte-parallel, in-place, no scratch ---- */

/* dst[i] = dst[i] OP src[i] over nbytes bytes, 64-bit chunked. */
static inline void vmorph_combine(uint8_t *dst, const uint8_t *src,
                                  int nbytes, int is_erode) {
    int i = 0;
    if (is_erode) {
#if defined(__AVX2__)
        for (; i + 32 <= nbytes; i += 32) {
            __m256i d = _mm256_loadu_si256((const __m256i *)(dst + i));
            __m256i v = _mm256_loadu_si256((const __m256i *)(src + i));
            _mm256_storeu_si256((__m256i *)(dst + i), _mm256_and_si256(d, v));
        }
#endif
        for (; i + 8 <= nbytes; i += 8) {
            uint64_t d, v;
            memcpy(&d, dst + i, 8);
            memcpy(&v, src + i, 8);
            d &= v;
            memcpy(dst + i, &d, 8);
        }
        for (; i < nbytes; i++) dst[i] &= src[i];
    } else {
#if defined(__AVX2__)
        for (; i + 32 <= nbytes; i += 32) {
            __m256i d = _mm256_loadu_si256((const __m256i *)(dst + i));
            __m256i v = _mm256_loadu_si256((const __m256i *)(src + i));
            _mm256_storeu_si256((__m256i *)(dst + i), _mm256_or_si256(d, v));
        }
#endif
        for (; i + 8 <= nbytes; i += 8) {
            uint64_t d, v;
            memcpy(&d, dst + i, 8);
            memcpy(&v, src + i, 8);
            d |= v;
            memcpy(dst + i, &d, 8);
        }
        for (; i < nbytes; i++) dst[i] |= src[i];
    }
}

static void vmorph_stride_pass(uint8_t *buf, int rb, int height,
                               int byte_lo, int nbytes, int s,
                               int is_erode, int up) {
    if (s <= 0 || nbytes <= 0) return;
    if (up) {
        for (int y = 0; y + s < height; y++) {
            uint8_t *dst = buf + (size_t)y * rb + byte_lo;
            const uint8_t *src = dst + (size_t)s * rb;
            vmorph_combine(dst, src, nbytes, is_erode);
        }
    } else {
        for (int y = height - 1; y - s >= 0; y--) {
            uint8_t *dst = buf + (size_t)y * rb + byte_lo;
            const uint8_t *src = dst - (size_t)s * rb;
            vmorph_combine(dst, src, nbytes, is_erode);
        }
    }
}

static void vmorph_run_slice(uint8_t *buf, int width, int height, int radius,
                             int byte_lo, int byte_hi, int is_erode) {
    int rb = bb_row_bytes(width);
    int nbytes = byte_hi - byte_lo;
    if (nbytes <= 0 || height <= 0 || radius <= 0) return;

    int strides[64];
    int ns = 0;
    long span = 0;
    while (span < radius && ns < 64) {
        long s = radius - span;
        if (s > span + 1) s = span + 1;
        strides[ns++] = (int)s;
        span += s;
    }

    int pad_bits = rb * 8 - width;
    int own_last = (byte_hi == rb);
    uint8_t pad_mask = (pad_bits > 0 && pad_bits < 8)
                       ? (uint8_t)(0xFF << pad_bits) : 0xFF;

    for (int p = 0; p < ns; p++)
        vmorph_stride_pass(buf, rb, height, byte_lo, nbytes,
                            strides[p], is_erode, 1);
    for (int p = 0; p < ns; p++)
        vmorph_stride_pass(buf, rb, height, byte_lo, nbytes,
                            strides[p], is_erode, 0);

    if (own_last && pad_bits > 0) {
        for (int y = 0; y < height; y++)
            buf[(size_t)y * rb + rb - 1] &= pad_mask;
    }
}

static int vdilate_or_erode(uint8_t *buf, int width, int height,
                            int radius, int is_erode) {
    if (!buf || width <= 0 || height <= 0) return 0;
    if (radius < 0) radius = 0;
    if (radius == 0) return 0;

    int rb = bb_row_bytes(width);
    int nthreads = 1;
#ifdef _OPENMP
    nthreads = omp_get_max_threads();
    if (nthreads > rb) nthreads = rb;
#endif
    if (nthreads <= 1) {
        vmorph_run_slice(buf, width, height, radius, 0, rb, is_erode);
        return 0;
    }
#ifdef _OPENMP
    #pragma omp parallel num_threads(nthreads)
    {
        int tid = omp_get_thread_num();
        int team = omp_get_num_threads();
        int per = (rb + team - 1) / team;
        int lo = tid * per;
        int hi = lo + per;
        if (hi > rb) hi = rb;
        vmorph_run_slice(buf, width, height, radius, lo, hi, is_erode);
    }
#endif
    return 0;
}

static int bb_dilate_v_r(uint8_t *buf, int width, int height, int radius) {
    return vdilate_or_erode(buf, width, height, radius, 0);
}

static int bb_erode_v_r(uint8_t *buf, int width, int height, int radius) {
    return vdilate_or_erode(buf, width, height, radius, 1);
}

/* Applies an 8x8 AND-mask to canvas, EXCEPT pixels that are
 * part of a black feature smaller than ~2*min_radius in every dimension
 * (those stay solid black, unaffected by the mask, to protect fine
 * detail / preserve ink transfer for small dots).
 *
 * Technique: morphological CLOSING (dilate then erode) of the INVERTED
 * canvas with the given radius. In the inverted domain (1=white,
 * 0=black), closing fills in any black "hole" narrower than the
 * structuring element with white; black regions too large to be fully
 * filled survive as 0. So (canvas & closed_inverted) picks out exactly
 * the pixels that are both originally black AND got filled during
 * closing -- i.e. small/thin black features -- which is the desired
 * protection mask. min_radius is clamped to [0,4]; 0 disables protection
 * (texture applied everywhere). */

/* Combined invert + copy + clear_pad_bits in a single pass with 64-bit ops. */
static void invert_copy_and_clear_pad(const uint8_t *src, uint8_t *dst,
                                       int width, int height) {
    int rb = bb_row_bytes(width);
    int pad = rb * 8 - width;
    uint8_t pad_mask = (pad > 0 && pad < 8) ? (uint8_t)(0xFF << pad) : 0xFF;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(height > 32)
#endif
    for (int y = 0; y < height; y++) {
        const uint8_t *s = src + (size_t)y * rb;
        uint8_t *d = dst + (size_t)y * rb;
        int x = 0;
#if defined(__AVX2__)
        const __m256i ones = _mm256_set1_epi8(-1);
        for (; x + 32 <= rb; x += 32) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(s + x));
            _mm256_storeu_si256((__m256i *)(d + x), _mm256_xor_si256(v, ones));
        }
#endif
        for (; x + 8 <= rb; x += 8) {
            uint64_t v;
            memcpy(&v, s + x, 8);
            v = ~v;
            memcpy(d + x, &v, 8);
        }
        for (; x < rb; x++) d[x] = (uint8_t)~s[x];
        d[rb - 1] &= pad_mask;
    }
}

/* Scratch for the inverted copy used by bb_texturize_ex. A strip worker calls
 * texturize once per strip with ~the same size, so a per-thread buffer saves a
 * multi-MB malloc/free (fresh pages + zeroing on Windows) every call. Capped:
 * a very large monolithic canvas still gets a
 * plain malloc/free instead of pinning GBs in every thread. The buffer is fully
 * overwritten by invert_copy_and_clear_pad, so stale contents never matter. */
#define BB_INV_TLS_MAX ((size_t)16 << 20)
static BB_TLS uint8_t *tl_inv = NULL;
static BB_TLS size_t   tl_inv_cap = 0;

static uint8_t *bb_inv_acquire(size_t n, int *is_tls) {
    if (n <= BB_INV_TLS_MAX) {
        if (n > tl_inv_cap) {
            size_t cap = (n + ((size_t)1 << 20) - 1) & ~(((size_t)1 << 20) - 1);
            if (cap > BB_INV_TLS_MAX) cap = BB_INV_TLS_MAX;
            uint8_t *p = (uint8_t*)malloc(cap);
            if (p) { free(tl_inv); tl_inv = p; tl_inv_cap = cap; }
            else if (n > tl_inv_cap) { *is_tls = 0; return NULL; }
        }
        *is_tls = 1;
        return tl_inv;
    }
    *is_tls = 0;
    return (uint8_t*)malloc(n);
}

/* ---- texturize, cache-blocked: closing + mask in vertical column slices ----
 *
 * The straightforward pipeline makes ~12-16 full passes over the strip (invert copy, 2 horizontal
 * and 2 vertical morphology steps with several stride passes each, final mask). With a strip of
 * several MB per worker and many workers the passes run out of L2/L3 and the whole thing becomes
 * memory-bound (measured in the export: ~32 ms per strip vs ~5.6 ms single-threaded in isolation).
 *
 * Here the strip is cut into vertical slices of S bytes (+1 ghost byte per side), sized so a slice
 * (height x (S+2) bytes) stays ~128 KB, and ALL steps run on one slice before moving to the next,
 * so every pass hits L2. Output is bit-identical to the whole-strip pipeline:
 *  - vertical ops are column-independent, and a slice has the full strip height, so they are exact;
 *  - horizontal ops reach r <= 4 px per step; closing needs 2r <= 8 px of context = exactly 1 ghost
 *    byte, so every interior byte sees the same inputs as in the full pipeline;
 *  - at the real row start/end the "outside reads as 0" rule is kept by zeroing the virtual ghost
 *    bytes after every pass, and the last byte's pad bits are re-cleared after every pass exactly
 *    like the original (row[rb-1] &= pad_mask). */
#ifndef BB_TEX_SLICE_BYTES
#define BB_TEX_SLICE_BYTES 0                    /* 0 = automatic; a positive value forces S (tests) */
#endif
#define BB_TEX_SCRATCH_TARGET ((size_t)128 << 10)
#define BB_TEX_SCRATCH_MAX    ((size_t)8 << 20)

#ifndef BB_TEX_SLICE_MAX_HEIGHT
#define BB_TEX_SLICE_MAX_HEIGHT 1100
#endif
static BB_TLS uint8_t *tl_tex = NULL;
static BB_TLS size_t   tl_tex_cap = 0;

static uint8_t *bb_tex_scratch(size_t n) {
    if (n > BB_TEX_SCRATCH_MAX) return NULL;
    if (n > tl_tex_cap) {
        size_t cap = (n + 4095) & ~(size_t)4095;
        uint8_t *p = (uint8_t*)malloc(cap);
        if (!p) return NULL;
        free(tl_tex);
        tl_tex = p;
        tl_tex_cap = cap;
    }
    return tl_tex;
}

ROT_INLINE void morph_rows_serial_impl(uint8_t *buf, size_t sb, int rows, const int r, const uint64_t m) {
    for (int y = 0; y < rows; y++)
        morph_row_impl(buf + (size_t)y * sb, sb, r, m, 0xFF);
}

static void morph_rows_serial(uint8_t *buf, size_t sb, int rows, int r, int is_erode) {
    const uint64_t m = is_erode ? ~(uint64_t)0 : 0;
    switch (r) {
        case 1: morph_rows_serial_impl(buf, sb, rows, 1, m); break;
        case 2: morph_rows_serial_impl(buf, sb, rows, 2, m); break;
        case 3: morph_rows_serial_impl(buf, sb, rows, 3, m); break;
        default: morph_rows_serial_impl(buf, sb, rows, 4, m); break;
    }
}

/* re-establish "outside the row reads as 0" and cleared pad bits on a slice buffer */
static inline void tex_fix_edges(uint8_t *buf, size_t sb, int rows,
                                 int zero_left, int zero_right, long mask_idx, uint8_t pad_mask) {
    if (!zero_left && !zero_right && mask_idx < 0) return;
    for (int y = 0; y < rows; y++) {
        uint8_t *d = buf + (size_t)y * sb;
        if (zero_left) d[0] = 0;
        if (zero_right) d[sb - 1] = 0;
        if (mask_idx >= 0) d[mask_idx] &= pad_mask;
    }
}

/* Each mask row is one byte, repeated across the strip and all column slices. */
static inline uint8_t texture_row(uint64_t pattern, int row_offset, int y) {
    unsigned row = ((unsigned)row_offset + (unsigned)y) & 7u;
    return (uint8_t)(pattern >> (56u - 8u * row));
}

/* Returns 0 on success, -1 on allocation failure (strip possibly partly processed),
 * -2 if the slice scheme does not apply (nothing was modified -> caller uses the whole-strip path). */
static int texturize_closing_slices(uint8_t *canvas, int width, int height, int r,
                                    int row_offset, uint64_t pattern) {
    const int rb = bb_row_bytes(width);
    const int pad = rb * 8 - width;
    const uint8_t pad_mask = (pad > 0 && pad < 8) ? (uint8_t)(0xFF << pad) : 0xFF;

    int S = BB_TEX_SLICE_BYTES;
    if (S <= 0) {
        size_t s = BB_TEX_SCRATCH_TARGET / (size_t)height;
        S = (s > 10) ? (int)(s - 2) : 8;
        if (S > 512) S = 512;
    }
    if (S > rb) S = rb;
    const int nslices = (rb + S - 1) / S;
    const size_t sb_max = (size_t)S + 2;
    if (sb_max * (size_t)height > BB_TEX_SCRATCH_MAX) return -2;

    /* Ghost bytes must come from the ORIGINAL canvas: a neighbouring slice rewrites its own bytes
     * in place (possibly on another thread) while this one is still being built. Snapshot the
     * boundary columns of every seam up front: ghost_l/ghost_r column of slice sl = original byte
     * bx0-1 / bx1 of every row. Small (2*nslices*height bytes); above the cap fall back to the
     * whole-strip path (nothing has been modified yet). */
    uint8_t *gh = NULL;
    if (nslices > 1) {
        size_t need = (size_t)2 * (size_t)nslices * (size_t)height;
        if (need > ((size_t)64 << 20)) return -2;
        gh = (uint8_t*)malloc(need);
        if (!gh) return -2;
        for (int y = 0; y < height; y++) {
            const uint8_t *src = canvas + (size_t)y * rb;
            for (int sl = 0; sl < nslices; sl++) {
                int bx0 = sl * S, bx1 = bx0 + S; if (bx1 > rb) bx1 = rb;
                gh[(size_t)(2 * sl) * height + y]     = (bx0 > 0)  ? src[bx0 - 1] : 0;
                gh[(size_t)(2 * sl + 1) * height + y] = (bx1 < rb) ? src[bx1]     : 0;
            }
        }
    }

    int failed = 0;
#ifdef _OPENMP
    #pragma omp parallel if(nslices > 1 && (size_t)rb * (size_t)height > ((size_t)1 << 20) && omp_get_max_threads() > 1)
#endif
    {
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (int sl = 0; sl < nslices; sl++) {
            uint8_t *scr = bb_tex_scratch(sb_max * (size_t)height);
            if (!scr) {
#ifdef _OPENMP
                #pragma omp atomic write
#endif
                failed = 1;
                continue;
            }
            const int bx0 = sl * S;
            int bx1 = bx0 + S; if (bx1 > rb) bx1 = rb;
            const int n = bx1 - bx0;
            const size_t sb = (size_t)n + 2;
            const int first_real = (bx0 == 0), last_real = (bx1 == rb);
            /* scratch index of the (real) last byte of the row, if it is inside this slice */
            const long mask_idx = last_real ? (long)(sb - 2) : ((bx1 == rb - 1) ? (long)(sb - 1) : -1L);

            const uint8_t *lcol = gh ? gh + (size_t)(2 * sl) * height : NULL;
            const uint8_t *rcol = gh ? gh + (size_t)(2 * sl + 1) * height : NULL;

            /* 1) inverted copy with ghost bytes; pad bits cleared (invert_copy_and_clear_pad) */
            for (int y = 0; y < height; y++) {
                const uint8_t *src = canvas + (size_t)y * rb;
                uint8_t *d = scr + (size_t)y * sb;
                d[0] = first_real ? 0 : (uint8_t)~lcol[y];
                int j = 0;
                for (; j + 8 <= n; j += 8) {
                    uint64_t v;
                    memcpy(&v, src + bx0 + j, 8);
                    v = ~v;
                    memcpy(d + 1 + j, &v, 8);
                }
                for (; j < n; j++) d[1 + j] = (uint8_t)~src[bx0 + j];
                d[sb - 1] = last_real ? 0 : (uint8_t)~rcol[y];
            }
            tex_fix_edges(scr, sb, height, 0, 0, mask_idx, pad_mask);

            /* 2) closing of the inverted slice: dilate_h, dilate_v, erode_h, erode_v */
            morph_rows_serial(scr, sb, height, r, 0);
            tex_fix_edges(scr, sb, height, first_real, last_real, mask_idx, pad_mask);
            vmorph_run_slice(scr, (int)(sb * 8), height, r, 0, (int)sb, 0);
            tex_fix_edges(scr, sb, height, first_real, last_real, mask_idx, pad_mask);
            morph_rows_serial(scr, sb, height, r, 1);
            tex_fix_edges(scr, sb, height, first_real, last_real, mask_idx, pad_mask);
            vmorph_run_slice(scr, (int)(sb * 8), height, r, 0, (int)sb, 1);
            tex_fix_edges(scr, sb, height, first_real, last_real, mask_idx, pad_mask);

            /* 3) pattern AND, except protected (small) features */
            for (int y = 0; y < height; y++) {
                uint8_t *row = canvas + (size_t)y * rb + bx0;
                const uint8_t *irow = scr + (size_t)y * sb + 1;
                const uint8_t v = texture_row(pattern, row_offset, y);
                for (int j = 0; j < n; j++) {
                    uint8_t em = (uint8_t)(row[j] & irow[j]);
                    row[j] &= (uint8_t)(v | em);
                }
                if (last_real) canvas[(size_t)y * rb + rb - 1] &= pad_mask;
            }
        }
    }
    free(gh);
    return failed ? -1 : 0;
}

int bb_texturize_pattern(uint8_t *canvas, int width, int height, int min_radius,
                         int row_offset, uint64_t pattern) {
    if (!canvas || width <= 0 || height <= 0) return 0;
    int rb = bb_row_bytes(width);
    /* Blank strip: (blank AND anything) == blank, and the protection mask of a blank
     * canvas is irrelevant. Early-exits on the first ink word, so it is ~free for
     * non-blank strips and skips ~16 full passes for empty ones. */
    if (!bb_bytes_any(canvas, (size_t)rb * (size_t)height)) return 0;
    int pad = rb * 8 - width;
    uint8_t pad_mask = (pad > 0 && pad < 8) ? (uint8_t)(0xFF << pad) : 0xFF;

    if (min_radius <= 0) {
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(height > 32)
#endif
        for (int y = 0; y < height; y++) {
            uint8_t *row = canvas + (size_t)y * rb;
            uint8_t v = texture_row(pattern, row_offset, y);
            for (int x = 0; x < rb; x++) row[x] &= v;
            row[rb - 1] &= pad_mask;
        }
        return 0;
    }
    if (min_radius > 4) min_radius = 4;

    /* Slices are intended for export-sized strips. Gate on height because narrow slices make
     * the vertical passes stride through memory on very tall canvases. */
    if (height <= BB_TEX_SLICE_MAX_HEIGHT) {
        int rc = texturize_closing_slices(canvas, width, height, min_radius, row_offset, pattern);
        if (rc != -2) return rc;
    }

    /* fallback: whole-strip pipeline (only when a slice would exceed the scratch cap) */
    int inv_tls = 0;
    uint8_t *inv = bb_inv_acquire((size_t)rb * (size_t)height, &inv_tls);
    if (!inv) return -1;
    invert_copy_and_clear_pad(canvas, inv, width, height);
    bb_dilate_h_r(inv, width, height, min_radius);
    if (bb_dilate_v_r(inv, width, height, min_radius) != 0) { if (!inv_tls) free(inv); return -1; }
    bb_erode_h_r(inv, width, height, min_radius);
    if (bb_erode_v_r(inv, width, height, min_radius) != 0) { if (!inv_tls) free(inv); return -1; }

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(height > 32)
#endif
    for (int y = 0; y < height; y++) {
        uint8_t *row = canvas + (size_t)y * rb;
        const uint8_t *irow = inv + (size_t)y * rb;
        uint8_t v = texture_row(pattern, row_offset, y);
        for (int x = 0; x < rb; x++) {
            uint8_t em = row[x] & irow[x];
            row[x] &= (uint8_t)(v | em);
        }
        row[rb - 1] &= pad_mask;
    }
    if (!inv_tls) free(inv);
    return 0;
}

int bb_texturize_ex(uint8_t *canvas, int width, int height, int min_radius, int row_offset) {
    return bb_texturize_pattern(canvas, width, height, min_radius, row_offset, UINT64_C(0x3333CCCC3333CCCC));
}

int bb_texturize(uint8_t *canvas, int width, int height, int min_radius) {
    return bb_texturize_ex(canvas, width, height, min_radius, 0);
}

/* ---- Isolated small-dot removal (proper connected-component analysis) ----
 *
 * "Isolated" genuinely means "no OTHER connected black feature nearby" --
 * this is fundamentally different from bb_texturize's protection mask
 * (which only asks "is THIS pixel part of a small feature", answerable
 * with pure morphology). Answering "is there something ELSE nearby"
 * without miscounting the dot's own pixels as a neighbor requires actual
 * connected-component labeling, not just erosion/dilation.
 *
 * Processed in small tiles (with a halo of cell_size+dot_size on every
 * side) so memory use is bounded regardless of canvas size -- a full-image
 * label array would be gigabytes at production canvas sizes. A component
 * is only ever erased if its complete extent is confirmed to lie strictly
 * inside the tile+halo window (i.e. it doesn't touch the window's outer
 * edge, so we know we're not looking at a truncated slice of something
 * bigger that continues outside this tile). */

typedef struct {
    int min_x, min_y, max_x, max_y; /* inclusive, tile-local coords */
    int touches_edge;
    int is_small;
} DotComponent;

#define MAX_TILE_COMPONENTS 8192

/* Grid for O(n) neighbor lookup instead of O(n²). */
#define GRID_BUCKETS (MAX_TILE_COMPONENTS * 2)
#define MAX_GRID_ENTRIES (MAX_TILE_COMPONENTS * 8)
#define BIG_SPAN_LIMIT 64

static inline int floordiv(int a, int b) {
    int q = a / b, r = a % b;
    if (r != 0 && ((r < 0) != (b < 0))) q--;
    return q;
}

static inline uint32_t grid_hash(int gx, int gy) {
    uint32_t h = (uint32_t)gx * UINT32_C(73856093) ^ (uint32_t)gy * UINT32_C(19349663);
    return h % GRID_BUCKETS;
}

typedef struct { int comp_id; int next; } GridNode;

/* Place component into all grid cells its bbox covers.
 * Returns 0 ok, -1 on overflow. */
static int build_component_grid(DotComponent *comps, int ncomps, int cell_size,
                                 int *buckets, GridNode *nodes, int *node_count_io,
                                 int *big_list, int *big_count_io) {
    for (int i = 0; i < GRID_BUCKETS; i++) buckets[i] = -1;
    int node_count = 0, big_count = 0;
    for (int i = 0; i < ncomps; i++) {
        int gx0 = floordiv(comps[i].min_x, cell_size);
        int gx1 = floordiv(comps[i].max_x, cell_size);
        int gy0 = floordiv(comps[i].min_y, cell_size);
        int gy1 = floordiv(comps[i].max_y, cell_size);
        long span = (long)(gx1 - gx0 + 1) * (gy1 - gy0 + 1);
        if (span > BIG_SPAN_LIMIT) {
            big_list[big_count++] = i;
            continue;
        }
        for (int gy = gy0; gy <= gy1; gy++) {
            for (int gx = gx0; gx <= gx1; gx++) {
                if (node_count >= MAX_GRID_ENTRIES) return -1;
                uint32_t h = grid_hash(gx, gy);
                nodes[node_count].comp_id = i;
                nodes[node_count].next = buckets[h];
                buckets[h] = node_count;
                node_count++;
            }
        }
    }
    *node_count_io = node_count;
    *big_count_io = big_count;
    return 0;
}

static int has_nearby_component(DotComponent *comps, int cell_size,
                                 int *buckets, GridNode *nodes,
                                 const int *big_list, int big_count,
                                 int self_id, int ex0, int ex1, int ey0, int ey1) {
    int gx0 = floordiv(ex0, cell_size), gx1 = floordiv(ex1, cell_size);
    int gy0 = floordiv(ey0, cell_size), gy1 = floordiv(ey1, cell_size);
    for (int gy = gy0; gy <= gy1; gy++) {
        for (int gx = gx0; gx <= gx1; gx++) {
            uint32_t h = grid_hash(gx, gy);
            for (int j = buckets[h]; j != -1; j = nodes[j].next) {
                int cid = nodes[j].comp_id;
                if (cid == self_id) continue;
                DotComponent *o = &comps[cid];
                if (o->max_x < ex0 || o->min_x > ex1 ||
                    o->max_y < ey0 || o->min_y > ey1) continue;
                return 1;
            }
        }
    }
    for (int k = 0; k < big_count; k++) {
        int cid = big_list[k];
        if (cid == self_id) continue;
        DotComponent *o = &comps[cid];
        if (o->max_x < ex0 || o->min_x > ex1 ||
            o->max_y < ey0 || o->min_y > ey1) continue;
        return 1;
    }
    return 0;
}

/* ====================================================================== */
/* bb_clean_isolated_dots: run-based connected components            */
/* ====================================================================== */
/* Components are extracted as runs and joined with union-find. Cost scales with the number
 * of runs, not black pixels; component bounding boxes are exact, and no 8-bit expansion is
 * needed. A tile with >= MAX_TILE_COMPONENTS components is left untouched. */

static inline int bb_clz64(uint64_t x) {   /* x != 0 */
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_clzll(x);
#elif defined(_MSC_VER) && defined(_M_X64)
    unsigned long idx;
    _BitScanReverse64(&idx, x);
    return 63 - (int)idx;
#else
    int n = 0;
    while (!(x & 0x8000000000000000ull)) { x <<= 1; n++; }
    return n;
#endif
}

/* Clears pixels [x0, x1) of one packed row. */
static inline void bb_clear_bits(uint8_t *row, int x0, int x1) {
    int b0 = x0 >> 3, b1 = (x1 - 1) >> 3;
    uint8_t m0 = (uint8_t)(0xFFu >> (x0 & 7));
    uint8_t m1 = (uint8_t)(0xFFu << (7 - ((x1 - 1) & 7)));
    if (b0 == b1) {
        row[b0] = (uint8_t)(row[b0] & ~(uint8_t)(m0 & m1));
    } else {
        row[b0] = (uint8_t)(row[b0] & ~m0);
        if (b1 - b0 > 1) memset(row + b0 + 1, 0, (size_t)(b1 - b0 - 1));
        row[b1] = (uint8_t)(row[b1] & ~m1);
    }
}

typedef struct {
    uint8_t  *bits;  size_t bits_cap;          /* tile window as an aligned 1bpp bitmap */
    uint16_t *rs, *re;                          /* run start / end (exclusive), tile-local x */
    uint16_t *minx, *maxx, *miny, *maxy;        /* bbox, valid for union-find roots */
    int32_t  *parent, *comp_of, *row_first;
    size_t    run_cap;
    int       row_cap;
    DotComponent *comps;
    uint8_t  *erase;
    int      *buckets;
    GridNode *nodes;
    int      *big_list;
    int       failed;
} RunScratch;

static void runs_scratch_free(RunScratch *s) {
    free(s->bits); free(s->rs); free(s->re);
    free(s->minx); free(s->maxx); free(s->miny); free(s->maxy);
    free(s->parent); free(s->comp_of); free(s->row_first);
    free(s->comps); free(s->erase); free(s->buckets); free(s->nodes); free(s->big_list);
    memset(s, 0, sizeof(*s));
}

static int runs_scratch_ensure(RunScratch *s, int tile_w, int tile_h, int copy_w, int copy_h) {
    if (s->failed) return -1;
    size_t bstride = ((size_t)tile_w + 63) / 64 * 8;
    size_t nbits = bstride * (size_t)tile_h;
    /* Only the clipped canvas rectangle can contain runs. */
    size_t nruns = (((size_t)copy_w + 1) / 2) * (size_t)copy_h + 1;

    if (nbits > s->bits_cap || nruns > s->run_cap || tile_h + 1 > s->row_cap) {
        free(s->bits); free(s->rs); free(s->re);
        free(s->minx); free(s->maxx); free(s->miny); free(s->maxy);
        free(s->parent); free(s->comp_of); free(s->row_first);
        s->bits = NULL; s->rs = s->re = s->minx = s->maxx = s->miny = s->maxy = NULL;
        s->parent = s->comp_of = s->row_first = NULL;
        s->bits_cap = 0; s->run_cap = 0; s->row_cap = 0;

        s->bits      = (uint8_t*)malloc(nbits);
        s->rs        = (uint16_t*)malloc(sizeof(uint16_t) * nruns);
        s->re        = (uint16_t*)malloc(sizeof(uint16_t) * nruns);
        s->minx      = (uint16_t*)malloc(sizeof(uint16_t) * nruns);
        s->maxx      = (uint16_t*)malloc(sizeof(uint16_t) * nruns);
        s->miny      = (uint16_t*)malloc(sizeof(uint16_t) * nruns);
        s->maxy      = (uint16_t*)malloc(sizeof(uint16_t) * nruns);
        s->parent    = (int32_t*)malloc(sizeof(int32_t) * nruns);
        s->comp_of   = (int32_t*)malloc(sizeof(int32_t) * nruns);
        s->row_first = (int32_t*)malloc(sizeof(int32_t) * ((size_t)tile_h + 1));
        if (!s->bits || !s->rs || !s->re || !s->minx || !s->maxx || !s->miny || !s->maxy ||
            !s->parent || !s->comp_of || !s->row_first) {
            s->failed = 1;
            return -1;
        }
        s->bits_cap = nbits; s->run_cap = nruns; s->row_cap = tile_h + 1;
    }
    if (!s->comps) {
        s->comps    = (DotComponent*)malloc(sizeof(DotComponent) * MAX_TILE_COMPONENTS);
        s->erase    = (uint8_t*)malloc(MAX_TILE_COMPONENTS);
        s->buckets  = (int*)malloc(sizeof(int) * GRID_BUCKETS);
        s->nodes    = (GridNode*)malloc(sizeof(GridNode) * MAX_GRID_ENTRIES);
        s->big_list = (int*)malloc(sizeof(int) * MAX_TILE_COMPONENTS);
        if (!s->comps || !s->erase || !s->buckets || !s->nodes || !s->big_list) {
            s->failed = 1;
            return -1;
        }
    }
    return 0;
}

static inline int32_t runs_find(int32_t *parent, int32_t x) {
    while (parent[x] != x) {
        parent[x] = parent[parent[x]];          /* path halving */
        x = parent[x];
    }
    return x;
}

static inline void runs_union(RunScratch *s, int32_t a, int32_t b) {
    int32_t ra = runs_find(s->parent, a), rb = runs_find(s->parent, b);
    if (ra == rb) return;
    if (ra > rb) { int32_t t = ra; ra = rb; rb = t; }
    s->parent[rb] = ra;
    if (s->minx[rb] < s->minx[ra]) s->minx[ra] = s->minx[rb];
    if (s->maxx[rb] > s->maxx[ra]) s->maxx[ra] = s->maxx[rb];
    if (s->miny[rb] < s->miny[ra]) s->miny[ra] = s->miny[rb];
    if (s->maxy[rb] > s->maxy[ra]) s->maxy[ra] = s->maxy[rb];
}

static int clean_dots_tile(uint8_t *canvas, int width, int height, int rb,
                                int tile_x0, int tile_y0, int tile_w, int tile_h,
                                int core_x0, int core_y0, int core_x1, int core_y1,
                                int dot_size, int cell_size, RunScratch *sc) {
    /* window ∩ canvas */
    int cx0 = tile_x0 < 0 ? 0 : tile_x0;
    int cx1 = tile_x0 > width - tile_w ? width : tile_x0 + tile_w;
    int cy0 = tile_y0 < 0 ? 0 : tile_y0;
    int cy1 = tile_y0 > height - tile_h ? height : tile_y0 + tile_h;
    if (cx0 >= cx1 || cy0 >= cy1) return 0;

    /* blank-tile early out */
    {
        size_t b0 = (size_t)(cx0 >> 3);
        size_t nbytes = (size_t)((cx1 - 1) >> 3) - b0 + 1;
        int any = 0;
        for (int yy = cy0; yy < cy1 && !any; yy++)
            any = bb_bytes_any(canvas + (size_t)yy * rb + b0, nbytes);
        if (!any) return 0;
    }

    if (runs_scratch_ensure(sc, tile_w, tile_h, cx1 - cx0, cy1 - cy0) != 0) return -1;

    const size_t bstride = ((size_t)tile_w + 63) / 64 * 8;
    const int nw = (int)(bstride / 8);
    uint8_t *bits = sc->bits;
    memset(bits, 0, bstride * (size_t)tile_h);
    const int ly0 = cy0 - tile_y0, ly1 = cy1 - tile_y0;
    for (int ly = ly0; ly < ly1; ly++)
        copy_bits(canvas + (size_t)(tile_y0 + ly) * rb, cx0,
                  bits + (size_t)ly * bstride, cx0 - tile_x0, cx1 - cx0, 0);

    uint16_t *rs = sc->rs, *re = sc->re, *minx = sc->minx, *maxx = sc->maxx;
    uint16_t *miny = sc->miny, *maxy = sc->maxy;
    int32_t *parent = sc->parent, *row_first = sc->row_first;

    /* ---- pass 1: runs per row + union with the previous row (8-connectivity) ---- */
    int32_t nr = 0;
    int pl = 0, ph = 0;                         /* previous row's runs: [pl, ph) */
    for (int ly = 0; ly < tile_h; ly++) {
        const int32_t first = nr;
        row_first[ly] = nr;

        if (ly >= ly0 && ly < ly1) {
            const uint8_t *rowp = bits + (size_t)ly * bstride;
            uint64_t prev = 0;
            int in = 0, start = 0;
            for (int wi = 0; wi < nw; wi++) {
                uint64_t w;
                memcpy(&w, rowp + (size_t)wi * 8, 8);
                w = BB_BSWAP64(w);                                   /* first pixel = bit 63 */
                uint64_t x = w ^ ((w >> 1) | (prev << 63));         /* transitions */
                const int base = wi * 64;
                while (x) {
                    int k = bb_clz64(x);
                    int pos = base + k;
                    x ^= UINT64_C(0x8000000000000000) >> k;
                    if (!in) { start = pos; in = 1; }
                    else {
                        rs[nr] = (uint16_t)start; re[nr] = (uint16_t)pos;
                        parent[nr] = nr;
                        minx[nr] = (uint16_t)start; maxx[nr] = (uint16_t)(pos - 1);
                        miny[nr] = maxy[nr] = (uint16_t)ly;
                        nr++;
                        in = 0;
                    }
                }
                prev = w & 1u;
            }
            if (in) {                                                /* run reaches the window edge */
                int pos = nw * 64;
                rs[nr] = (uint16_t)start; re[nr] = (uint16_t)pos;
                parent[nr] = nr;
                minx[nr] = (uint16_t)start; maxx[nr] = (uint16_t)(pos - 1);
                miny[nr] = maxy[nr] = (uint16_t)ly;
                nr++;
            }
        }

        /* union runs of this row with overlapping/diagonally touching runs of the previous one */
        int i = pl, j = first;
        while (i < ph && j < nr) {
            int ps = rs[i], pe = re[i], cs = rs[j], ce = re[j];
            if (cs <= pe && ps <= ce) runs_union(sc, i, j);
            if (pe < ce) i++;
            else if (ce < pe) j++;
            else { i++; j++; }
        }
        pl = first; ph = nr;
    }
    row_first[tile_h] = nr;
    if (nr == 0) return 0;

    /* ---- components (exact bboxes: all unions are done) ---- */
    memset(sc->comp_of, 0xFF, sizeof(int32_t) * (size_t)nr);        /* -1 */
    int ncomps = 0;
    for (int32_t k = 0; k < nr; k++) {
        int32_t r = runs_find(parent, k);
        if (sc->comp_of[r] >= 0) continue;
        DotComponent *c = &sc->comps[ncomps];
        c->min_x = minx[r]; c->max_x = maxx[r];
        c->min_y = miny[r]; c->max_y = maxy[r];
        c->touches_edge = (c->min_x == 0 || c->min_y == 0 ||
                           c->max_x == tile_w - 1 || c->max_y == tile_h - 1);
        int too_large = (c->max_x - c->min_x + 1) > dot_size ||
                        (c->max_y - c->min_y + 1) > dot_size;
        c->is_small = (!c->touches_edge) && !too_large;
        sc->comp_of[r] = ncomps;
        ncomps++;
        if (ncomps >= MAX_TILE_COMPONENTS) return 0;                 /* bound per-tile work and memory */
    }

    /* ---- which small components are isolated (and in this tile's core)? ---- */
    int node_count = 0, big_count = 0;
    int grid_ok = (build_component_grid(sc->comps, ncomps, cell_size, sc->buckets, sc->nodes,
                                        &node_count, sc->big_list, &big_count) == 0);
    int any_erase = 0;
    for (int i = 0; i < ncomps; i++) {
        sc->erase[i] = 0;
        DotComponent *c = &sc->comps[i];
        if (!c->is_small) continue;
        int cx = tile_x0 + (c->min_x + c->max_x) / 2;
        int cy = tile_y0 + (c->min_y + c->max_y) / 2;
        if (cx < core_x0 || cx >= core_x1 || cy < core_y0 || cy >= core_y1) continue;

        int ex0 = c->min_x - cell_size, ex1 = c->max_x + cell_size;
        int ey0 = c->min_y - cell_size, ey1 = c->max_y + cell_size;
        int has_neighbor = 0;
        if (grid_ok) {
            has_neighbor = has_nearby_component(sc->comps, cell_size, sc->buckets, sc->nodes,
                                                sc->big_list, big_count, i, ex0, ex1, ey0, ey1);
        } else {
            for (int j = 0; j < ncomps && !has_neighbor; j++) {
                if (j == i) continue;
                const DotComponent *o = &sc->comps[j];
                if (o->max_x < ex0 || o->min_x > ex1 || o->max_y < ey0 || o->min_y > ey1) continue;
                has_neighbor = 1;
            }
        }
        if (!has_neighbor) { sc->erase[i] = 1; any_erase = 1; }
    }
    if (!any_erase) return 0;

    /* ---- erase: clear the runs of every flagged component ---- */
    for (int ly = ly0; ly < ly1; ly++) {
        uint8_t *crow = canvas + (size_t)(tile_y0 + ly) * rb;
        for (int32_t k = row_first[ly]; k < row_first[ly + 1]; k++) {
            int cid = sc->comp_of[runs_find(parent, k)];
            if (cid < 0 || !sc->erase[cid]) continue;
            bb_clear_bits(crow, tile_x0 + rs[k], tile_x0 + re[k]);
        }
    }
    return 0;
}

int bb_clean_isolated_dots(uint8_t *canvas, int width, int height,
                                int dot_size, int cell_size) {
    if (!canvas || width <= 0 || height <= 0) return 0;
    const int rb = width / 8 + (width % 8 != 0);
    if ((size_t)height > (size_t)PTRDIFF_MAX / (size_t)rb) return -1;
    if (!bb_bytes_any(canvas, (size_t)rb * (size_t)height)) return 0;
    if (dot_size < 1) dot_size = 1;
    if (dot_size > 512) dot_size = 512;
    if (cell_size < dot_size) cell_size = dot_size;
    if (cell_size > 1024) cell_size = 1024;

    /* Align the windows to packed bytes: pixel-disjoint windows alone can still share a byte. */
    const int halo = (cell_size + dot_size + 7) & ~7;
    const int core_size = halo > 256 ? 2 * halo : 512;
    const int tile_size = core_size + 2 * halo;
    const int nx = 1 + (width - 1) / core_size;
    const int ny = 1 + (height - 1) / core_size;
    int failed = 0;

    int nthreads = 1;
#ifdef _OPENMP
    nthreads = omp_get_max_threads();
    const int64_t max_phase_tiles = (int64_t)((nx + 1) / 2) * ((ny + 1) / 2);
    if (nthreads > max_phase_tiles) nthreads = (int)max_phase_tiles;
#endif
    RunScratch *scratch = (RunScratch*)calloc((size_t)nthreads, sizeof(RunScratch));
    if (!scratch) return -1;

    /* Same-parity cores are at least two strides apart along one axis. With core >= 2*halo,
     * their tile read/write windows cannot overlap. Each parallel loop joins before the next phase. */
    for (int phase = 0; phase < 4 && !failed; phase++) {
        const int px = phase & 1, py = phase >> 1;
        const int phase_nx = (nx + 1 - px) / 2, phase_ny = (ny + 1 - py) / 2;
        const int64_t phase_tiles = (int64_t)phase_nx * phase_ny;
#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic) num_threads(nthreads) if(phase_tiles > 1) reduction(|:failed)
#endif
        for (int64_t t = 0; t < phase_tiles; t++) {
            int tid = 0;
#ifdef _OPENMP
            tid = omp_get_thread_num();
#endif
            const int tx = 2 * (int)(t % phase_nx) + px, ty = 2 * (int)(t / phase_nx) + py;
            const int core_x0 = tx * core_size, core_y0 = ty * core_size;
            const int core_x1 = core_x0 > width - core_size ? width : core_x0 + core_size;
            const int core_y1 = core_y0 > height - core_size ? height : core_y0 + core_size;
            if (clean_dots_tile(canvas, width, height, rb, core_x0 - halo, core_y0 - halo,
                                tile_size, tile_size, core_x0, core_y0, core_x1, core_y1,
                                dot_size, cell_size, &scratch[tid]) != 0) failed = 1;
        }
    }
    for (int i = 0; i < nthreads; i++) runs_scratch_free(&scratch[i]);
    free(scratch);
    return failed ? -1 : 0;
}

void bb_release_thread_caches(void) {
    free(tl_block); tl_block = NULL; tl_block_cap = 0;
    free(tl_inv);   tl_inv = NULL;   tl_inv_cap = 0;
    free(tl_tex);   tl_tex = NULL;   tl_tex_cap = 0;
}
