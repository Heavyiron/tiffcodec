#include "g4.h"
#include "strip_repeat.h"
#include "bitio.h"
#include "mh_tables.h"

#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <limits.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(_MSC_VER)
#include <intrin.h>
#endif

#if defined(__AVX2__)
#include <immintrin.h>
#endif
#if defined(__SSE2__)
#include <emmintrin.h>   /* include-guarded; guarantees SSE2 intrinsics on any -march */
#endif

#define WHITE 0
#define BLACK 1

void g4_init(void) {
    mh_tables_init();
}

/* ================================================================ */
/* bits -> changing elements                                        */
/* ================================================================ */

static inline int g4_clz64(uint64_t x) {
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

static inline uint64_t g4_bswap64(uint64_t v) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_bswap64(v);
#elif defined(_MSC_VER)
    return _byteswap_uint64(v);
#else
    v = ((v & 0x00000000FFFFFFFFull) << 32) | (v >> 32);
    v = ((v & 0x0000FFFF0000FFFFull) << 16) | ((v >> 16) & 0x0000FFFF0000FFFFull);
    v = ((v & 0x00FF00FF00FF00FFull) << 8)  | ((v >> 8)  & 0x00FF00FF00FF00FFull);
    return v;
#endif
}

#if defined(__AVX2__) && defined(__BMI__) && defined(__POPCNT__)
#define G4_DENSE_SCAN 1

static inline uint32_t *g4_write_dense_changes(uint64_t x, int base, uint32_t *out) {
    if (!x) return out;
    uint32_t *end = out + _mm_popcnt_u64(x);
    /* The next word or the three row sentinels overwrite any excess stores. */
    do {
        unsigned k0 = _tzcnt_u64(x);
        x = _blsr_u64(x);
        unsigned k1 = _tzcnt_u64(x);
        x = _blsr_u64(x);
        unsigned k2 = _tzcnt_u64(x);
        x = _blsr_u64(x);
        unsigned k3 = _tzcnt_u64(x);
        x = _blsr_u64(x);
        out[0] = (uint32_t)base + k0;
        out[1] = (uint32_t)base + k1;
        out[2] = (uint32_t)base + k2;
        out[3] = (uint32_t)base + k3;
        out += 4;
    } while (out < end);
    return end;
}
#else
#define G4_DENSE_SCAN 0
#endif

/*
 * Row -> changing elements.
 *
 * w holds 64 pixels MSB-first (first pixel = bit 63). Pixel k differs from its
 * predecessor iff bit (63-k) of  x = w ^ ((w >> 1) | prev<<63)  is set, where
 * prev is the last pixel of the previous word (0 = white at the row start). Set
 * bits are visited with clz and cleared highest-first, so a run costs a couple of
 * cycles instead of a table lookup per byte, and solid words fall out as x == 0
 * with no special case. The tail word is zero-padded and its pad positions masked
 * off (the padding bits of the last byte are never looked at).
 *
 * Two independent 64-pixel words are processed per iteration when both the row
 * and the pixel budget allow it (128 pixels / 16 bytes per loop). This halves
 * the loop-control overhead on dense rows where the 32-byte all-white skip
 * does not fire. Output is identical to the previous single-word version.
 */
static inline size_t bits_to_changes(const uint8_t *restrict row,
                                     int width,
                                     uint32_t *restrict cur, int dense) {
#if !G4_DENSE_SCAN
    (void)dense;
#endif
    size_t ncur = 0;
    const int row_bytes = (width + 7) >> 3;
    uint64_t prev = 0;
    int base = 0;
    int i = 0;

    while (base < width) {
        /* Long white runs (the common case on scans): skip 32 bytes at a time. */
#if defined(__AVX2__)
        if (prev == 0) {
            while (width - base >= 256) {
                __m256i v = _mm256_loadu_si256((const __m256i *)(row + i));
                if (!_mm256_testz_si256(v, v))
                    break;
                i += 32;
                base += 256;
            }
            if (base == width)
                break;
        }
#else
        if (prev == 0 && i + 32 <= row_bytes && width - base >= 256) {
            uint64_t a, b, c, d;
            memcpy(&a, row + i, 8);
            memcpy(&b, row + i + 8, 8);
            memcpy(&c, row + i + 16, 8);
            memcpy(&d, row + i + 24, 8);
            if ((a | b | c | d) == 0) {
                i += 32;
                base += 256;
                continue;
            }
        }
#endif

        /* Two 64-pixel words per iteration. */
        if (i + 16 <= row_bytes && base + 128 <= width) {
#if G4_DENSE_SCAN
            if (dense) {
                const __m128i nib = _mm_setr_epi8(0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15);
                const __m128i mask = _mm_set1_epi8(15);
                __m128i w = _mm_loadu_si128((const __m128i *)(row + i));
                __m128i lo = _mm_shuffle_epi8(nib, _mm_and_si128(w, mask));
                __m128i hi = _mm_shuffle_epi8(nib, _mm_and_si128(_mm_srli_epi16(w, 4), mask));
                w = _mm_or_si128(_mm_slli_epi16(lo, 4), hi);
                uint64_t w1 = (uint64_t)_mm_cvtsi128_si64(w);
                uint64_t w2 = (uint64_t)_mm_extract_epi64(w, 1);
                uint32_t *out = g4_write_dense_changes(w1 ^ ((w1 << 1) | prev), base, cur + ncur);
                ncur = (size_t)(g4_write_dense_changes(w2 ^ ((w2 << 1) | (w1 >> 63)), base + 64, out) - cur);
                prev = w2 >> 63;
                base += 128;
                i += 16;
                continue;
            }
#endif
            uint64_t w1, w2;
            memcpy(&w1, row + i, 8);
            memcpy(&w2, row + i + 8, 8);
            w1 = g4_bswap64(w1);
            w2 = g4_bswap64(w2);

            uint64_t x1 = w1 ^ ((w1 >> 1) | (prev << 63));
            uint64_t x2 = w2 ^ ((w2 >> 1) | ((w1 & 1u) << 63));

            while (x1) {
                int k = g4_clz64(x1);
                cur[ncur++] = (uint32_t)(base + k);
                x1 ^= UINT64_C(0x8000000000000000) >> k;
            }
            while (x2) {
                int k = g4_clz64(x2);
                cur[ncur++] = (uint32_t)(base + 64 + k);
                x2 ^= UINT64_C(0x8000000000000000) >> k;
            }

            prev = w2 & 1u;
            base += 128;
            i += 16;
            continue;
        }

        /* Single 64-bit word (last full word, or tail). */
        uint64_t w;
        if (i + 8 <= row_bytes) {
            memcpy(&w, row + i, 8);
        } else {
            w = 0;
            memcpy(&w, row + i, (size_t)(row_bytes - i));
        }
        w = g4_bswap64(w);

        int valid = width - base;
        uint64_t x = w ^ ((w >> 1) | (prev << 63));
        if (valid < 64)
            x &= ~(UINT64_MAX >> valid);      /* keep the top `valid` pixels */

        while (x) {
            int k = g4_clz64(x);
            cur[ncur++] = (uint32_t)(base + k);
            x ^= UINT64_C(0x8000000000000000) >> k;
        }

        /* last VALID pixel of this word (equals bit 0 only for a full word) */
        prev = (valid >= 64) ? (w & 1u) : ((w >> (64 - valid)) & 1u);
        base += 64;
        i += 8;
    }

    return ncur;
}

/* ================================================================ */
/* Dynamic output buffer                                            */
/* ================================================================ */

typedef struct {
    uint8_t *data;
    size_t cap;
} DynBuf;

static void dynbuf_ensure(DynBuf *d, BitWriter *bw, size_t min_free) {
    if (bw->overflow)
        return;

    if (d->cap < bw->byte_pos) {
        bw->overflow = 1;
        return;
    }

    if (d->cap - bw->byte_pos >= min_free)
        return;

    size_t newcap = d->cap ? d->cap : 4096;

    while (newcap - bw->byte_pos < min_free) {
        if (newcap > SIZE_MAX / 2) {
            bw->overflow = 1;
            return;
        }
        newcap *= 2;
    }

    uint8_t *p = (uint8_t*)realloc(d->data, newcap);
    if (!p) {
        bw->overflow = 1;
        return;
    }

    d->data = p;
    d->cap = newcap;
    bw->buf = p;
    bw->cap = newcap;
}

/* ================================================================ */
/* Compressor                                                       */
/* ================================================================ */

/* Worst-case output bytes for encoding one row, used as a single up-front
 * reservation so the inner loop can use the unchecked bw_putbits_fast().
 *
 * Every loop iteration consumes at least one changing element of cur (V/H)
 * or skips at least two of ref (pass), so iterations <= ncur + nref + 1.
 * One iteration emits at most 53 bits (H mode: 3 + 2 runs * (13 makeup +
 * 12 terminating)) = 7 bytes, plus 12 bits per 2560-pixel extension
 * makeup; the runs partition the row, so those total <= width/2560 codes.
 * +64 covers the pending accumulator bits and the 8-byte slack the 64-bit
 * store in bw_putbits_fast needs. */
static inline size_t g4_row_reserve(int ncur, int nref, int width) {
    return ((size_t)ncur + (size_t)nref + 2u) * 8u
         + ((size_t)width / 2560u + 1u) * 2u + 64u;
}

/*
 * ref[] and cur[] each carry THREE trailing sentinels equal to `width` (set by
 * g4_encode_core), so b1/b2/a1 lookups need no bounds checks, and two loop-invariant
 * facts replace the old rescans:
 *   - color == (cur_idx & 1) always (V flips colour and advances cur_idx by one, H
 *     keeps colour and advances by two, PASS changes neither), so no colour variable;
 *   - cur[cur_idx] > a0 always, so the old "skip cur elements <= a0" loop was a no-op.
 * Output is byte-identical to the previous implementation.
 */
static void encode_row(BitWriter *restrict bw,
                       DynBuf *restrict db,
                       const uint32_t *restrict ref, int nref,
                       const uint32_t *restrict cur, int ncur,
                       int width) {
    /*
     * Very common fast case: current line is all white and the reference
     * line is also all white. Encode as a single V0.
     */
    if (ncur == 0 && nref == 0) {
        dynbuf_ensure(db, bw, 16);
        if (!bw->overflow)
            bw_putbits(bw, 1, 1);   /* V0: "1" */
        return;
    }

    dynbuf_ensure(db, bw, g4_row_reserve(ncur, nref, width));
    if (bw->overflow)
        return;

    /* code | (len << 3): one table load per V code instead of two. */
    static const uint8_t v_info[7] = {2 | (7 << 3), 2 | (6 << 3), 2 | (3 << 3),
                                      1 | (1 << 3), 3 | (3 << 3), 3 | (6 << 3),
                                      3 | (7 << 3)};

    int a0 = -1;
    int ri = 0;          /* first ref element > a0 */
    int ci = 0;          /* cur index of a1; colour == (ci & 1) */

    while (a0 < width) {
        while ((int)ref[ri] <= a0)
            ri++;

        int color = ci & 1;
        int bi = ri + ((ri ^ color) & 1);       /* b1 must change TO the opposite colour */

        int b1 = (int)ref[bi];
        int b2 = (int)ref[bi + 1];
        int a1 = (int)cur[ci];

        /*
         * Branch layout matters more than the decision logic here: on dense
         * photos ~85% of loop iterations take the V path, so V is the inline
         * fall-through and PASS/H are marked unlikely (GCC moves them
         * out-of-line, keeping the hot loop free of extra jumps and of
         * stack spills for ci/a0).
         */
        if (__builtin_expect(b2 < a1, 0)) {
            bw_putbits_fast(bw, 1, 4);          /* PASS: "0001" */
            a0 = b2;
            continue;
        }

        int delta = a1 - b1;

        if (__builtin_expect((unsigned)(delta + 3) > 6u, 0)) {
            int start = (a0 < 0) ? 0 : a0;
            int a2 = (int)cur[ci + 1];
            int run1 = a1 - start;
            int run2 = a2 - a1;

            if ((run1 | run2) < 64) {
                /* "001" + both terminating codes in ONE bit-writer call (<= 27 bits). */
                uint32_t c1 = mh_term_code[color][run1];
                uint32_t c2 = mh_term_code[color ^ 1][run2];
                int l1 = mh_term_bits[color][run1];
                int l2 = mh_term_bits[color ^ 1][run2];
                bw_putbits_fast(bw, (1u << (l1 + l2)) | (c1 << l2) | c2, 3 + l1 + l2);
            } else {
                bw_putbits_fast(bw, 1, 3);      /* H: "001" */
                mh_encode_run(bw, color, run1);
                mh_encode_run(bw, color ^ 1, run2);
            }

            a0 = a2;
            ci += 2;
            continue;
        }

        /* V: hot path, straight-line. */
        unsigned vi = v_info[delta + 3];
        bw_putbits_fast(bw, vi & 7u, (int)(vi >> 3));
        a0 = a1;
        ci++;
    }
}

/* Emits `count` V0 codes ("1" bits). An identical row costs exactly
 * nref + 1 of them: every changing element matches the reference one,
 * plus the closing V0 at the end of the line.
 *
 * After aligning to a byte boundary, whole bytes are emitted with memset
 * instead of one bw_putbits per 32 bits -- on scanned pages a long run of
 * identical rows used to be the single most expensive part of encoding. */
static void emit_ones(BitWriter *bw, DynBuf *db, size_t count) {
    if (count == 0)
        return;

    /* Align to the next byte boundary (0..7 bits). */
    if (bw->nbits > 0) {
        int pad = 8 - bw->nbits;
        if ((size_t)pad > count)
            pad = (int)count;
        bw_putbits(bw, (1u << pad) - 1u, pad);
        count -= (size_t)pad;
        if (bw->overflow || count == 0)
            return;
    }

    /* Byte-aligned bulk write of 0xFF. */
    while (count >= 8) {
        size_t bytes = count >> 3;
        if (bytes > 4096)
            bytes = 4096;

        dynbuf_ensure(db, bw, bytes + 8);
        if (bw->overflow)
            return;

        memset(bw->buf + bw->byte_pos, 0xFF, bytes);
        bw->byte_pos += bytes;
        count -= bytes << 3;
    }

    if (count > 0)
        bw_putbits(bw, (1u << count) - 1u, (int)count);
}

/* True iff every one of the first n bytes at p equals ch.  Broadcast-constant
 * compares with eight independent streams (AVX2, else SSE2), exiting on the
 * first mismatching vector -- plain memory bandwidth, unlike a per-row memcmp.
 * The scan is DRAM-bound on cold strips; eight streams beat the old four by
 * ~2-4% end-to-end (min-of-rounds A/B, python/tiffcodec_v3 vs g4base).
 * T0 prefetch measured NEGATIVE in the same harness (extra streams only). */
static int g4_all_eq(const uint8_t *p, size_t n, uint8_t ch) {
#if defined(__AVX2__)
    const __m256i tgt = _mm256_set1_epi8((char)ch);
    size_t i = 0;
    for (; i + 256 <= n; i += 256) {
        __m256i a0 = _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(p + i)),      tgt);
        __m256i a1 = _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(p + i + 32)), tgt);
        __m256i a2 = _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(p + i + 64)), tgt);
        __m256i a3 = _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(p + i + 96)), tgt);
        __m256i a4 = _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(p + i + 128)), tgt);
        __m256i a5 = _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(p + i + 160)), tgt);
        __m256i a6 = _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(p + i + 192)), tgt);
        __m256i a7 = _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(p + i + 224)), tgt);
        __m256i m0 = _mm256_and_si256(a0, a1);
        __m256i m1 = _mm256_and_si256(a2, a3);
        __m256i m2 = _mm256_and_si256(a4, a5);
        __m256i m3 = _mm256_and_si256(a6, a7);
        if ((unsigned)_mm256_movemask_epi8(_mm256_and_si256(_mm256_and_si256(m0, m1),
                                                            _mm256_and_si256(m2, m3))) != 0xFFFFFFFFu)
            return 0;
    }
    for (; i + 32 <= n; i += 32) {
        __m256i acc = _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(p + i)), tgt);
        if ((unsigned)_mm256_movemask_epi8(acc) != 0xFFFFFFFFu)
            return 0;
    }
    for (; i < n; i++)
        if (p[i] != ch)
            return 0;
    return 1;
#elif defined(__SSE2__)
    const __m128i tgt = _mm_set1_epi8((char)ch);
    size_t i = 0;
    for (; i + 128 <= n; i += 128) {
        __m128i a0 = _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(p + i)),      tgt);
        __m128i a1 = _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(p + i + 16)), tgt);
        __m128i a2 = _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(p + i + 32)), tgt);
        __m128i a3 = _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(p + i + 48)), tgt);
        __m128i a4 = _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(p + i + 64)), tgt);
        __m128i a5 = _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(p + i + 80)), tgt);
        __m128i a6 = _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(p + i + 96)), tgt);
        __m128i a7 = _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(p + i + 112)), tgt);
        __m128i m0 = _mm_and_si128(a0, a1);
        __m128i m1 = _mm_and_si128(a2, a3);
        __m128i m2 = _mm_and_si128(a4, a5);
        __m128i m3 = _mm_and_si128(a6, a7);
        if ((unsigned)_mm_movemask_epi8(_mm_and_si128(_mm_and_si128(m0, m1),
                                                      _mm_and_si128(m2, m3))) != 0xFFFFu)
            return 0;
    }
    for (; i + 16 <= n; i += 16) {
        __m128i acc = _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(p + i)), tgt);
        if ((unsigned)_mm_movemask_epi8(acc) != 0xFFFFu)
            return 0;
    }
    for (; i < n; i++)
        if (p[i] != ch)
            return 0;
    return 1;
#else
    for (size_t i = 0; i < n; i++)
        if (p[i] != ch)
            return 0;
    return 1;
#endif
}

/* Encodes `height` rows into db (growing it as needed). On success returns
 * 0 and sets *final_len; db->data stays owned by the caller either way
 * (it may have been realloc'd, db is kept up to date). */
static int g4_encode_core(const uint8_t *pixels, int width, int height,
                          DynBuf *db, uint32_t *ref, uint32_t *cur,
                          size_t *final_len) {
    int row_bytes = (width + 7) / 8;

    BitWriter bw;
    bw_init(&bw, db->data, db->cap);

    int nref = 0;
    ref[0] = ref[1] = ref[2] = (uint32_t)width;     /* all-white reference line */

    /* Whole-strip uniformity: if every byte equals pixels[0], every row is
     * identical to the previous one, so the loop below takes the memcmp branch
     * for rows 1..height-1 anyway; skip those per-row compares. The check
     * exits early on the first mismatch, so non-uniform strips pay almost
     * nothing, and the fast branch can never fire unless rows truly repeat. */
    const size_t npix = (size_t)row_bytes * (size_t)height;
    const int uni = height > 1 && g4_all_eq(pixels + 1, npix - 1, pixels[0]);

    for (int y = 0; y < height; y++) {
        const uint8_t *row = pixels + (size_t)y * row_bytes;

        /* Row identical to the previous one (very common in scans: vertical
         * rules, solid bands, form lines): every element codes as V0, and
         * ref/cur stay valid as they are -- skip change extraction. */
        if (y > 0 && (uni || memcmp(row, row - row_bytes, (size_t)row_bytes) == 0)) {
            emit_ones(&bw, db, (size_t)nref + 1);
            if (bw.overflow)
                break;
            continue;
        }

        /* The reference row gives a density estimate without scanning the input twice. */
        size_t ncur = bits_to_changes(row, width, cur, G4_DENSE_SCAN && nref > width / 32);
        cur[ncur] = cur[ncur + 1] = cur[ncur + 2] = (uint32_t)width;   /* sentinels */

        encode_row(&bw, db, ref, nref, cur, (int)ncur, width);
        if (bw.overflow)
            break;

        uint32_t *tmp = ref;
        ref = cur;
        cur = tmp;

        nref = (int)ncur;
    }

    if (!bw.overflow)
        dynbuf_ensure(db, &bw, 16);
    bw_flush(&bw);

    if (bw.overflow)
        return -1;

    *final_len = bw_size(&bw);
    return 0;
}

static size_t g4_initial_cap(int width, int height) {
    size_t raw = (size_t)((width + 7) / 8) * (size_t)height;

    /* G4 for scanned documents is usually much smaller than raw;
     * dynbuf_ensure() grows the buffer if needed. */
    size_t init_cap = raw / 8 + 4096;
    if (init_cap < 16384)
        init_cap = 16384;
    if (init_cap > ((size_t)4u << 20))
        init_cap = ((size_t)4u << 20);
    return init_cap;
}

/* Per-thread encoder context for the strip compressor: ref/cur transition
 * buffers plus ONE persistent output scratch buffer reused across all of a
 * thread's strips. Previously every strip malloc'd (up to 4 MB) and
 * realloc-shrunk its own output buffer, so each strip paid fresh-page
 * faults; the scratch stays warm and only the exact-size result is
 * copied out. */
typedef struct {
    uint32_t *ref;
    uint32_t *cur;
    DynBuf    db;
} G4Ctx;

static int g4_ctx_init(G4Ctx *c, size_t trans_bytes) {
    c->ref = (uint32_t*)malloc(trans_bytes);
    c->cur = (uint32_t*)malloc(trans_bytes);
    c->db.data = NULL;
    c->db.cap = 0;
    return (c->ref && c->cur) ? 0 : -1;
}

static void g4_ctx_free(G4Ctx *c) {
    free(c->ref);
    free(c->cur);
    free(c->db.data);
    c->ref = c->cur = NULL;
    c->db.data = NULL;
    c->db.cap = 0;
}

static int g4_encode_strip_scratch(const uint8_t *pixels, int width, int height,
                                   G4Ctx *c, size_t *len) {
    if (!c->ref || !c->cur)
        return -1;

    if (!c->db.data) {
        c->db.cap = g4_initial_cap(width, height);
        c->db.data = (uint8_t*)malloc(c->db.cap);
        if (!c->db.data) {
            c->db.cap = 0;
            return -1;
        }
    }

    return g4_encode_core(pixels, width, height, &c->db, c->ref, c->cur, len);
}

static int g4_encode_strip_ctx(const uint8_t *pixels, int width, int height,
                               G4Ctx *c, uint8_t **out, size_t *out_len) {
    size_t len;
    if (g4_encode_strip_scratch(pixels, width, height, c, &len) != 0)
        return -1;

    uint8_t *p = (uint8_t*)malloc(len ? len : 1);
    if (!p)
        return -1;

    memcpy(p, c->db.data, len);
    *out = p;
    *out_len = len;
    return 0;
}

/* Thread-local scratch for the single-strip entry point.  A 4 MB strip used
 * to malloc+free ~1.1 MB of ref/cur/db per call (plus a shrink-realloc of the
 * output); with thousands of small strips that churn is pure CRT overhead.
 * The scratch is grow-only and stays warm; only the exact-size result is
 * copied into a caller-owned malloc.  Memory left behind by a thread that
 * exits is reclaimed at process exit (bounded by thread count). */
#if defined(_MSC_VER)
#define G4_TLS __declspec(thread)
#elif defined(__GNUC__)
#define G4_TLS __thread
#else
#define G4_TLS
#endif

static G4_TLS uint32_t *g4_tls_ref = NULL;
static G4_TLS uint32_t *g4_tls_cur = NULL;
static G4_TLS size_t    g4_tls_trans_n = 0;
static G4_TLS uint8_t  *g4_tls_db = NULL;
static G4_TLS size_t    g4_tls_db_cap = 0;

int g4_compress(const uint8_t *pixels, int width, int height,
                uint8_t **out, size_t *out_len) {
    if (width <= 0 || height <= 0 || !pixels || !out || !out_len)
        return -1;

    g4_init();

    size_t trans_n = (size_t)width + 4;   /* +3 sentinels, see encode_row */
    if (trans_n > SIZE_MAX / sizeof(uint32_t))
        return -1;

    if (g4_tls_trans_n < trans_n) {
        uint32_t *r = (uint32_t*)malloc(sizeof(uint32_t) * trans_n);
        uint32_t *c = (uint32_t*)malloc(sizeof(uint32_t) * trans_n);
        if (!r || !c) {
            free(r);
            free(c);
            return -1;
        }
        free(g4_tls_ref);
        free(g4_tls_cur);
        g4_tls_ref = r;
        g4_tls_cur = c;
        g4_tls_trans_n = trans_n;
    }

    size_t need = g4_initial_cap(width, height);
    if (!g4_tls_db || g4_tls_db_cap < need) {
        uint8_t *d = (uint8_t*)realloc(g4_tls_db, need);
        if (!d)
            return -1;
        g4_tls_db = d;
        g4_tls_db_cap = need;
    }

    DynBuf db;
    db.data = g4_tls_db;
    db.cap  = g4_tls_db_cap;

    size_t final_len = 0;
    if (g4_encode_core(pixels, width, height, &db, g4_tls_ref, g4_tls_cur,
                       &final_len) != 0) {
        g4_tls_db = db.data;      /* may have been realloc'd while growing */
        g4_tls_db_cap = db.cap;
        return -1;
    }
    g4_tls_db = db.data;
    g4_tls_db_cap = db.cap;

    uint8_t *p = (uint8_t*)malloc(final_len ? final_len : 1);
    if (!p)
        return -1;
    memcpy(p, db.data, final_len);
    *out = p;
    *out_len = final_len;
    return 0;
}

/* ================================================================ */
/* Strip-level parallel compression                                 */
/* ================================================================ */

typedef struct {
    uint8_t *data;
    size_t len;
    int ok;
} G4StripBuf;

static int g4_compress_one_strip(const uint8_t *pixels, int width, int height,
                                 size_t trans_bytes, uint8_t **out, size_t *out_len,
                                 uint32_t **strip_offsets, uint32_t **strip_byte_counts,
                                 int *n_strips_out) {
    G4Ctx ctx;
    size_t len;
    if (g4_ctx_init(&ctx, trans_bytes) != 0 ||
        g4_encode_strip_scratch(pixels, width, height, &ctx, &len) != 0 ||
        len > (size_t)UINT32_MAX - 1u) {
        g4_ctx_free(&ctx);
        return -1;
    }

    uint32_t *offs = (uint32_t*)malloc(sizeof(*offs));
    uint32_t *counts = (uint32_t*)malloc(sizeof(*counts));
    if (!offs || !counts) {
        free(offs);
        free(counts);
        g4_ctx_free(&ctx);
        return -1;
    }

    size_t padded = len + (len & 1u);
    uint8_t *buf = ctx.db.data;
    /* g4_encode_core reserves space for the flush and the alignment byte. */
    if (len & 1u)
        buf[len] = 0;
    uint8_t *p = (uint8_t*)realloc(buf, padded ? padded : 1);
    if (p)
        buf = p;
    ctx.db.data = NULL;
    g4_ctx_free(&ctx);

    *offs = 0;
    *counts = (uint32_t)len;
    *out = buf;
    *out_len = padded;
    *strip_offsets = offs;
    *strip_byte_counts = counts;
    *n_strips_out = 1;
    return 0;
}

/* Strip-size policy used by the C# G4 writer via tc_g4_suggest_rows_per_strip.
 *
 * Fixed 4 MB strips leave a mid-size image with only a handful of strips, so
 * with N threads some sit idle (a 20 MB page = 5 strips). G4 strips are
 * self-contained -- the reference line resets to white -- so smaller strips
 * cost only the first row of each strip (a few dozen bytes against >=256 KB
 * of raw data) and, as a bonus, give the strip-parallel DECODER the same
 * parallelism. Policy:
 *   - nthreads <= 1, or <= 1 MB total (below the OpenMP gate): as few strips
 *     as before
 *     (<= 4 MB each) -- best ratio, nothing to balance;
 *   - otherwise aim for 4 strips per thread (dynamic scheduling evens out
 *     the uneven per-strip cost), never below 256 KB or above 4 MB of raw
 *     pixels per strip. */
#define G4_STRIP_MAX_BYTES ((size_t)4u << 20)
#define G4_STRIP_MIN_BYTES ((size_t)256u << 10)

int g4_suggest_rows_per_strip(int width, int height, int nthreads) {
    if (width <= 0 || height <= 0)
        return 1;

    size_t rb  = ((size_t)width + 7) / 8;
    size_t raw = rb * (size_t)height;

    size_t max_rows = G4_STRIP_MAX_BYTES / rb;
    if (max_rows < 1) max_rows = 1;

    size_t rows = max_rows;

    if (nthreads > 1 && raw > ((size_t)1 << 20)) {
        size_t target = (size_t)nthreads * 4u;
        size_t min_rows = G4_STRIP_MIN_BYTES / rb;
        if (min_rows < 1) min_rows = 1;

        rows = ((size_t)height + target - 1) / target;
        if (rows < min_rows) rows = min_rows;
        if (rows > max_rows) rows = max_rows;
    }

    if (rows > (size_t)height) rows = (size_t)height;
    return (int)rows;
}

int g4_compress_strips_parallel_ex(const uint8_t *pixels, int width, int height,
                                   int rows_per_strip,
                                   uint8_t **out, size_t *out_len,
                                   uint32_t **strip_offsets,
                                   uint32_t **strip_byte_counts,
                                   int *n_strips_out,
                                   int nthreads) {
    if (!pixels || !out || !out_len || !strip_offsets || !strip_byte_counts || !n_strips_out)
        return -1;

    if (width <= 0 || height <= 0 || rows_per_strip <= 0)
        return -1;

    g4_init();

    int row_bytes = (width + 7) / 8;
    if (row_bytes <= 0)
        return -1;

    if ((size_t)height > SIZE_MAX / (size_t)row_bytes)
        return -1;

    size_t ns64 = ((size_t)height + (size_t)rows_per_strip - 1) / (size_t)rows_per_strip;
    if (ns64 == 0 || ns64 > (size_t)INT_MAX)
        return -1;

    int n_strips = (int)ns64;

    size_t trans_n = (size_t)width + 4;   /* +3 sentinels, see encode_row */
    if (trans_n > SIZE_MAX / sizeof(uint32_t))
        return -1;

    size_t trans_bytes = sizeof(uint32_t) * trans_n;
    if (n_strips == 1)
        return g4_compress_one_strip(pixels, width, height, trans_bytes, out, out_len,
                                     strip_offsets, strip_byte_counts, n_strips_out);

    if ((size_t)n_strips > SIZE_MAX / sizeof(G4StripBuf))
        return -1;

    G4StripBuf *strips = (G4StripBuf*)calloc((size_t)n_strips, sizeof(G4StripBuf));
    if (!strips)
        return -1;

    /* Below this total input size, spinning up an OMP team (thread wake,
     * per-thread ref/cur mallocs, dynamic-schedule bookkeeping) costs more
     * than it saves -- there just isn't enough work per strip to amortize
     * it, and with few strips some threads may get nothing to do anyway.
     * Same 1<<20-byte threshold bb_invert() already uses in bitblit.c for
     * an identical worth-it-to-parallelize decision; falls through to the
     * plain sequential loop below exactly like the n_strips<=1 case. */
    size_t total_raw_bytes = (size_t)row_bytes * (size_t)height;
    (void)total_raw_bytes;
    (void)nthreads;

#ifdef _OPENMP
    if (n_strips > 1 && total_raw_bytes > (1u << 20) &&
        (nthreads > 1 || (nthreads <= 0 && omp_get_max_threads() > 1))) {
        /* nthreads <= 0: inherit the caller's OpenMP width. A caller that
         * runs this as the ONLY heavy job (export) can ask for more than
         * its per-call default without touching global OMP state. */
        int nt = (nthreads > 0) ? nthreads : omp_get_max_threads();
        if (nt > n_strips) nt = n_strips;
        if (nt < 1) nt = 1;

        #pragma omp parallel num_threads(nt)
        {
            G4Ctx ctx;
            int have_ctx = (g4_ctx_init(&ctx, trans_bytes) == 0);

            #pragma omp for schedule(dynamic)
            for (int s = 0; s < n_strips; s++) {
                if (!have_ctx) {
                    strips[s].data = NULL;
                    strips[s].len = 0;
                    strips[s].ok = 0;
                    continue;
                }

                int y0 = s * rows_per_strip;
                int h = rows_per_strip;

                if (h > height - y0)
                    h = height - y0;

                const uint8_t *src = pixels + (size_t)y0 * row_bytes;

                uint8_t *data = NULL;
                size_t len = 0;

                int rc = g4_encode_strip_ctx(src, width, h, &ctx, &data, &len);

                strips[s].data = data;
                strips[s].len = len;
                strips[s].ok = (rc == 0);
            }

            g4_ctx_free(&ctx);
        }
    } else
#endif
    {
        G4Ctx ctx;

        if (g4_ctx_init(&ctx, trans_bytes) != 0) {
            g4_ctx_free(&ctx);
            free(strips);
            return -1;
        }

        for (int s = 0; s < n_strips; s++) {
            int y0 = s * rows_per_strip;
            int h = rows_per_strip;

            if (h > height - y0)
                h = height - y0;

            const uint8_t *src = pixels + (size_t)y0 * row_bytes;

            uint8_t *data = NULL;
            size_t len = 0;

            int rc = g4_encode_strip_ctx(src, width, h, &ctx, &data, &len);

            strips[s].data = data;
            strips[s].len = len;
            strips[s].ok = (rc == 0);
        }

        g4_ctx_free(&ctx);
    }

    size_t total = 0;
    int failed = 0;

    for (int i = 0; i < n_strips; i++) {
        if (!strips[i].ok) {
            failed = 1;
            break;
        }

        if (strips[i].len > (size_t)UINT32_MAX) {
            failed = 1;
            break;
        }

        /* Keep strip offsets even-aligned, as TIFF commonly expects. */
        size_t padded = (strips[i].len + 1) & ~(size_t)1;

        if (padded > SIZE_MAX - total) {
            failed = 1;
            break;
        }

        total += padded;
    }

    if (failed) {
        for (int i = 0; i < n_strips; i++)
            free(strips[i].data);
        free(strips);
        return -1;
    }

    if (total > (size_t)UINT32_MAX) {
        for (int i = 0; i < n_strips; i++)
            free(strips[i].data);
        free(strips);
        return -1;
    }

    uint8_t *buf = (uint8_t*)malloc(total ? total : 1);
    uint32_t *offs = (uint32_t*)malloc(sizeof(uint32_t) * (size_t)n_strips);
    uint32_t *counts = (uint32_t*)malloc(sizeof(uint32_t) * (size_t)n_strips);

    if (!buf || !offs || !counts) {
        free(buf);
        free(offs);
        free(counts);

        for (int i = 0; i < n_strips; i++)
            free(strips[i].data);

        free(strips);
        return -1;
    }

    size_t pos = 0;

    for (int i = 0; i < n_strips; i++) {
        offs[i] = (uint32_t)pos;
        counts[i] = (uint32_t)strips[i].len;

        if (strips[i].len > 0)
            memcpy(buf + pos, strips[i].data, strips[i].len);

        /* Zero the even-alignment pad byte: it used to be whatever the
         * malloc'd buffer happened to contain (uninitialized heap bytes
         * written into the output file, non-deterministic output). */
        if (strips[i].len & 1)
            buf[pos + strips[i].len] = 0;

        pos += (strips[i].len + 1) & ~(size_t)1;
        free(strips[i].data);
    }

    free(strips);

    *out = buf;
    *out_len = pos;
    *strip_offsets = offs;
    *strip_byte_counts = counts;
    *n_strips_out = n_strips;

    return 0;
}

/* ================================================================ */
/* Decompressor                                                     */
/* ================================================================ */

/* Sets pixels [c, end) in a packed MSB-first row with at most two edge-mask ORs and one
 * memset for the middle -- the old version looped bit by bit up to the next byte boundary,
 * which on halftone (runs of a few pixels) was about half of the whole G4 decode time. */
static inline void g4_set_bits(uint8_t *row, int c, int end) {
    int b0 = c >> 3, b1 = (end - 1) >> 3;
    uint8_t m0 = (uint8_t)(0xFFu >> (c & 7));
    uint8_t m1 = (uint8_t)(0xFFu << (7 - ((end - 1) & 7)));

    if (b0 == b1) {
        row[b0] |= (uint8_t)(m0 & m1);
    } else {
        row[b0] |= m0;
        if (b1 - b0 > 1)
            memset(row + b0 + 1, 0xFF, (size_t)(b1 - b0 - 1));
        row[b1] |= m1;
    }
}

/* Paints [c, end) (end > c). Runs of up to 56 pixels are one 64-bit read-modify-write (a bit run is a
 * mask of `len` ones shifted into place), so there is no per-byte branching: on halftone, runs are 1-3
 * bytes long and the byte-count branches of g4_set_bits mispredict constantly. Long runs and the last 8
 * bytes of a row fall back to g4_set_bits, so nothing outside the row is touched. */
static inline void g4_paint(uint8_t *row, int c, int end, int rb) {
    int len = end - c, b0 = c >> 3;
    if (BW_LIKELY((unsigned)(len - 1) < 56u && b0 + 8 <= rb)) {
        uint64_t w;
        memcpy(&w, row + b0, 8);
        w = BW_BSWAP64(w);
        w |= ((~(uint64_t)0) >> (64 - len)) << (64 - len - (c & 7));
        w = BW_BSWAP64(w);
        memcpy(row + b0, &w, 8);
    } else {
        g4_set_bits(row, c, end);
    }
}

/* The reference has three width sentinels. Colour is the parity of the
 * emitted transitions. PASS moves the cursor without closing the open run.
 * Keep the scalar path for row ends, truncated codes and closely spaced
 * transitions where the second vertical would use another reference. */
static int decode_row(BitReader *restrict br, const uint32_t *restrict ref,
                      uint32_t *restrict cur_out, int width, int rb,
                      uint8_t *restrict row) {
    int a0 = -1;
    int color = WHITE;
    int ref_idx = 0;
    int ncur = 0;
    int run_start = 0;   /* start of the open run == last emitted boundary */

    while (a0 < width) {
        while ((int)ref[ref_idx] <= a0)
            ref_idx++;

        int bi = ref_idx + ((ref_idx ^ color) & 1);
        int b1 = (int)ref[bi];

        /* Two vertical codes return to the original colour. The second
         * reference is bi+1 only if the first boundary skips the preceding
         * opposite-colour transition and stops strictly before the next. */
        unsigned pair = mh_vertical_pair[br_peekbits(br, MH_PAIR_BITS)];
        if (pair && BW_LIKELY(((int)(pair & 15) <= br->nbits) & (ncur < width) & (b1 < width))) {
            int p = b1 + ((int)((pair >> 4) & 7) - 3);
            int next = (int)ref[bi+1];
            if (BW_LIKELY(((unsigned)p < (unsigned)next) & ((bi == ref_idx) | ((int)ref[ref_idx] <= p)))) {
                int q = next + ((int)(pair >> 8) - 3);
                if (q < 0) q = 0;
                if (q > width) q = width;
                br->acc <<= pair & 15;
                br->nbits -= pair & 15;
                cur_out[ncur++] = (uint32_t)p;
                cur_out[ncur++] = (uint32_t)q;
                int left = color ? run_start : p, right = color ? p : q;
                if (right > left) g4_paint(row, left, right, rb);
                /* Advance exactly as the two scalar searches would. */
                ref_idx = bi + ((p >= b1) | (q >= b1)) * (1 + (q >= next));
                a0 = run_start = q;
                continue;
            }
        }
        MHModeDecodeEntry entry = mh_mode_decode_tbl[br_peekbits(br, MODE_DECODE_BITS)];
        if (BW_UNLIKELY(entry.kind == MODE_INVALID || entry.bits > br->nbits))
            return -1;

        br->acc <<= entry.bits;
        br->nbits -= entry.bits;
        G4Mode m = (G4Mode)entry.kind;

        if (m == MODE_PASS) {
            int b2 = (int)ref[bi + 1];
            a0 = b2;
        } else if (m == MODE_HORIZONTAL) {
            int start = (a0 < 0) ? 0 : a0;

            int run1 = mh_decode_run(br, color);
            int run2 = mh_decode_run(br, color ^ 1);

            if (run1 < 0 || run2 < 0)
                return -1;

            int a1 = run1 > width - start ? width : start + run1;
            int a2 = run2 > width - a1 ? width : a1 + run2;

            if (BW_UNLIKELY(ncur + 2 > width + 1))
                return -1;

            cur_out[ncur++] = (uint32_t)a1;
            cur_out[ncur++] = (uint32_t)a2;

            if (color == BLACK) {
                if (a1 > run_start)
                    g4_paint(row, run_start, a1, rb);
            } else {
                if (a2 > a1)
                    g4_paint(row, a1, a2, rb);
            }

            run_start = a2;
            a0 = a2;
        } else {
            ref_idx = (entry.delta >= 0 && (int)ref[ref_idx] <= b1) ? bi + 1 : ref_idx;
            int a1 = b1 + entry.delta;
            if (a1 < 0) a1 = 0;
            if (a1 > width) a1 = width;
            if (BW_UNLIKELY(ncur + 1 > width + 1))
                return -1;
            cur_out[ncur++] = (uint32_t)a1;
            if (color == BLACK && a1 > run_start)
                g4_paint(row, run_start, a1, rb);
            run_start = a1;
            a0 = a1;
            color ^= 1;
        }
    }

    /* Trailing run to width. A valid stream always closes the line with a
     * V/H boundary at width (run_start == width then, nothing to do), but
     * a corrupt one can end the row on a PASS that jumps a0 onto the width
     * sentinel, leaving the open run unclosed -- the old changes_to_bits
     * painted it via its final pseudo-entry, so do the same here. */
    if (color == BLACK && width > run_start)
        g4_paint(row, run_start, width, rb);

    return ncur;
}

static int g4_decompress_internal(const uint8_t *data, size_t data_len,
                                  int width, int height, uint8_t *out,
                                  uint32_t *ref, uint32_t *cur) {
    int row_bytes = (width + 7) / 8;

    BitReader br;
    br_init(&br, data, data_len);

    /* all-white reference line + the three sentinels decode_row relies on */
    ref[0] = ref[1] = ref[2] = (uint32_t)width;
    int prev_solid_black = 0;

    int y;
    for (y = 0; y < height; y++) {
        uint8_t *row = out + (size_t)y * row_bytes;

        /* Solid black repeating: V0 V0 (TWO "1" bits) -- a0=-1 -> b1=0, then
         * a0=0 -> b1=width. ref already holds [0, width, ...], so no swap and
         * no sentinel rewrite are needed: the new line has identical transitions. */
        if (prev_solid_black && br_peekbits(&br, 2) == 3u) {
            br_consume(&br, 2);
            memset(row, 0xFF, (size_t)row_bytes);
            if (width & 7)
                row[row_bytes - 1] &= (uint8_t)(0xFFu << (8 - (width & 7)));
            continue;
        }

        /* Solid white repeating: a single V0 against an all-white reference. */
        if (ref[0] == (uint32_t)width && (br_peekbits(&br, 1) & 1u)) {
            br_consume(&br, 1);
            memset(row, 0x00, (size_t)row_bytes);
            continue;
        }

        memset(row, 0, (size_t)row_bytes);

        int ncur = decode_row(&br, ref, cur, width, row_bytes, row);
        if (ncur < 0)
            break;

        cur[ncur] = cur[ncur + 1] = cur[ncur + 2] = (uint32_t)width;
        prev_solid_black = (cur[0] == 0 && cur[1] == (uint32_t)width);

        uint32_t *tmp = ref;
        ref = cur;
        cur = tmp;
    }
    if (y < height)
        memset(out + (size_t)y * row_bytes, 0, (size_t)(height - y) * row_bytes);
    return y;
}

/* Kept out of line on purpose. With -flto the whole decoder (decode_row -> g4_decompress_internal ->
 * this wrapper) used to be inlined into the OpenMP-outlined strip loop, and G4 decode then ran 25-35%
 * slower (≈240 vs ≈330 MB/s on a 32k x 35k halftone page) than without LTO: the hot loop is
 * register-starved and sensitive to the surrounding context. */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
static int g4_decode_strip_safe(const uint8_t *sd, size_t sl, int width, int h,
                                uint8_t *dst, uint32_t *ref, uint32_t *cur) {

    return g4_decompress_internal(sd, sl, width, h, dst, ref, cur);
}

#if defined(__GNUC__) || defined(__clang__)
#define G4_TLS __thread
#elif defined(_MSC_VER)
#define G4_TLS __declspec(thread)
#else
#define G4_TLS _Thread_local
#endif

/* Bound retained scratch per thread; wider pages use temporary storage. */
#define G4_TRANS_TLS_N (32768u + 4u)
static G4_TLS uint32_t g4_trans_tls[2 * G4_TRANS_TLS_N];

static uint32_t *g4_trans_acquire(size_t n) {
    return n <= G4_TRANS_TLS_N ? g4_trans_tls : (uint32_t *)malloc(2 * n * sizeof(uint32_t));
}

static void g4_trans_release(uint32_t *scratch, size_t n) {
    if (n > G4_TRANS_TLS_N) free(scratch);
}

int g4_decompress_prefix(const uint8_t *data, size_t data_len,
                         int width, int height, uint8_t *out) {
    if (width <= 0 || height <= 0 || !data || !out)
        return -1;

    g4_init();

    size_t trans_n = (size_t)width + 4;   /* +3 sentinels, see encode_row */
    if (trans_n > SIZE_MAX / (2 * sizeof(uint32_t)))
        return -1;

    uint32_t *scratch = g4_trans_acquire(trans_n);
    if (!scratch)
        return -1;

    int rows_done = g4_decompress_internal(data, data_len, width, height, out, scratch, scratch + trans_n);
    g4_trans_release(scratch, trans_n);

    return rows_done;
}

int g4_decompress(const uint8_t *data, size_t data_len,
                  int width, int height, uint8_t *out) {
    return g4_decompress_prefix(data, data_len, width, height, out) == height ? 0 : -1;
}

/* ================================================================ */
/* Strip-level parallel decompression                               */
/* ================================================================ */

int g4_decompress_strips(const uint8_t *filedata, size_t file_size,
                         const uint32_t *strip_offsets, const uint32_t *strip_byte_counts,
                         int n_strips, int rows_per_strip, int width, int height,
                         uint8_t *out, int *failed_strip) {
    if (failed_strip)
        *failed_strip = -1;

    if (!filedata || !strip_offsets || !strip_byte_counts || !out)
        return -1;

    if (n_strips < 0 || width <= 0 || height < 0)
        return -1;

    if (height == 0)
        return 0;

    g4_init();

    int row_bytes = (width + 7) / 8;
    if (row_bytes <= 0)
        return -1;

    if ((size_t)height > SIZE_MAX / (size_t)row_bytes)
        return -1;

    size_t total_out = (size_t)row_bytes * (size_t)height;

    if (rows_per_strip <= 0) {
        memset(out, 0, total_out);
        if (failed_strip)
            *failed_strip = 0;
        return -1;
    }

    size_t alloc_n = (n_strips > 0) ? (size_t)n_strips : 1;

    if (alloc_n > SIZE_MAX / (3 * sizeof(int)))
        return -1;

    int *strip_y0 = (int *)malloc(3 * sizeof(int) * alloc_n);
    if (!strip_y0)
        return -1;
    int *strip_h = strip_y0 + alloc_n;
    int *strip_valid = strip_h + alloc_n;

    int actual = 0;
    int y = 0;

    for (int i = 0; i < n_strips && y < height; i++) {
        int h = rows_per_strip;

        if (h > height - y)
            h = height - y;

        if (h <= 0)
            break;

        strip_y0[actual] = y;
        strip_h[actual] = h;
        actual++;

        y += h;
    }

    if (y < height) {
        memset(out + (size_t)y * row_bytes, 0,
               ((size_t)height - y) * (size_t)row_bytes);
    }

#ifdef _OPENMP
    /* Compressed bytes approximate decode work; large output still benefits from
     * parallel writes even when the input is almost entirely solid. */
    size_t parallel_bytes_left = 24u * 1024u;
#endif
    for (int i = 0; i < actual; i++) {
        size_t off = strip_offsets[i];
        size_t cnt = strip_byte_counts[i];

        strip_valid[i] = !(off > file_size || cnt > file_size - off);
#ifdef _OPENMP
        if (strip_valid[i])
            parallel_bytes_left -= cnt < parallel_bytes_left ? cnt : parallel_bytes_left;
#endif
    }

    size_t trans_n = (size_t)width + 4;   /* +3 sentinels, see encode_row */
    if (trans_n > SIZE_MAX / (2 * sizeof(uint32_t))) {
        free(strip_y0);
        return -1;
    }

    int fail_idx = -1;

#ifdef _OPENMP
    int max_threads = omp_get_max_threads();

    if (actual > 1 && max_threads > 1 &&
        (parallel_bytes_left == 0 || total_out >= ((size_t)4 << 20))) {
        int nt = max_threads;

        if (nt > actual)
            nt = actual;

        if (nt < 1)
            nt = 1;

        #pragma omp parallel num_threads(nt)
        {
            uint32_t *scratch = g4_trans_acquire(trans_n);

            int local_fail = -1;

            TCStripRepeat repeat = {0};
            #pragma omp for schedule(dynamic)
            for (int i = 0; i < actual; i++) {
                uint8_t *dst = out + (size_t)strip_y0[i] * row_bytes;
                size_t cap = (size_t)row_bytes * (size_t)strip_h[i];

                int rows_done = 0;

                if (!scratch || !strip_valid[i]) {
                    memset(dst, 0, cap);
                    rows_done = 0;
                } else {
                    const uint8_t *sd = filedata + strip_offsets[i];
                    size_t sl = strip_byte_counts[i];

                    if (tc_strip_repeat(&repeat, sd, sl, dst, cap)) continue;
                    rows_done = g4_decode_strip_safe(sd, sl, width, strip_h[i], dst, scratch, scratch + trans_n);
                    if (rows_done == strip_h[i])
                        tc_strip_remember(&repeat, sd, sl, dst, cap, total_out);
                }

                if (rows_done < strip_h[i] && (local_fail < 0 || i < local_fail))
                    local_fail = i;
            }

            tc_strip_finish(&repeat);
            g4_trans_release(scratch, trans_n);

            if (local_fail != -1) {
                #pragma omp critical
                {
                    if (fail_idx < 0 || local_fail < fail_idx)
                        fail_idx = local_fail;
                }
            }
        }
    } else
#endif
    {
        uint32_t *scratch = g4_trans_acquire(trans_n);
        if (!scratch) {
            free(strip_y0);
            return -1;
        }

        TCStripRepeat repeat = {0};
        int seq_fail_idx = -1;

        for (int i = 0; i < actual; i++) {
            uint8_t *dst = out + (size_t)strip_y0[i] * row_bytes;
            size_t cap = (size_t)row_bytes * (size_t)strip_h[i];

            int rows_done;

            if (!strip_valid[i]) {
                memset(dst, 0, cap);
                rows_done = 0;
            } else {
                const uint8_t *sd = filedata + strip_offsets[i];
                size_t sl = strip_byte_counts[i];

                if (tc_strip_repeat(&repeat, sd, sl, dst, cap)) continue;
                rows_done = g4_decode_strip_safe(sd, sl, width, strip_h[i], dst, scratch, scratch + trans_n);
                if (rows_done == strip_h[i])
                    tc_strip_remember(&repeat, sd, sl, dst, cap, total_out);
            }

            if (rows_done < strip_h[i] && seq_fail_idx < 0)
                seq_fail_idx = i;
        }

        tc_strip_finish(&repeat);
        g4_trans_release(scratch, trans_n);

        if (seq_fail_idx >= 0 && fail_idx < 0)
            fail_idx = seq_fail_idx;
    }

    free(strip_y0);

    if (fail_idx < 0 && y < height) {
        if (failed_strip)
            *failed_strip = actual;
        return -1;
    }

    if (fail_idx >= 0) {
        if (failed_strip)
            *failed_strip = (fail_idx < actual) ? fail_idx : -1;
        return -1;
    }

    return 0;
}
