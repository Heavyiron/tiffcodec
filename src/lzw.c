/* TIFF LZW, MSB first. Choose a decoder per strip by its expansion ratio. */
#include "lzw.h"
#include "strip_repeat.h"
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <limits.h>
#ifdef _OPENMP
#include <omp.h>
#endif

/* AVX2 builds still use 16-byte copies in the dense decoder. */
#if defined(__AVX2__)
#include <immintrin.h>
#define LZ_SSE2 1
#elif defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <emmintrin.h>
#define LZ_SSE2 1
#endif
#if defined(_MSC_VER)
#include <intrin.h>
#endif

#if defined(__GNUC__) || defined(__clang__)
#define LZ_INLINE    static inline __attribute__((always_inline))
#define LZ_NOINLINE  static __attribute__((noinline))
#define LZ_LIKELY(x)   __builtin_expect(!!(x), 1)
#define LZ_UNLIKELY(x) __builtin_expect(!!(x), 0)
#define LZ_BSWAP32(x)  __builtin_bswap32(x)
#define LZ_BSWAP64(x)  __builtin_bswap64(x)
LZ_INLINE unsigned lz_ctz32(uint32_t x) { return (unsigned)__builtin_ctz(x); }
#else
#define LZ_INLINE    static __forceinline
#define LZ_NOINLINE  static __declspec(noinline)
#define LZ_LIKELY(x)   (x)
#define LZ_UNLIKELY(x) (x)
#define LZ_BSWAP32(x)  _byteswap_ulong(x)
#define LZ_BSWAP64(x)  _byteswap_uint64(x)
LZ_INLINE unsigned lz_ctz32(uint32_t x) { unsigned long i; _BitScanForward(&i, x); return (unsigned)i; }
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#define LZ_RESTRICT __restrict
#else
#define LZ_RESTRICT restrict
#endif

/* ---- one vector register: 32 bytes on AVX2, else 16 ---- */
#if defined(__AVX2__)
#define VEC 32
typedef __m256i vec_t;
LZ_INLINE vec_t v_load(const uint8_t *p) { return _mm256_loadu_si256((const __m256i *)p); }
LZ_INLINE void v_store(uint8_t *p, vec_t v) { _mm256_storeu_si256((__m256i *)p, v); }
LZ_INLINE vec_t v_fill(unsigned b) { return _mm256_set1_epi8((char)b); }
/* bit k set when byte k differs */
LZ_INLINE uint32_t v_diff(vec_t a, vec_t b) { return ~(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(a, b)); }
#elif defined(LZ_SSE2)
#define VEC 16
typedef __m128i vec_t;
LZ_INLINE vec_t v_load(const uint8_t *p) { return _mm_loadu_si128((const __m128i *)p); }
LZ_INLINE void v_store(uint8_t *p, vec_t v) { _mm_storeu_si128((__m128i *)p, v); }
LZ_INLINE vec_t v_fill(unsigned b) { return _mm_set1_epi8((char)b); }
LZ_INLINE uint32_t v_diff(vec_t a, vec_t b) { return 0xFFFFu ^ (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(a, b)); }
#else
#define VEC 16
typedef struct { uint8_t b[VEC]; } vec_t;
LZ_INLINE vec_t v_load(const uint8_t *p) { vec_t v; memcpy(v.b, p, VEC); return v; }
LZ_INLINE void v_store(uint8_t *p, vec_t v) { memcpy(p, v.b, VEC); }
LZ_INLINE vec_t v_fill(unsigned b) { vec_t v; memset(v.b, (int)b, VEC); return v; }
LZ_INLINE uint32_t v_diff(vec_t a, vec_t b) {
    uint32_t m = 0;
    for (int k = 0; k < VEC; k++) m |= (uint32_t)(a.b[k] != b.b[k]) << k;
    return m;
}
#endif

#define CODE_CLEAR 256u
#define CODE_EOI   257u
#define CODE_FIRST 258u
#define CODE_FULL  4094u                    /* encoder restarts the table here */
#define ENTRIES    (4096u - CODE_FIRST)     /* codes that can name a dictionary string */

/* Standard sparse entries hold output offsets. For very long runs, pack
 * position << 9 | mixed << 8 | first byte to enable direct SIMD fills. */
#ifndef LZW_FILL_RATIO
#define LZW_FILL_RATIO 128
#endif

#define TAG_MIXED 0x100u                    /* string holds more than one byte value */

enum { END_EOI, END_FULL, END_OVERFLOW, END_SHORT, END_BAD };

typedef struct {
    uint64_t bit;       /* stream position after the last consumed code */
    size_t   got;       /* bytes written */
    size_t   n;         /* data codes since the last CLEAR */
    unsigned width;
    int      end;
} DecState;

LZ_INLINE unsigned read_code(const uint8_t *p, uint64_t bit, unsigned width) {
    uint32_t v;
    memcpy(&v, p + (size_t)(bit >> 3), 4);
    return (unsigned)((LZ_BSWAP32(v) << (bit & 7)) >> (32 - width));
}

LZ_INLINE void dec_run_core(const uint8_t *data, size_t len, uint8_t *out, size_t cap,
                         unsigned early, DecState *st, int fill_runs) {
    uint32_t dict[ENTRIES + 2];
    uint8_t tail[24];
    const uint8_t *in = data;
    uint8_t *op = out, *seg = out;
    uint8_t *const oend = out + cap;
    uint64_t bit = 0, tail_bits = 0;
    size_t tail_from = 0;
    int in_tail = 0, end = END_SHORT;
    unsigned width = 9;
    size_t n = 0;                           /* data codes since CLEAR */
    size_t edge = 512u - 257u - early;      /* value of n at which width grows */

    for (;;) {
        /* Keep the eight-byte refill boundary shared with the EOI probe. */
        if (!in_tail && (size_t)(bit >> 3) + 8 > len) {
            tail_from = (size_t)(bit >> 3);
            memset(tail, 0, sizeof tail);
            memcpy(tail, data + tail_from, len - tail_from);
            in = tail;
            tail_bits = (uint64_t)(len - tail_from) * 8;
            bit &= 7;
            in_tail = 1;
        }
        size_t run;
        if (!in_tail)
            run = (size_t)((((uint64_t)len - 7) * 8 - bit + width - 1) / width);
        else
            run = tail_bits > bit ? (size_t)((tail_bits - bit) / width) : 0;
        if (!run) break;
        if (width < 12 && run > edge - n) run = edge - n;
        /* A table period fits in 23 position bits. After code 4095 only
         * a control code is allowed before starting another period. */
        if (LZ_UNLIKELY(n > ENTRIES)) {
            const unsigned ctrl = read_code(in, bit, width);
            if (ctrl != CODE_CLEAR && ctrl != CODE_EOI) { end = END_BAD; goto done; }
            run = 1;
        } else if (run > ENTRIES + 1 - n) {
            run = ENTRIES + 1 - n;
        }
        /* Four codes fit in a 64-bit window even at bit offset seven.
         * Do not cross a width change. CLEAR discards the unused codes.
         * The fill loop is dominated by stores, so keep it scalar here. */
        while (run) {
            const unsigned count = !fill_runs && run >= 4 ? 4 : 1;
            run -= count;
            uint64_t bits = 0;
            if (!fill_runs) {
                memcpy(&bits, in + (bit >> 3), 8);
                bits = LZ_BSWAP64(bits) << (bit & 7);
            }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
            for (unsigned j = 0; j < count; ++j) {
                const unsigned code = fill_runs ? read_code(in, bit, width)
                                                : (unsigned)(bits >> (64 - width));
                bits <<= width;
                bit += width;
                const size_t slot = n;
                const size_t i = (size_t)code - CODE_FIRST;     /* wraps below 258 */
                const uint32_t at = (uint32_t)(op - seg) << (fill_runs ? 9 : 0);

                if (LZ_LIKELY(i < n)) {
                    /* Only KwKwK lacks a final byte in the output history. */
                    const int self = i + 1 == slot;
                    const uint32_t e0 = dict[i];
                    const uint32_t tag0 = fill_runs ? (e0 & 0x1FFu) : 0;
                    if (!fill_runs) dict[slot] = at;
                    const uint32_t e1 = (fill_runs && self) ? (at | tag0) : dict[i + 1];
                    const unsigned shift = fill_runs ? 9 : 0;
                    const size_t sl = (size_t)((e1 >> shift) - (e0 >> shift)) + 1;
                    const uint32_t tag = fill_runs
                        ? tag0 | ((((e1 ^ tag0) & 0xFFu) + 0xFFu) & TAG_MIXED) : 0;
                    if (fill_runs) dict[slot] = at | tag;
                    const uint8_t *s = seg + (e0 >> shift);
                    const size_t room = (size_t)(oend - op);
                    if (LZ_LIKELY(sl + VEC <= room)) {

                        /* The slack check bounds the last full vector. For KwKwK
                         * the last byte is fixed up after the copy. */
                        if (LZ_LIKELY(sl <= VEC)) {
                            v_store(op, v_load(s));
                        } else if (fill_runs && !(tag & TAG_MIXED)) {
                            const vec_t v = v_fill(tag);
                            for (size_t k = 0; k < sl; k += VEC) v_store(op + k, v);
                        } else {
                            for (size_t k = 0; k < sl; k += VEC) v_store(op + k, v_load(s + k));
                        }
                        if (LZ_UNLIKELY(self)) op[sl - 1] = fill_runs ? (uint8_t)e1 : s[0];
                        op += sl;
                        n++;
                    } else {
                        const size_t w = sl < room ? sl : room;
                        if (self && w == sl) {
                            memcpy(op, s, sl - 1);
                            op[sl - 1] = s[0];
                        } else {
                            memcpy(op, s, w);
                        }
                        op += w;
                        n++;
                        if (w < sl) { end = END_OVERFLOW; goto done; }
                        if (op == oend) goto full;
                    }
                } else if (LZ_LIKELY(code < 256)) {
                    dict[slot] = fill_runs ? at | code : at;
                    *op++ = (uint8_t)code;
                    n++;
                    if (op == oend) goto full;
                } else if (code == CODE_CLEAR) {
                    n = 0;
                    width = 9;
                    edge = 512u - 257u - early;
                    seg = op;
                    run = 0;
                    break;
                } else {
                    end = code == CODE_EOI ? END_EOI : END_BAD;
                    goto done;
                }
            }
        }

        if (width < 12 && n == edge) {
            width++;
            edge = ((size_t)1 << width) - 257u - early;
        }
    }
    goto done;
full:
    end = END_FULL;
    if (width < 12 && n == edge) width++;
done:
    st->bit = (uint64_t)tail_from * 8 + bit;
    st->got = (size_t)(op - out);
    st->n = n;
    st->width = width;
    st->end = end;
}

LZ_NOINLINE void dec_run(const uint8_t *data, size_t len, uint8_t *out, size_t cap,
                         unsigned early, DecState *st) {
    /* Compile both loops with a constant flag. No per-code mode branch. */
    if (len && cap / len >= LZW_FILL_RATIO)
        dec_run_core(data, len, out, cap, early, st, 1);
    else
        dec_run_core(data, len, out, cap, early, st, 0);
}

static int dec_terminated(const uint8_t *data, size_t len, const DecState *st, unsigned early) {
    const uint64_t total = (uint64_t)len * 8;
    uint64_t bit = st->bit;
    unsigned width = st->width;
    size_t n = st->n;
    for (;;) {
        uint8_t w[8] = {0};
        const size_t from = (size_t)(bit >> 3);
        memcpy(w, data + from, len - from < 8 ? len - from : 8);
        if (bit + width <= total) {
            const unsigned code = read_code(w, bit & 7, width);
            if (code == CODE_EOI) return 1;
            if (code == CODE_CLEAR) { bit += width; width = 9; n = 0; continue; }
        }

        const uint64_t left = total - bit;
        const size_t next_code = n ? CODE_FIRST + n - 1 : CODE_FIRST;
        if (width > 9 && next_code == ((size_t)1 << (width - 1)) - early &&
            left >= width - 1 && left <= width + 6) {
            uint64_t v;
            memcpy(&v, w, 8);
            v = LZ_BSWAP64(v) << (bit & 7);
            return (v >> (65 - width)) == CODE_EOI && (v << (width - 1)) == 0;
        }
        return 0;
    }
}

static int64_t dec_prefix_sparse(const uint8_t *data, size_t len, uint8_t *out, size_t cap,
                                 int early_change, size_t *produced) {
    const unsigned early = early_change != 0;
    DecState st;
    dec_run(data, len, out, cap, early, &st);
    if (produced) *produced = st.got;
    if (st.end == END_EOI || (st.end == END_FULL && dec_terminated(data, len, &st, early)))
        return (int64_t)st.got;
    return -1;
}

#define TAB_SIZE 4096u                  /* codes are 12 bits; one more slot as a sink */
#define SHORT    16u                    /* strings copied by one vector move */

#define LZ_ROW(h) h+0,h+1,h+2,h+3,h+4,h+5,h+6,h+7,h+8,h+9,h+10,h+11,h+12,h+13,h+14,h+15
static const uint8_t lit_bytes[256 + SHORT] = {
    LZ_ROW(0x00), LZ_ROW(0x10), LZ_ROW(0x20), LZ_ROW(0x30), LZ_ROW(0x40), LZ_ROW(0x50),
    LZ_ROW(0x60), LZ_ROW(0x70), LZ_ROW(0x80), LZ_ROW(0x90), LZ_ROW(0xA0), LZ_ROW(0xB0),
    LZ_ROW(0xC0), LZ_ROW(0xD0), LZ_ROW(0xE0), LZ_ROW(0xF0)
};

LZ_INLINE void copy16(uint8_t *d, const uint8_t *s) {
#if defined(__AVX2__) || defined(LZ_SSE2)
    _mm_storeu_si128((__m128i *)d, _mm_loadu_si128((const __m128i *)s));
#else
    uint8_t t[16];
    memcpy(t, s, 16);
    memcpy(d, t, 16);
#endif
}

/* Low 16 bits store length. Use only after checking that all addresses
 * of this strip and the static literal table fit the upper 48-bit field. */
LZ_INLINE uint64_t entry_of(const uint8_t *s, size_t n) {
    return ((uint64_t)(uintptr_t)s << 16) | n;
}
LZ_INLINE const uint8_t *entry_src(uint64_t e) {
    return (const uint8_t *)(uintptr_t)(e >> 16);
}

typedef struct {
    uint64_t tab[TAB_SIZE + 1];
    const uint8_t *in;
    uint8_t *oend;
    /* loop state between runs */
    uint8_t *op;
    uint8_t *run;                       /* last string known to be one byte value */
    uint64_t bit;
    uint64_t next;                      /* previous string plus one byte, not yet stored */
    size_t top;                         /* code the next string completes; 0: none yet */
} Dec;

enum { RUN_MORE, RUN_CLEAR, RUN_END };

/* Decodes `count` codes of one width. `width` is a constant in every instance,
 * so the shifts are immediates and the loop needs few registers. */
LZ_INLINE int dec_codes(Dec *d, const unsigned width, size_t count, int *end) {
    const uint8_t *const in = d->in;
    uint8_t *const oend = d->oend;
    uint8_t *op = d->op;
    uint64_t bit = d->bit, next = d->next;
    size_t top = d->top;
    int rc = RUN_MORE;

    do {
        const unsigned code = read_code(in, bit, width);
        bit += width;
        const size_t room = (size_t)(oend - op);
        size_t n, w;

        if (LZ_LIKELY(code < top)) {
            const uint64_t e = d->tab[code];
            n = (uint16_t)e;
            w = n;
            const uint8_t *s = entry_src(e);
            /* s + n <= op here, except literals, which live in lit_bytes. */
            if (LZ_LIKELY(n - 1 < SHORT && room >= SHORT)) {
                copy16(op, s);
            } else if (n > SHORT && n <= room) {
                if (n <= 2 * SHORT && room >= 2 * SHORT) {
                    copy16(op, s);
                    copy16(op + SHORT, s + SHORT);
                } else {
                    memcpy(op, s, n);
                }
            } else if (n) {             /* last few bytes of the output */
                if (w > room) w = room;
                memcpy(op, s, w);
            } else {                    /* CLEAR or EOI */
                if (code == CODE_EOI) {
                    *end = END_EOI;
                    rc = RUN_END;
                } else {
                    rc = RUN_CLEAR;
                }
                break;
            }
        } else {
            if (code != top) {
                *end = END_BAD;
                rc = RUN_END;
                break;
            }
            /* The string being defined right now: the previous one plus its own
             * first byte, i.e. the source runs into the destination. */
            n = (uint16_t)next;
            w = n <= room ? n : room;
            const uint8_t *s = entry_src(next);
            if (n == 2 || s == d->run) {
                /* grown from a single byte: a run, fill it without reading */
                memset(op, s[0], w);
                d->run = op;
            } else {
                memcpy(op, s, w < n ? w : n - 1);
                if (w == n) op[n - 1] = s[0];
            }
        }

        d->tab[top] = next;
        next = entry_of(op, n + 1);
        top += top < TAB_SIZE;      /* parks on the sink once the table is full */
        op += w;
        if (LZ_UNLIKELY(op == oend)) {
            *end = w < n ? END_OVERFLOW : END_FULL;
            rc = RUN_END;
            break;
        }
    } while (--count);

    d->op = op;
    d->bit = bit;
    d->next = next;
    d->top = top;
    return rc;
}

/* Out of line on purpose: keeps the hot loop's register allocation independent
 * of the callers under -flto. */
LZ_NOINLINE void dense_run(const uint8_t *data, size_t len, uint8_t *out, size_t cap,
                         unsigned early, DecState *st) {
    Dec d;
    uint8_t tail[24];
    uint64_t tail_bits = 0;
    size_t tail_from = 0;
    int in_tail = 0, end = END_SHORT;
    unsigned width = 9;

    d.in = data;
    d.op = out;
    d.oend = out + cap;
    d.run = NULL;
    d.bit = 0;
    d.next = 0;
    d.top = 0;
    for (unsigned c = 0; c < 256; c++) d.tab[c] = entry_of(lit_bytes + c, 1);
    d.tab[CODE_CLEAR] = d.tab[CODE_EOI] = 0;

    while (d.op < d.oend) {
        /* The last 7 bytes are decoded from a zero-padded copy, so the inner
         * loop never checks the input. */
        if (!in_tail && (size_t)(d.bit >> 3) + 8 > len) {
            tail_from = (size_t)(d.bit >> 3);
            memset(tail, 0, sizeof tail);
            memcpy(tail, data + tail_from, len - tail_from);
            d.in = tail;
            tail_bits = (uint64_t)(len - tail_from) * 8;
            d.bit &= 7;
            in_tail = 1;
        }
        size_t count;                   /* codes readable without input checks */
        if (!in_tail)
            count = (size_t)((((uint64_t)len - 7) * 8 - d.bit + width - 1) / width);
        else
            count = tail_bits > d.bit ? (size_t)((tail_bits - d.bit) / width) : 0;
        if (!count)
            break;

        if (!d.top) {                   /* first code after CLEAR: a literal */
            const unsigned code = read_code(d.in, d.bit, width);
            d.bit += width;
            if (code < 256) {
                d.next = entry_of(d.op, 2);
                *d.op++ = (uint8_t)code;
                d.top = CODE_FIRST;
            } else if (code != CODE_CLEAR) {
                end = code == CODE_EOI ? END_EOI : END_BAD;
                goto done;
            }
            continue;
        }
        if (width < 12) {               /* codes left at this width */
            const size_t left = ((size_t)1 << width) - early - d.top;
            if (count > left) count = left;
        }

        int rc;
        switch (width) {
        case 9:  rc = dec_codes(&d, 9, count, &end); break;
        case 10: rc = dec_codes(&d, 10, count, &end); break;
        case 11: rc = dec_codes(&d, 11, count, &end); break;
        default: rc = dec_codes(&d, 12, count, &end); break;
        }
        if (rc == RUN_END)
            goto done;
        if (rc == RUN_CLEAR) {
            d.top = 0;
            width = 9;
        } else if (width < 12 && d.top == ((size_t)1 << width) - early) {
            width++;
        }
    }
    if (d.op == d.oend) end = END_FULL;

done:
    if (end == END_FULL && width < 12 && d.top == ((size_t)1 << width) - early)
        width++;
    st->bit = (uint64_t)tail_from * 8 + d.bit;
    st->got = (size_t)(d.op - out);
    st->n = d.top ? d.top - 257 : 0;
    st->width = width;
    st->end = end;
}


static int64_t dec_dense(const uint8_t *data, size_t len, uint8_t *out, size_t cap,
                         int early_change, size_t *produced) {
    const unsigned early = early_change != 0;
    DecState st;
    if ((((uint64_t)(uintptr_t)(out + cap - 1) |
          (uint64_t)(uintptr_t)(lit_bytes + 255)) >> 48) != 0)
        dec_run(data, len, out, cap, early, &st);
    else
        dense_run(data, len, out, cap, early, &st);
    if (!produced && st.got) return (int64_t)st.got;
    if (produced) *produced = st.got;
    if (st.end == END_EOI || (st.end == END_FULL && dec_terminated(data, len, &st, early)))
        return (int64_t)st.got;
    return -1;
}

/* Use the compact dictionary for long runs. Set to 0 to force it. */
#ifndef LZW_SPARSE_RATIO
#define LZW_SPARSE_RATIO 4
#endif

int64_t lzw_decompress_prefix(const uint8_t *data, size_t len, uint8_t *out, size_t cap,
                              int early_change, size_t *produced) {
    if (produced) *produced = 0;
    if (!data || (!out && cap) || len > PTRDIFF_MAX || cap > PTRDIFF_MAX || cap > UINT32_MAX)
        return -1;
    if (!cap) return 0;
    if (LZW_SPARSE_RATIO == 0 || (len && cap / len >= (size_t)LZW_SPARSE_RATIO))
        return dec_prefix_sparse(data, len, out, cap, early_change, produced);
    size_t got = 0;
    const int64_t r = dec_dense(data, len, out, cap, early_change, &got);
    if (produced) *produced = got;
    return r;
}

int64_t lzw_decompress_ex(const uint8_t *data, size_t len, uint8_t *out, size_t out_cap,
                          int early_change) {
    if (!data || (!out && out_cap) || len > PTRDIFF_MAX || out_cap > PTRDIFF_MAX || out_cap > UINT32_MAX)
        return -1;
    if (!out_cap) return 0;
    if (LZW_SPARSE_RATIO == 0 || (len && out_cap / len >= (size_t)LZW_SPARSE_RATIO)) {
        DecState st;
        dec_run(data, len, out, out_cap, early_change != 0, &st);
        return (st.got || st.end == END_EOI) ? (int64_t)st.got : -1;
    }
    /* Inline the count-only variant without preview bookkeeping. */
    return dec_dense(data, len, out, out_cap, early_change, NULL);
}

/* Strip decoding. */

/* Retry short strips with the alternate width rule, then zero-pad. */
static size_t dec_strip(const uint8_t *data, size_t len, uint8_t *dst, size_t cap,
                        int early_change, uint8_t **alt, size_t alt_cap) {
    const int64_t n = lzw_decompress_ex(data, len, dst, cap, early_change);
    size_t got = n > 0 ? (size_t)n : 0;
    if (LZ_UNLIKELY(got < cap)) {
        if (len && (*alt || (*alt = (uint8_t *)malloc(alt_cap)) != NULL)) {
            size_t other = 0;
            (void)lzw_decompress_prefix(data, len, *alt, cap, !early_change, &other);
            if (other > got) {
                memcpy(dst, *alt, other);
                got = other;
            }
        }
        memset(dst + got, 0, cap - got);
    }
    return got;
}

int lzw_decompress_one_strip(const uint8_t *filedata, size_t file_size,
                             uint32_t strip_offset, uint32_t strip_byte_count,
                             int width, int rows, uint8_t *out,
                             int early_change, uint8_t *scratch) {
    if (!filedata || !out || width <= 0 || rows <= 0) return -1;
    const size_t rb = ((size_t)width + 7) / 8;
    if ((size_t)rows > (size_t)PTRDIFF_MAX / rb) return -1;
    const size_t cap = rb * (size_t)rows;
    if (strip_offset > file_size || strip_byte_count > file_size - strip_offset) {
        memset(out, 0, cap);
        return -1;
    }
    uint8_t *alt = scratch;
    const size_t got = dec_strip(filedata + strip_offset, strip_byte_count, out, cap,
                                 early_change, &alt, cap);
    if (alt != scratch) free(alt);

    return got == cap ? 0 : -1;
}


int lzw_decompress_strips(const uint8_t *filedata, size_t file_size,
                          const uint32_t *strip_offsets, const uint32_t *strip_byte_counts,
                          int n_strips, int rows_per_strip, int width, int height,
                          uint8_t *out, int early_change, int *failed_strip) {
    if (failed_strip) *failed_strip = -1;
    if (!out || n_strips < 0 || width <= 0 || height < 0) return -1;
    if (height == 0) return 0;
    const size_t rb = ((size_t)width + 7) / 8;
    if ((size_t)height > (size_t)PTRDIFF_MAX / rb) return -1;
    const size_t total = rb * (size_t)height;
    if (rows_per_strip <= 0 ||
        (n_strips > 0 && (!filedata || !strip_offsets || !strip_byte_counts))) {
        memset(out, 0, total);
        if (failed_strip) *failed_strip = 0;
        return -1;
    }
    const int needed = (height - 1) / rows_per_strip + 1;
    const int actual = n_strips < needed ? n_strips : needed;
    const size_t full = rb * (size_t)(rows_per_strip < height ? rows_per_strip : height);
    if (actual < needed) {
        const size_t done = (size_t)actual * (size_t)rows_per_strip * rb;
        memset(out + done, 0, total - done);
    }
    int fail = INT_MAX;
#ifdef _OPENMP
    const int par = actual > 1 && total > ((size_t)1 << 20) && omp_get_max_threads() > 1;
    const int nt = !par ? 1 : (omp_get_max_threads() < actual ? omp_get_max_threads() : actual);
#pragma omp parallel num_threads(nt) if(par)
#endif
    {
        uint8_t *alt = NULL;
        int local = INT_MAX;
        TCStripRepeat repeat = {0};
#ifdef _OPENMP
#pragma omp for schedule(dynamic)
#endif
        for (int s = 0; s < actual; s++) {
            const size_t y0 = (size_t)s * (size_t)rows_per_strip;
            size_t rows = (size_t)height - y0;
            if (rows > (size_t)rows_per_strip) rows = (size_t)rows_per_strip;
            uint8_t *dst = out + y0 * rb;
            const size_t cap = rows * rb, off = strip_offsets[s], cnt = strip_byte_counts[s];
            size_t got = 0;
            if (off <= file_size && cnt <= file_size - off) {
                const uint8_t *src = filedata + off;
                if (tc_strip_repeat(&repeat, src, cnt, dst, cap)) {
                    got = cap;
                } else {
                    got = dec_strip(src, cnt, dst, cap, early_change, &alt, full);
                    if (got == cap) tc_strip_remember(&repeat, src, cnt, dst, cap, total);
                }
            } else
                memset(dst, 0, cap);
            if (got != cap && s < local) local = s;
        }
        tc_strip_finish(&repeat);
        free(alt);
#ifdef _OPENMP
#pragma omp critical(lzw_fail)
#endif
        { if (local < fail) fail = local; }
    }
    if (fail == INT_MAX && actual < needed) fail = actual;
    if (fail == INT_MAX) return 0;
    if (failed_strip) *failed_strip = fail;
    return -1;
}

/* Encoder. */

#define HASH_BITS 14
#define HASH_SIZE (1u << HASH_BITS)

#ifndef LZW_LEGACY_FINAL_CLEAR
#define LZW_LEGACY_FINAL_CLEAR 0
#endif

typedef struct {
    uint32_t slot[HASH_SIZE];          /* (prefix << 8 | byte) << 12 | code; 0 = free */
    uint16_t run[2][ENTRIES + 2];      /* run[k][n]: code of n bytes 0x00 (k=0) / 0xFF (k=1) */
    unsigned longest[2];               /* longest such run in the dictionary */
} Enc;

LZ_INLINE void enc_reset(Enc *e) {
    memset(e->slot, 0, sizeof e->slot);
    e->longest[0] = e->longest[1] = 1;
    e->run[0][1] = 0x00;
    e->run[1][1] = 0xFF;
}

LZ_INLINE unsigned hash_of(unsigned prefix, unsigned byte) {
    return ((byte * 0x9E3779B1u) >> (32 - HASH_BITS)) ^ (prefix << 2);
}

LZ_INLINE size_t run_length(const uint8_t *p, size_t avail, size_t limit) {
    if (limit > avail) limit = avail;
    const vec_t ref = v_fill(p[0]);
    size_t r = 0;
#if defined(LZ_SSE2)
    while (r + 4 * VEC <= limit) {
#if defined(__AVX2__)
        __m256i a = _mm256_cmpeq_epi8(v_load(p+r), ref);
        __m256i b = _mm256_cmpeq_epi8(v_load(p+r+VEC), ref);
        __m256i c = _mm256_cmpeq_epi8(v_load(p+r+2*VEC), ref);
        __m256i d = _mm256_cmpeq_epi8(v_load(p+r+3*VEC), ref);
        if (_mm256_movemask_epi8(_mm256_and_si256(_mm256_and_si256(a,b),_mm256_and_si256(c,d))) != -1) break;
#else
        __m128i a = _mm_cmpeq_epi8(v_load(p+r), ref);
        __m128i b = _mm_cmpeq_epi8(v_load(p+r+VEC), ref);
        __m128i c = _mm_cmpeq_epi8(v_load(p+r+2*VEC), ref);
        __m128i d = _mm_cmpeq_epi8(v_load(p+r+3*VEC), ref);
        if (_mm_movemask_epi8(_mm_and_si128(_mm_and_si128(a,b),_mm_and_si128(c,d))) != 65535) break;
#endif
        r += 4 * VEC;
    }
    if (r >= limit) return limit;
#endif
    while (r + VEC <= avail) {
        const uint32_t m = v_diff(v_load(p + r), ref);
        if (m) {
            r += lz_ctz32(m);
            return r < limit ? r : limit;
        }
        r += VEC;
        if (r >= limit) return limit;
    }
    while (r < limit && p[r] == p[0]) r++;
    return r;
}

/* The writer stores eight bytes per code. enc_bound includes this slack. */
#define LZ_PUT(P, ACC, NB, W, CODE_) do {                                   \
    (ACC) |= (uint64_t)(CODE_) << (64 - (NB) - (W));                        \
    (NB) += (W);                                                            \
    const uint64_t be_ = LZ_BSWAP64(ACC);                                   \
    memcpy((P), &be_, 8);                                                   \
    (P) += (NB) >> 3;                                                       \
    (ACC) <<= (NB) & ~7u;                                                   \
    (NB) &= 7u;                                                             \
} while (0)

static size_t enc_bound(size_t len) {          /* <= 12 bits per byte + CLEARs + slack */
    return len + len / 2 + len / 1024 + 64;
}

static size_t enc_bound_uniform(size_t len) {
    return len / 256 + 4096;
}

static int enc_all_eq(const uint8_t *p, size_t n, uint8_t ch) {
    const vec_t ref = v_fill(ch);
    size_t i = 0;
    for (; i + 4 * VEC <= n; i += 4 * VEC) {
        const uint32_t m = v_diff(v_load(p + i),           ref)
                         | v_diff(v_load(p + i + VEC),     ref)
                         | v_diff(v_load(p + i + 2 * VEC), ref)
                         | v_diff(v_load(p + i + 3 * VEC), ref);
        if (m) return 0;
    }
    for (; i + VEC <= n; i += VEC)
        if (v_diff(v_load(p + i), ref)) return 0;
    for (; i < n; i++)
        if (p[i] != ch) return 0;
    return 1;
}

/* Check the second half first to reject long uniform prefixes quickly. */
LZ_NOINLINE int enc_uniform_check(const uint8_t *data, size_t len) {
    if (len < 2) return 0;
    const uint8_t v = data[0];
    const size_t h = len / 2;
    if (data[h] != v) return 0;
    if (!enc_all_eq(data + h + 1, len - h - 1, v)) return 0;
    return enc_all_eq(data + 1, h, v);
}

typedef struct {
    uint8_t *p;
    uint64_t acc;
    unsigned nb, width, next;
    size_t   consumed;
} EncPos;

/* Uniform input emits strings of length 1, 2, ... until CLEAR.
 * Leave one pending prefix byte for the generic loop to finish the tail. */
LZ_NOINLINE void enc_uniform(Enc *e, const uint8_t *data, size_t len, EncPos *st) {
    const unsigned v = data[0];
    const unsigned is_run = (v == 0x00u || v == 0xFFu);
    const unsigned k = v & 1u;
    uint8_t *p = st->p;
    uint64_t acc = st->acc;
    unsigned nb = st->nb, width = st->width, next = st->next;
    size_t consumed = 1;                    /* byte 0 is the pending prefix */

#define UNI_ADD(PFX) do {                                                   \
        const unsigned pfx_ = (unsigned)(PFX);                              \
        unsigned h_ = hash_of(pfx_, v);                                     \
        while (e->slot[h_]) h_ = (h_ + 1) & (HASH_SIZE - 1);                \
        e->slot[h_] = ((pfx_ << 8 | v) << 12) | next;                       \
        if (is_run && pfx_ == e->run[k][e->longest[k]])                     \
            e->run[k][++e->longest[k]] = (uint16_t)next;                    \
        if (++next == (1u << width)) width++;                               \
        else if (next == CODE_FULL) {                                       \
            LZ_PUT(p, acc, nb, width, CODE_CLEAR);                          \
            enc_reset(e);                                                   \
            width = 9;                                                      \
            next = CODE_FIRST;                                              \
        }                                                                   \
    } while (0)

    while (consumed < len) {

        LZ_PUT(p, acc, nb, width, v);
        consumed++;
        UNI_ADD(v);

        for (unsigned j = 1; next != CODE_FIRST; j++) {
            if (consumed + (size_t)j + 1 > len) goto done;
            LZ_PUT(p, acc, nb, width, 257u + j);
            UNI_ADD(257u + j);
            consumed += (size_t)j + 1;
        }
    }
done:
#undef UNI_ADD
    st->p = p;
    st->acc = acc;
    st->nb = nb;
    st->width = width;
    st->next = next;
    st->consumed = consumed;
}

/* Pass the result of enc_uniform_check used for the allocation. */
LZ_NOINLINE size_t enc_strip(Enc *e, const uint8_t *data, size_t len, uint8_t *out, int uni) {
    uint8_t *p = out;
    uint64_t acc = 0;                   /* pending bits, MSB first */
    unsigned nb = 0, width = 9, next = CODE_FIRST;

    enc_reset(e);
    LZ_PUT(p, acc, nb, width, CODE_CLEAR);
    if (!len) goto eoi;

    unsigned cur = data[0];             /* code of the string matched so far */
    size_t i = 1;                       /* next unread byte */

    if (uni) {
        EncPos pos;
        pos.p = p; pos.acc = acc; pos.nb = nb; pos.width = width; pos.next = next;
        enc_uniform(e, data, len, &pos);
        p = pos.p; acc = pos.acc; nb = pos.nb; width = pos.width; next = pos.next;
        i = pos.consumed;
    }

    for (;;) {
        unsigned byte, h;

        if ((cur == 0x00 || cur == 0xFF) && i < len && data[i] == cur) {
            const unsigned k = cur & 1u;
            const unsigned have = e->longest[k];
            const size_t r = run_length(data + i - 1, len - i + 1, (size_t)have + 1);
            if (r > have) {             /* longest entry matches and the run goes on */
                byte = cur;
                cur = e->run[k][have];
                i += have - 1;
                h = hash_of(cur, byte);
                while (e->slot[h]) h = (h + 1) & (HASH_SIZE - 1);
                goto miss;
            }
            cur = e->run[k][r];
            i += r - 1;
        }
        for (;; i++) {
            if (i >= len) goto finish;
            byte = data[i];
            const uint32_t key = (cur << 8 | byte) << 12;
            h = hash_of(cur, byte);
            for (;;) {
                const uint32_t v = e->slot[h];

                const uint32_t d = v ^ key;
                if (LZ_LIKELY(d - CODE_FIRST < ENTRIES)) { cur = d; break; }
                if (!v) goto miss;
                h = (h + 1) & (HASH_SIZE - 1);
            }
        }
    miss:
        LZ_PUT(p, acc, nb, width, cur);
        e->slot[h] = ((cur << 8 | byte) << 12) | next;
        if (byte == 0x00 || byte == 0xFF) {
            const unsigned k = byte & 1u;
            if (cur == e->run[k][e->longest[k]])
                e->run[k][++e->longest[k]] = (uint16_t)next;
        }
        if (++next == (1u << width)) {
            width++;
        } else if (next == CODE_FULL) {
            LZ_PUT(p, acc, nb, width, CODE_CLEAR);
            enc_reset(e);
            width = 9;
            next = CODE_FIRST;
        }
        cur = byte;
        i++;
    }
finish:
    LZ_PUT(p, acc, nb, width, cur);
    /* The final data code can change the width of EOI. */
    if (++next == (1u << width)) {
        width++;
#if LZW_LEGACY_FINAL_CLEAR
    } else if (next == CODE_FULL) {
        LZ_PUT(p, acc, nb, width, CODE_CLEAR);
        width = 9;
#endif
    }
eoi:
    LZ_PUT(p, acc, nb, width, CODE_EOI);
    return (size_t)(p - out) + (nb != 0);
}

int lzw_compress(const uint8_t *data, size_t len, uint8_t **out, size_t *out_len) {
    if (!data || !out || !out_len || len > SIZE_MAX / 2) return -1;

    const int uni = enc_uniform_check(data, len);
    uint8_t *buf = (uint8_t *)malloc(uni ? enc_bound_uniform(len) : enc_bound(len));
    if (!buf) return -1;
    Enc e;
    const size_t n = enc_strip(&e, data, len, buf, uni);
    uint8_t *fit = (uint8_t *)realloc(buf, n);
    *out = fit ? fit : buf;
    *out_len = n;
    return 0;
}

int lzw_compress_strips_parallel_ex(const uint8_t *pixels, int width, int height,
                                    int rows_per_strip,
                                    uint8_t **out, size_t *out_len,
                                    uint32_t **strip_offsets, uint32_t **strip_byte_counts,
                                    int *n_strips, int nthreads) {
    if (!pixels || !out || !out_len || !strip_offsets || !strip_byte_counts || !n_strips)
        return -1;
    if (width <= 0 || height <= 0 || rows_per_strip <= 0) return -1;
    const size_t rb = ((size_t)width + 7) / 8;
    if ((size_t)height > (size_t)PTRDIFF_MAX / 2 / rb) return -1;
    if (rows_per_strip > height) rows_per_strip = height;
    const int ns = (height - 1) / rows_per_strip + 1;
    const size_t full = rb * (size_t)rows_per_strip;
    typedef struct { uint8_t *data; size_t len; } Part;
    Part *part = (Part *)calloc((size_t)ns, sizeof *part);
    if (!part) return -1;
#ifdef _OPENMP
    int nt = 1;
    if (ns > 1 && rb * (size_t)height >= ((size_t)256 << 10)) {
        nt = nthreads > 0 ? nthreads : omp_get_max_threads();
        if (nt > ns) nt = ns;
    }
#pragma omp parallel num_threads(nt) if(nt > 1)
#else
    (void)nthreads;
#endif
    {
        Enc e;

        uint8_t *tmp = (uint8_t *)malloc(enc_bound(full));
#ifdef _OPENMP
#pragma omp for schedule(dynamic)
#endif
        for (int s = 0; s < ns; s++) {
            if (!tmp) continue;
            const size_t y0 = (size_t)s * (size_t)rows_per_strip;
            size_t rows = (size_t)height - y0;
            if (rows > (size_t)rows_per_strip) rows = (size_t)rows_per_strip;
            const uint8_t *src = pixels + y0 * rb;
            const size_t sl = rows * rb;
            const size_t n = enc_strip(&e, src, sl, tmp, enc_uniform_check(src, sl));
            part[s].data = (uint8_t *)malloc(n);
            if (part[s].data) {
                memcpy(part[s].data, tmp, n);
                part[s].len = n;
            }
        }
        free(tmp);
    }
    /* Offsets are relative to the output buffer. Strips start on even bytes. */
    size_t total = 0;
    int ok = 1;
    for (int s = 0; s < ns && ok; s++) {
        const size_t padded = part[s].len + (part[s].len & 1u);
        ok = part[s].data != NULL && part[s].len < UINT32_MAX && padded <= UINT32_MAX - total;
        if (ok) total += padded;
    }
    uint8_t *buf = ok ? (uint8_t *)malloc(total) : NULL;
    uint32_t *offs = ok ? (uint32_t *)malloc((size_t)ns * sizeof *offs) : NULL;
    uint32_t *counts = ok ? (uint32_t *)malloc((size_t)ns * sizeof *counts) : NULL;
    ok = buf && offs && counts;
    if (ok) {
        size_t pos = 0;
        for (int s = 0; s < ns; s++) {
            offs[s] = (uint32_t)pos;
            counts[s] = (uint32_t)part[s].len;
            memcpy(buf + pos, part[s].data, part[s].len);
            pos += part[s].len;
            if (pos & 1u) buf[pos++] = 0;
        }
        *out = buf;
        *out_len = pos;
        *strip_offsets = offs;
        *strip_byte_counts = counts;
        *n_strips = ns;
    } else {
        free(buf);
        free(offs);
        free(counts);
    }
    for (int s = 0; s < ns; s++) free(part[s].data);
    free(part);
    return ok ? 0 : -1;
}