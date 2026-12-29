/* TIFF LZW, MSB first. Choose a decoder per strip by its expansion ratio. */
#include "lzw.h"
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
#define LZ_BSWAP64(x)  __builtin_bswap64(x)
LZ_INLINE unsigned lz_ctz32(uint32_t x) { return (unsigned)__builtin_ctz(x); }
#else
#define LZ_INLINE    static __forceinline
#define LZ_NOINLINE  static __declspec(noinline)
#define LZ_LIKELY(x)   (x)
#define LZ_UNLIKELY(x) (x)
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

/* Sparse dictionary entries pack position << 9 | mixed << 8 | first byte. */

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
    uint64_t v;
    memcpy(&v, p + (size_t)(bit >> 3), 8);
    return (unsigned)((LZ_BSWAP64(v) << (bit & 7)) >> (64 - width));
}

LZ_NOINLINE void dec_run(const uint8_t *data, size_t len, uint8_t *out, size_t cap,
                         unsigned early, DecState *st) {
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
        /* Pad the final seven bytes for read_code. */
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
        do {
            const unsigned code = read_code(in, bit, width);
            bit += width;
            const size_t slot = n;
            const size_t i = (size_t)code - CODE_FIRST;     /* wraps below 258 */
            const uint32_t at = (uint32_t)(op - seg) << 9;

            if (LZ_LIKELY(i < n)) {
                const uint32_t e0 = dict[i];
                const uint32_t tag0 = e0 & 0x1FFu;
                const uint32_t tent = at | tag0;
                const uint32_t e1 = (i + 1 == slot) ? tent : dict[i + 1];
                const size_t sl = (size_t)((e1 >> 9) - (e0 >> 9)) + 1;
                const uint32_t tag = tag0 | ((((e1 ^ tag0) & 0xFFu) + 0xFFu) & TAG_MIXED);
                dict[slot] = at | tag;
                const uint8_t *s = seg + (e0 >> 9);
                const size_t room = (size_t)(oend - op);
                if (LZ_LIKELY(sl + VEC <= room)) {

                    if (LZ_LIKELY(sl <= VEC)) {
                        v_store(op, v_load(s));
                        op[sl - 1] = (uint8_t)e1;
                    } else if (!(tag & TAG_MIXED)) {
                        const vec_t v = v_fill(tag);
                        for (size_t k = 0; k < sl; k += VEC) v_store(op + k, v);
                    } else {
                        if (sl <= 2 * VEC) {
                            v_store(op, v_load(s));
                            v_store(op + VEC, v_load(s + VEC));
                        } else {
                            memcpy(op, s, sl - 1);
                        }
                        op[sl - 1] = (uint8_t)e1;
                    }
                    op += sl;
                    n++;
                } else {
                    const size_t w = sl < room ? sl : room;
                    memcpy(op, s, w < sl ? w : sl - 1);
                    if (w == sl) op[sl - 1] = (uint8_t)e1;
                    op += w;
                    n++;
                    if (w < sl) { end = END_OVERFLOW; goto done; }
                    if (op == oend) goto full;
                }
            } else if (LZ_LIKELY(code < 256)) {
                dict[slot] = at | code;
                *op++ = (uint8_t)code;
                n++;
                if (op == oend) goto full;
            } else if (code == CODE_CLEAR) {
                n = 0;
                width = 9;
                edge = 512u - 257u - early;
                seg = op;
                break;
            } else {
                end = code == CODE_EOI ? END_EOI : END_BAD;
                goto done;
            }
        } while (--run);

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

/* Dense dictionary entries store position and length as two 32-bit fields. */

#define DENSE_MAX_CODE 4095
#define DENSE_CSIZE    (DENSE_MAX_CODE + 2)

#ifndef LZW_WILD_MAX
#define LZW_WILD_MAX 64
#endif

#if defined(LZ_SSE2)
#define LZW_COPY16(d, s) _mm_storeu_si128((__m128i *)(d), _mm_loadu_si128((const __m128i *)(s)))
#else
#define LZW_COPY16(d, s) memmove((d), (s), 16)
#endif

#define INFO_MAKE(pos, len) (((uint64_t)(pos) << 32) | (uint64_t)(len))
#define INFO_LEN(i)         ((uint32_t)(i))
#define INFO_POS(i)         ((uint32_t)((i) >> 32))

LZ_INLINE uint64_t load_be64(const uint8_t *p) {
    uint64_t v; memcpy(&v, p, 8); return LZ_BSWAP64(v);
}

LZ_NOINLINE int64_t dec_dense(const uint8_t *LZ_RESTRICT data, size_t len,
                              uint8_t *LZ_RESTRICT out, size_t out_cap,
                              int early_change, size_t *produced) {
    uint64_t d_info[DENSE_CSIZE];
    const uint8_t *bp = data, *bp_end = data + len;
    uint64_t bitbuf = 0;
    unsigned bits_left = 0;
    unsigned nbits = 9;
    int next_code = CODE_FIRST;
    int bump_at = early_change ? 511 : 512;
    uint8_t *op = out, *op_end = out + out_cap;
    int old_len = 0;                 /* length of previous string; 0 = none yet */
    int64_t result = -1;
    uint32_t code = 0;

/* The next refill overlaps the low bits already in the buffer. */
#define FILL() do {                                                 \
    if (LZ_LIKELY((size_t)(bp_end - bp) >= 8)) {                     \
        bitbuf |= load_be64(bp) >> bits_left;                        \
        bp += (63 - bits_left) >> 3;                                 \
        bits_left |= 56;                                             \
    } else {                                                         \
        while (bits_left <= 56 && bp < bp_end) {                     \
            bitbuf |= (uint64_t)*bp++ << (56 - bits_left);           \
            bits_left += 8;                                          \
        }                                                            \
    }                                                                \
} while (0)

/* Append the first byte of this string to the previous one. */
#define ADD_CODE() do {                                             \
    if (old_len != 0 && next_code <= DENSE_MAX_CODE) {               \
        const uint32_t add_pos =                                    \
            (uint32_t)((size_t)(op - out) - (size_t)old_len);        \
        const uint32_t add_len = (uint32_t)old_len + 1u;             \
        d_info[next_code] = INFO_MAKE(add_pos, add_len);             \
        next_code++;                                                 \
        if (LZ_UNLIKELY(next_code == bump_at)) {                     \
            nbits++;                                                 \
            bump_at = nbits == 12 ? DENSE_MAX_CODE + 2               \
                                  : (1 << nbits) - (early_change ? 1 : 0); \
        }                                                            \
    }                                                                \
} while (0)

    for (;;) {

        if (LZ_UNLIKELY(bits_left < nbits)) {
            FILL();
            if (LZ_UNLIKELY(bits_left < nbits)) {
                if (!produced && op > out) result = (int64_t)(op - out);
                break;
            }
        }
        code = (uint32_t)(bitbuf >> (64 - nbits));
        bitbuf <<= nbits;
        bits_left -= nbits;

        /* Literal, control code, KwKwK or invalid reference. */
        if (LZ_UNLIKELY(code - (uint32_t)CODE_FIRST >=
                        (uint32_t)(next_code - CODE_FIRST))) {
            if (LZ_LIKELY(code < 256)) {
                if (LZ_UNLIKELY(op >= op_end)) {
                    if (!produced) result = (int64_t)out_cap;
                    goto rejected_code;
                }
                ADD_CODE();
                *op++ = (uint8_t)code;
                old_len = 1;
                continue;
            }
            if (code == CODE_EOI) { result = (int64_t)(op - out); break; }
            if (code == CODE_CLEAR) {
                next_code = CODE_FIRST;
                nbits = 9;
                bump_at = early_change ? 511 : 512;
                old_len = 0;
                continue;
            }
            if ((int)code == next_code && old_len != 0) {
                /* KwKwK: previous string followed by its first byte. */
                const size_t n = (size_t)old_len, need = n + 1;
                const size_t room = (size_t)(op_end - op);
                uint8_t *src = op - n;
                if (LZ_UNLIKELY(need > room)) {
                    if (room > 0) memcpy(op, src, room);
                    op = op_end;
                    if (!produced) result = (int64_t)out_cap;
                    if (room == 0) goto rejected_code;
                    goto finish;
                }

                if (room >= n + 16) {
                    for (size_t i = 0; i < n; i += 16) LZW_COPY16(op + i, src + i);
                } else {
                    memcpy(op, src, n);
                }
                op[n] = src[0];
                ADD_CODE();
                op += need;
                old_len = (int)need;
                continue;
            }
            if (!produced && op > out) result = (int64_t)(op - out);
            goto rejected_code;
        }

        const uint64_t info = d_info[code];
        const uint32_t slen = INFO_LEN(info);
        const uint8_t *src = out + INFO_POS(info);
        const size_t room = (size_t)(op_end - op);
        if (LZ_LIKELY(room >= (size_t)slen + 16)) {

            if (LZ_LIKELY(slen <= 16)) {
                LZW_COPY16(op, src);
            } else if (slen <= LZW_WILD_MAX) {
                const uint8_t *s_ = src;
                uint8_t *d_ = op, *e_ = op + slen;
                do { LZW_COPY16(d_, s_); d_ += 16; s_ += 16; } while (d_ < e_);
            } else {
                memcpy(op, src, slen);
            }
        } else {
            if (LZ_UNLIKELY((size_t)slen > room)) {
                if (room > 0) memcpy(op, src, room);
                op = op_end;
                if (!produced) result = (int64_t)out_cap;
                if (room == 0) goto rejected_code;
                goto finish;
            }
            memcpy(op, src, slen);
        }
        ADD_CODE();
        op += slen;
        old_len = (int)slen;
    }
    goto check_old_eoi;

rejected_code:
    if (produced && op == op_end) {          /* un-read the code for the EOI probe */
        bits_left += nbits;
        bitbuf = (bitbuf >> nbits) | ((uint64_t)code << (64 - nbits));
    }
check_old_eoi:

    if (produced && result < 0 && op == op_end && nbits > 9 &&
        next_code == (1 << (nbits - 1)) - (early_change ? 1 : 0)) {
        if (bits_left < nbits) FILL();
        if (bp == bp_end && bits_left >= nbits - 1 && bits_left <= nbits + 6 &&
            (bitbuf >> (65 - nbits)) == CODE_EOI && (bitbuf << (nbits - 1)) == 0)
            result = (int64_t)out_cap;
    }
finish:
#undef FILL
#undef ADD_CODE
    if (produced) *produced = (size_t)(op - out);
    return result;
}

/* Use the compact dictionary for long runs. Set to 0 to force it. */
#ifndef LZW_SPARSE_RATIO
#define LZW_SPARSE_RATIO 8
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
    size_t got = 0;
    const int64_t r = lzw_decompress_prefix(data, len, out, out_cap, early_change, &got);
    return got ? (int64_t)got : r;
}

/* Strip decoding. */

/* Retry short strips with the alternate width rule, then zero-pad. */
static size_t dec_strip(const uint8_t *data, size_t len, uint8_t *dst, size_t cap,
                        int early_change, uint8_t **alt, size_t alt_cap) {
    size_t got = 0;
    (void)lzw_decompress_prefix(data, len, dst, cap, early_change, &got);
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
            if (off <= file_size && cnt <= file_size - off)
                got = dec_strip(filedata + off, cnt, dst, cap, early_change, &alt, full);
            else
                memset(dst, 0, cap);
            if (got != cap && s < local) local = s;
        }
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

#define HASH_BITS 13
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
    return ((byte * 0x9E3779B1u) >> (32 - HASH_BITS)) ^ (prefix << 1);
}

LZ_INLINE size_t run_length(const uint8_t *p, size_t avail, size_t limit) {
    if (limit > avail) limit = avail;
    const vec_t ref = v_fill(p[0]);
    size_t r = 0;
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