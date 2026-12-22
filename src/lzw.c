#include "lzw.h"
#include "bitio.h"
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#ifdef _OPENMP
#include <omp.h>
#endif

/* Longest string copied with the inline 16-byte chunk loop; above this a
 * libc memcpy (wider vectors) wins. Tuned by measurement. */
#ifndef LZW_WILD_MAX
#define LZW_WILD_MAX 64
#endif

#define CODE_CLEAR 256
#define CODE_EOI   257
#define CODE_FIRST 258
#define MAX_CODE   4093
#define CSIZE      (MAX_CODE + 2)  /* 4095 */

#define DECODE_MAX_CODE 4095
#define DECODE_CSIZE    (DECODE_MAX_CODE + 2)

#ifndef LZW_HASH_BITS
#define LZW_HASH_BITS 14
#endif
#define HASH_BITS LZW_HASH_BITS
#define HASH_SIZE (1u << HASH_BITS)
#define HASH_MASK (HASH_SIZE - 1u)
#define LZW_EMPTY 0xFFFFFFFFu

/* ---- SIMD run-length counter ---- */
#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#  define LZW_SSE2 1
#  include <emmintrin.h>
#endif

#if defined(__AVX2__)
#  define LZW_AVX2 1
#  include <immintrin.h>
#endif

#if defined(_MSC_VER)
#  include <intrin.h>
static inline unsigned lzw_ctz32(unsigned x) {
    unsigned long i;
    _BitScanForward(&i, (unsigned long)x);
    return (unsigned)i;
}
#else
static inline unsigned lzw_ctz32(unsigned x) {
    return (unsigned)__builtin_ctz(x);
}
#endif

/* Count leading bytes equal to `ch`, at most `max`.
 * Short runs hit a tight scalar pre-check (most common case, 2-3 bytes).
 * Long runs are scanned 16 bytes at a time with SSE2. */
static inline size_t lzw_count_run(const uint8_t *p, size_t max, uint8_t ch) {
    size_t n = 0;
    while (n < max && n < 4) {
        if (p[n] != ch) return n;
        n++;
    }
#ifdef LZW_SSE2
    {
        const __m128i target = _mm_set1_epi8((char)ch);
        while (n + 16 <= max) {
            __m128i v = _mm_loadu_si128((const __m128i *)(p + n));
            unsigned mask = (unsigned)_mm_movemask_epi8(_mm_cmpeq_epi8(v, target));
            if (mask != 0xFFFFu) {
                return n + lzw_ctz32((~mask) & 0xFFFFu);
            }
            n += 16;
        }
    }
#endif
    while (n < max && p[n] == ch) n++;
    return n;
}

/* ---- Run-chain cache ---- */
typedef struct {
    int32_t *codes;
    int count;
    int capacity;
} RunChain;

static int run_chain_push(RunChain *rc, int32_t code) {
    if (rc->count == rc->capacity) {
        int new_cap = rc->capacity ? rc->capacity * 2 : 16;
        int max_cap = (MAX_CODE - CODE_FIRST + 1);
        if (new_cap > max_cap)
            new_cap = max_cap;
        if (new_cap <= rc->capacity)
            return -1;
        int32_t *p = (int32_t*)realloc(rc->codes, sizeof(int32_t) * (size_t)new_cap);
        if (!p)
            return -1;
        rc->codes = p;
        rc->capacity = new_cap;
    }
    rc->codes[rc->count++] = code;
    return 0;
}

/* ---- Inline big-endian helpers ---- */
static inline uint32_t load_be32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_bswap32(v);
#elif defined(_MSC_VER)
    return _byteswap_ulong(v);
#else
    return ((v & 0xFF000000u) >> 24) |
           ((v & 0x00FF0000u) >> 8)  |
           ((v & 0x0000FF00u) << 8)  |
           ((v & 0x000000FFu) << 24);
#endif
}

static inline uint64_t load_be64(const uint8_t *p) {
    uint64_t v;
    memcpy(&v, p, 8);
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_bswap64(v);
#elif defined(_MSC_VER)
    return _byteswap_uint64(v);
#else
    return ((uint64_t)load_be32(p) << 32) | load_be32(p + 4);
#endif
}

/* ================================================================ */
/* Compressor                                                       */
/* ================================================================ */

/* True when all `n` bytes at p equal `ch`.  Constant-compare loops with four
 * independent streams (AVX2, else SSE2): on cold multi-MB strips this beats
 * the CRT's memcmp — the old whole-buffer check compared overlapping ranges
 * (data+h+1 vs data+h), which the CRT cannot vectorize at full width, while
 * a broadcast-constant loop runs at plain memory bandwidth. */
static int lzw_all_eq(const uint8_t *p, size_t n, uint8_t ch) {
#if defined(LZW_AVX2)
    const __m256i tgt = _mm256_set1_epi8((char)ch);
    size_t i = 0;
    for (; i + 128 <= n; i += 128) {
        __m256i acc = _mm256_set1_epi8(-1);
        acc = _mm256_and_si256(acc, _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(p + i)),      tgt));
        acc = _mm256_and_si256(acc, _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(p + i + 32)), tgt));
        acc = _mm256_and_si256(acc, _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(p + i + 64)), tgt));
        acc = _mm256_and_si256(acc, _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(p + i + 96)), tgt));
        if ((unsigned)_mm256_movemask_epi8(acc) != 0xFFFFFFFFu)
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
#elif defined(LZW_SSE2)
    const __m128i tgt = _mm_set1_epi8((char)ch);
    size_t i = 0;
    for (; i + 64 <= n; i += 64) {
        __m128i acc = _mm_set1_epi8(-1);
        acc = _mm_and_si128(acc, _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(p + i)),      tgt));
        acc = _mm_and_si128(acc, _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(p + i + 16)), tgt));
        acc = _mm_and_si128(acc, _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(p + i + 32)), tgt));
        acc = _mm_and_si128(acc, _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(p + i + 48)), tgt));
        if ((unsigned)_mm_movemask_epi8(acc) != 0xFFFFu)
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

/* Uniformity predicate for the whole-buffer fast path: true when every byte
 * equals data[0].  Checked second-half first: buffers with a long uniform
 * prefix followed by junk (the expensive case for a linear scan) are rejected
 * after at most half the buffer.  Correctness: data[h]==data[0] plus internal
 * uniformity of each half (induction from data[0]) proves every byte equals
 * data[0].  Kept noinline so the caller's hot-loop codegen is unaffected. */
static __attribute__((noinline))
int lzw_uniform_check(const uint8_t *data, size_t len) {
    if (len < 2)
        return 0;
    const uint8_t v = data[0];
    size_t h = len / 2;
    if (data[h] != v)
        return 0;
    if (!lzw_all_eq(data + h + 1, len - h - 1, v))
        return 0;
    return lzw_all_eq(data + 1, h, v);
}

/* Whole-buffer uniform fast path, called ONLY after lzw_uniform_check()
 * returned true (every byte equals data[0]).  The walk would degenerate into
 * a fixed pattern — the literal is emitted at byte 1, then cycle k (a climb
 * of k chain hits) emits code 257+k.  Emit the cycle codes in closed form
 * and insert the table entries (and run-chain state) they would have created,
 * so the output stays byte-identical to the walk.  A too-short tail is left
 * to the generic loop, which resumes from the exact walk state
 * (prefix = data[0]).  Returns bytes consumed (>= 2).  Kept noinline so the
 * generic loop's codegen is unaffected. */
static __attribute__((noinline))
size_t lzw_uniform_path(const uint8_t *data, size_t len, BitWriter *bw,
                        uint32_t *table, uint8_t *is_pure, uint8_t *pure_byte,
                        uint16_t *run_len_of, RunChain *run_chain,
                        int early_change, int *next_code, int *nbits,
                        int *bump_at, int *decoder_has_old_code) {
    const uint8_t v = data[0];

    size_t consumed = 2;               /* bytes 0..1 spent */

    /* (v,v) misses on the fresh table: emit the literal, build T_1 */
    bw_putbits_fast(bw, (uint32_t)v, *nbits);
    *decoder_has_old_code = 1;
    {
        uint32_t key = ((uint32_t)v << 8) | (uint32_t)v;
        uint32_t probe = (key * 2654435761u) >> (32 - HASH_BITS);
        while (table[probe] != LZW_EMPTY) probe = (probe + 1) & HASH_MASK;
        table[probe] = (key << 12) | (uint32_t)*next_code;
    }
    if (run_chain_push(&run_chain[v], *next_code) == 0) {
        is_pure[*next_code] = 1;
        pure_byte[*next_code] = v;
        run_len_of[*next_code] = 2;
    }
    (*next_code)++;
    if (*next_code == *bump_at) { (*nbits)++; *bump_at = (1 << *nbits) + (early_change ? 0 : 1); }

    for (int k = 1; ; k++) {
        if (*next_code > MAX_CODE) {   /* dictionary full: CLEAR, restart */
            bw_putbits_fast(bw, (uint32_t)CODE_CLEAR, *nbits);
            memset(table, 0xFF, HASH_SIZE * sizeof(uint32_t));
            *nbits = 9;
            *next_code = CODE_FIRST;
            *bump_at = early_change ? 512 : 513;
            memset(is_pure, 0, CSIZE);
            for (int z = 0; z < 256; z++)
                run_chain[z].count = 0;
            *decoder_has_old_code = 0;
            if (consumed < len) {      /* literal misses again on empty tab */
                bw_putbits_fast(bw, (uint32_t)v, *nbits);
                *decoder_has_old_code = 1;
                uint32_t key = ((uint32_t)v << 8) | (uint32_t)v;
                uint32_t probe = (key * 2654435761u) >> (32 - HASH_BITS);
                while (table[probe] != LZW_EMPTY) probe = (probe + 1) & HASH_MASK;
                table[probe] = (key << 12) | (uint32_t)*next_code;
                if (run_chain_push(&run_chain[v], *next_code) == 0) {
                    is_pure[*next_code] = 1;
                    pure_byte[*next_code] = v;
                    run_len_of[*next_code] = 2;
                }
                (*next_code)++;
                if (*next_code == *bump_at) { (*nbits)++; *bump_at = (1 << *nbits) + (early_change ? 0 : 1); }
                consumed += 1;
                k = 0;
                continue;
            }
            break;                     /* no bytes left: caller emits prefix + EOI */
        }
        if (consumed + (size_t)k + 1 > len) break;   /* tail too short */
        uint32_t code = (uint32_t)(257 + k);         /* T_k */
        bw_putbits_fast(bw, code, *nbits);
        uint32_t key = (code << 8) | (uint32_t)v;
        uint32_t probe = (key * 2654435761u) >> (32 - HASH_BITS);
        while (table[probe] != LZW_EMPTY) probe = (probe + 1) & HASH_MASK;
        table[probe] = (key << 12) | (uint32_t)*next_code;
        if (run_chain_push(&run_chain[v], *next_code) == 0) {
            is_pure[*next_code] = 1;
            pure_byte[*next_code] = v;
            run_len_of[*next_code] = (uint16_t)(k + 2);
        }
        (*next_code)++;
        if (*next_code == *bump_at) { (*nbits)++; *bump_at = (1 << *nbits) + (early_change ? 0 : 1); }
        consumed += (size_t)k + 1;
    }
    return consumed;
}

static int lzw_compress_ex(const uint8_t *restrict data, size_t len,
                           uint8_t **restrict out, size_t *restrict out_len,
                           int early_change) {
    if (!data || !out || !out_len)
        return -1;
    if (len > (SIZE_MAX - 4096) / 2)
        return -1;

    /* Decide uniformity BEFORE sizing the output buffer.  A fully-uniform
     * buffer emits only O(sqrt(len)) codes plus one CLEAR per ~7.3 MB of
     * input (each table period burns ~7.3 MB for 3838 codes), so its output
     * needs just len/256 + 32 KB — far below the generic worst case
     * len*2 + 4096.  Sizing after the check keeps multi-MB uniform strips
     * out of the CRT's large-block commit/decommit path, which dominated
     * cold-strip compression time.  Generic case keeps the original bound:
     * at most len data codes, one CLEAR per full dictionary plus the initial
     * CLEAR, and one EOI, all <= 12 bits, plus room for the writer's
     * 8-byte store. */
    int uni = lzw_uniform_check(data, len);
    size_t cap = uni ? (len / 256 + 32768) : (len * 2 + 4096);

    /* Per-strip scratch lives on the stack: the old code did six malloc/free
     * pairs per strip (including the 64 KB table), and on the CRT heap that
     * churn cost more than the compression work itself on cold strips. */
    uint32_t table_storage[HASH_SIZE];
    uint8_t  is_pure_storage[CSIZE];
    uint8_t  pure_byte_storage[CSIZE];
    uint16_t run_len_of_storage[CSIZE];
    uint32_t *table      = table_storage;
    uint8_t  *is_pure    = is_pure_storage;
    uint8_t  *pure_byte  = pure_byte_storage;
    uint16_t *run_len_of = run_len_of_storage;
    memset(table, 0xFF, HASH_SIZE * sizeof(uint32_t));
    memset(is_pure, 0, CSIZE);

    RunChain run_chain[256];
    memset(run_chain, 0, sizeof(run_chain));

    uint8_t *buf = (uint8_t*)malloc(cap);
    if (!buf)
        return -1;

    BitWriter bw;
    bw_init(&bw, buf, cap);

    int nbits = 9;
    int next_code = CODE_FIRST;
    int bump_at = early_change ? 512 : 513;

    bw_putbits_fast(&bw, CODE_CLEAR, nbits);

    if (len == 0) {
        bw_putbits_fast(&bw, CODE_EOI, nbits);
        bw_flush(&bw);
        goto done;
    }

    int32_t prefix = data[0];
    int decoder_has_old_code = 0;
    size_t i0 = 1;
    if (uni) {
        size_t uc = lzw_uniform_path(data, len, &bw, table, is_pure, pure_byte,
                                     run_len_of, run_chain, early_change,
                                     &next_code, &nbits, &bump_at, &decoder_has_old_code);
        i0 = uc;
        prefix = data[0];                /* walk state at byte `consumed` */
    }

    for (size_t i = i0; i < len; i++) {
        uint8_t ch = data[i];

        if (prefix == (int32_t)ch) {
            RunChain *rc = &run_chain[ch];
            if (rc->count > 0 && i + 1 < len && data[i + 1] == ch) {
                size_t max_k = (size_t)rc->count;
                size_t scan_limit = max_k + 1;
                size_t avail = len - i - 1;
                size_t max_scan = scan_limit - 1;
                if (max_scan > avail) max_scan = avail;

                size_t run = 1 + lzw_count_run(data + i + 1, max_scan, ch);
                size_t K = (run < scan_limit) ? run : max_k;

                prefix = rc->codes[K - 1];
                if (run < scan_limit) { i += K - 1; continue; }
                i += K;
                ch = data[i];
            }
        }

        uint32_t key = ((uint32_t)prefix << 8) | ch;
        uint32_t h = (key * 2654435761u) >> (32 - HASH_BITS);
        int32_t found = -1;
        uint32_t probe = h;
        for (;;) {
            uint32_t s = table[probe];
            if (s == LZW_EMPTY) break;
            if ((s >> 12) == key) { found = (int32_t)(s & 0xFFFu); break; }
            probe = (probe + 1) & HASH_MASK;
        }

#if defined(__GNUC__) || defined(__clang__)
        if (__builtin_expect(found >= 0, 1)) {
            prefix = found;
            continue;
        }
#else
        if (found >= 0) {
            prefix = found;
            continue;
        }
#endif

        bw_putbits_fast(&bw, (uint32_t)prefix, nbits);
        decoder_has_old_code = 1;

        if (next_code <= MAX_CODE) {
            table[probe] = (key << 12) | (uint32_t)next_code;

            int is_run_ext = (prefix < 256)
                ? (prefix == (int32_t)ch)
                : (is_pure[prefix] && pure_byte[prefix] == ch);

            if (is_run_ext) {
                uint16_t new_len = (prefix < 256)
                    ? 2
                    : (uint16_t)(run_len_of[prefix] + 1);
                RunChain *rc = &run_chain[ch];
                if (new_len == (uint16_t)(rc->count + 2)) {
                    if (run_chain_push(rc, next_code) == 0) {
                        is_pure[next_code] = 1;
                        pure_byte[next_code] = ch;
                        run_len_of[next_code] = new_len;
                    }
                }
            }

            next_code++;
            if (next_code == bump_at) {
                nbits++;
                bump_at = (1 << nbits) + (early_change ? 0 : 1);
            }

            if (next_code > MAX_CODE) {
                bw_putbits_fast(&bw, CODE_CLEAR, nbits);

                memset(table, 0xFF, HASH_SIZE * sizeof(uint32_t));
                nbits = 9;
                next_code = CODE_FIRST;
                bump_at = early_change ? 512 : 513;
                memset(is_pure, 0, CSIZE);
                for (int v = 0; v < 256; v++)
                    run_chain[v].count = 0;
                decoder_has_old_code = 0;
            }
        }

        prefix = ch;
    }

    bw_putbits_fast(&bw, (uint32_t)prefix, nbits);

    if (decoder_has_old_code && next_code <= MAX_CODE && next_code + 1 == bump_at)
        nbits++;

    bw_putbits_fast(&bw, CODE_EOI, nbits);
    bw_flush(&bw);

done:
    for (int v = 0; v < 256; v++)
        free(run_chain[v].codes);
    if (bw.overflow) {
        free(buf);
        return -1;
    }
    size_t final_len = bw_size(&bw);
    uint8_t *p = (uint8_t*)realloc(buf, final_len);
    *out = p ? p : buf;
    *out_len = final_len;
    return 0;
}

int lzw_compress(const uint8_t *data, size_t len,
                 uint8_t **out, size_t *out_len) {
    return lzw_compress_ex(data, len, out, out_len, /*early_change=*/1);
}

/* ================================================================ */
/* Decompressor                                                     */
/* ================================================================ */

#ifndef LZW_LIKELY
#if defined(__GNUC__) || defined(__clang__)
#define LZW_LIKELY(x)   __builtin_expect(!!(x), 1)
#define LZW_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define LZW_LIKELY(x)   (x)
#define LZW_UNLIKELY(x) (x)
#endif
#endif

/* Dictionary entry layout: a decoded string is a (position, length) view
 * into the output already produced -- strings are never materialized into a
 * separate dictionary buffer, they are copied straight out of `out`.
 * Position occupies the high 32 bits and length the low 32 bits, so reading
 * either field is a plain truncate / shift with no masking. Both fit in
 * 32 bits because out_cap above UINT32_MAX is rejected up front. */
#define INFO_MAKE(pos, len) (((uint64_t)(pos) << 32) | (uint64_t)(len))
#define INFO_LEN(i)         ((uint32_t)(i))
#define INFO_POS(i)         ((uint32_t)((i) >> 32))

/* Copy exactly 16 bytes from s to d as one 16-byte load followed by one
 * 16-byte store. The load completes before the store (data dependency), so
 * an overlapping source/destination -- the LZW self-referencing case where
 * the copy distance is below 16 -- reproduces the run correctly, the way
 * memmove would. LZW_SSE2 is always defined on x86-64-v2/v3; the memmove
 * fallback is only for other targets. */
#if defined(LZW_SSE2)
#define LZW_COPY16(d, s) _mm_storeu_si128((__m128i *)(d), _mm_loadu_si128((const __m128i *)(s)))
#else
#define LZW_COPY16(d, s) memmove((d), (s), 16)
#endif

#if defined(__GNUC__) || defined(__clang__)
__attribute__((always_inline))
#endif
static inline int64_t lzw_decode_impl(const uint8_t *restrict data, size_t len,
                                      uint8_t *restrict out, size_t out_cap,
                                      int early_change, size_t *produced) {
    if (!data || !out)
        return -1;
    if (out_cap == 0)
        return 0;
    if (len > PTRDIFF_MAX || out_cap > PTRDIFF_MAX || out_cap > UINT32_MAX)
        return -1;

    uint64_t d_info[DECODE_CSIZE];

    const uint8_t *bp = data;
    const uint8_t *bp_end = data + len;
    uint64_t bitbuf = 0;
    unsigned bits_left = 0;

#define FILL()                                                                  \
    do {                                                                        \
        if (LZW_LIKELY((size_t)(bp_end - bp) >= 8)) {                           \
            /* Branch-free bulk refill: bits below bits_left are real stream */ \
            /* bits, so re-ORing them on the next refill is idempotent.      */ \
            bitbuf |= load_be64(bp) >> bits_left;                               \
            bp += (63 - bits_left) >> 3;                                        \
            bits_left |= 56;                                                    \
        } else {                                                                \
            while (bits_left <= 56 && bp < bp_end) {                            \
                bitbuf |= (uint64_t)*bp++ << (56 - bits_left);                  \
                bits_left += 8;                                                 \
            }                                                                   \
        }                                                                       \
    } while (0)

/* The previous string starts at op - old_len; its appended byte is the
 * first byte just emitted at op. old_len == 0 suppresses the first append
 * at the start of the stream or after CLEAR. */
/* At 12 bits bump_at is beyond the highest possible next_code. */
#define ADD_CODE()                                                    \
    do {                                                                        \
        if (old_len != 0 && next_code <= DECODE_MAX_CODE) {                     \
            uint32_t add_pos =                                                 \
                (uint32_t)((size_t)(op - out) - (size_t)old_len);               \
            uint32_t add_len = (uint32_t)old_len + 1u;                          \
            d_info[next_code] = INFO_MAKE(add_pos, add_len);                     \
            next_code++;                                                        \
            if (LZW_UNLIKELY(next_code == bump_at)) {                            \
                nbits++;                                                        \
                bump_at = nbits == 12 ? DECODE_MAX_CODE + 2                     \
                    : (1 << nbits) - (early_change ? 1 : 0);                    \
            }                                                                   \
        }                                                                       \
    } while (0)

    unsigned nbits = 9;
    int next_code = CODE_FIRST;
    int bump_at = early_change ? 511 : 512;

    uint8_t *op = out;
    uint8_t *op_end = out + out_cap;

    int old_len = 0;   /* length of the previous string; 0 = none yet */

    int64_t result = -1;
    uint32_t code = 0;

    for (;;) {
        /* Layout note (G4-style): the rare conditions carry UNLIKELY and
         * branch away out-of-line, so the hot path falls straight through:
         * refill-check -> code extract -> known-dictionary copy -> ADD_CODE. */
        if (LZW_UNLIKELY(bits_left < nbits)) {
            FILL();
            if (LZW_UNLIKELY(bits_left < nbits)) {
                if (!produced && op > out) result = (int64_t)(op - out);
                break;
            }
        }

        code = (uint32_t)(bitbuf >> (64 - nbits));
        bitbuf <<= nbits;
        bits_left -= nbits;

        /* Not a known dictionary code: literal, EOI, CLEAR, the special
         * code == next_code case, or a corrupt stream. Inverted test keeps
         * the known-string copy below as the inline fall-through. */
        if (LZW_UNLIKELY(code - (uint32_t)CODE_FIRST >=
                         (uint32_t)(next_code - CODE_FIRST))) {
            if (LZW_LIKELY(code < 256)) {
                if (LZW_UNLIKELY(op >= op_end)) {
                    if (!produced) result = (int64_t)out_cap;
                    goto rejected_code;
                }
                ADD_CODE();
                *op++ = (uint8_t)code;
                old_len = 1;
                continue;
            }
            if (code == CODE_EOI) {
                result = (int64_t)(op - out);
                break;
            }
            if (code == CODE_CLEAR) {
                next_code = CODE_FIRST;
                nbits = 9;
                bump_at = early_change ? 511 : 512;
                old_len = 0;
                continue;
            }
            if ((int)code == next_code && old_len != 0) {
                /* code == next_code: the entry being defined this very step.
                 * Its string is previous + previous[0]. previous[0] is read
                 * straight out of the previous string, so no first_char state
                 * is carried between iterations. */
                size_t n = (size_t)old_len;
                size_t need = n + 1;
                size_t room = (size_t)(op_end - op);
                uint8_t *src = op - n;
                if (LZW_UNLIKELY(need > room)) {
                    if (room > 0) memcpy(op, src, room);
                    op = op_end;
                    if (!produced) result = (int64_t)out_cap;
                    if (room == 0) goto rejected_code;
                    goto finish;
                }
                /* The last vector may extend past the string. Only its first
                 * n bytes matter and op[n] is set explicitly below. */
                if (room >= n + 16) {
                    for (size_t i = 0; i < n; i += 16)
                        LZW_COPY16(op + i, src + i);
                } else {
                    memcpy(op, src, n);
                }
                op[n] = src[0];
                ADD_CODE();
                op += need;
                old_len = (int)need;
                continue;
            }

            /* code > next_code (or next_code with no previous): invalid. */
            if (!produced && op > out) result = (int64_t)(op - out);
            goto rejected_code;
        }

        /* Known dictionary string: the overwhelming case. A single unsigned
         * compare tests CODE_FIRST <= code < next_code at once. */
        uint64_t info = d_info[code];
        uint32_t slen = INFO_LEN(info);
        const uint8_t *src = out + INFO_POS(info);
        size_t room = (size_t)(op_end - op);

        if (LZW_LIKELY(room >= (size_t)slen + 16)) {
            /* Enough headroom for the widest copy below. A known entry
             * lies fully inside the output already written (copy
             * distance >= slen), so for slen <= 16 a single 16-byte
             * load/store is correct with no distance test. */
            if (LZW_LIKELY(slen <= 16)) {
                LZW_COPY16(op, src);
            } else if (slen <= LZW_WILD_MAX) {
                /* 16-byte chunk copy; here distance >= slen > 16, so
                 * chunks never overlap and no memmove care is needed. */
                const uint8_t *s_ = src;
                uint8_t *d_ = op, *e_ = op + slen;
                do { LZW_COPY16(d_, s_); d_ += 16; s_ += 16; } while (d_ < e_);
            } else {
                memcpy(op, src, slen);
            }
        } else {
            if (LZW_UNLIKELY((size_t)slen > room)) {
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
    if (produced && op == op_end) {
        bits_left += nbits;
        bitbuf = (bitbuf >> nbits) | ((uint64_t)code << (64 - nbits));
    }
check_old_eoi:
    /* Some RIPs emit EOI at the previous width at the end of a full strip. */
    if (produced && result < 0 && op == op_end && nbits > 9 &&
        next_code == (1 << (nbits - 1)) - (early_change ? 1 : 0)) {
        if (bits_left < nbits)
            FILL();
        if (bp == bp_end && bits_left >= nbits - 1 && bits_left <= nbits + 6 &&
            (bitbuf >> (65 - nbits)) == CODE_EOI &&
            (bitbuf << (nbits - 1)) == 0)
            result = (int64_t)out_cap;
    }

finish:
#undef FILL
#undef ADD_CODE
    if (produced) *produced = (size_t)(op - out);
    return result;
}

static int64_t lzw_decompress_onepass(const uint8_t *data, size_t len, uint8_t *out, size_t cap,
                                      int early_change) {
    return lzw_decode_impl(data, len, out, cap, early_change, NULL);
}

int64_t lzw_decompress_prefix(const uint8_t *data, size_t len, uint8_t *out, size_t cap,
                              int early_change, size_t *produced) {
    return lzw_decode_impl(data, len, out, cap, early_change, produced);
}

/* Public API */
int64_t lzw_decompress_ex(const uint8_t *data, size_t len,
                          uint8_t *out, size_t out_cap,
                          int early_change) {
    if (!data || (!out && out_cap > 0))
        return -1;
    if (out_cap == 0)
        return 0;
    return lzw_decompress_onepass(data, len, out, out_cap, early_change);
}

/* ================================================================ */
/* Strip-level decompression                                        */
/* ================================================================ */

static int64_t lzw_decode_strip_safe(const uint8_t *sd, size_t sl,
                                     uint8_t *dst, size_t cap,
                                     int early_change,
                                     uint8_t **pscratch,
                                     size_t *pscratch_cap) {
    if (cap == 0)
        return 0;
    if (!dst)
        return -1;
    if (sl == 0) {
        memset(dst, 0, cap);
        return -1;
    }

    int64_t got = lzw_decompress_onepass(sd, sl, dst, cap, early_change);
    if (LZW_UNLIKELY(got != (int64_t)cap)) {
        /* Lazy scratch allocation: only touched when primary early_change fails */
        uint8_t *alt = NULL;
        uint8_t *own = NULL;
        if (pscratch && pscratch_cap) {
            if (*pscratch_cap < cap) {
                uint8_t *p = (uint8_t*)realloc(*pscratch, cap);
                if (p) {
                    *pscratch = p;
                    *pscratch_cap = cap;
                }
            }
            if (*pscratch_cap >= cap)
                alt = *pscratch;
        } else {
            own = (uint8_t*)malloc(cap);
            alt = own;
        }

        if (alt) {
            int64_t got2 = lzw_decompress_onepass(sd, sl, alt, cap, !early_change);
            if (got2 > got) {
                memcpy(dst, alt, (size_t)(got2 > 0 ? got2 : 0));
                got = got2;
            }
        }
        free(own);
    }

    if (got < 0)
        got = 0;
    if (got > (int64_t)cap)
        got = (int64_t)cap;
    if ((size_t)got < cap)
        memset(dst + got, 0, cap - (size_t)got);
    return got;
}

int lzw_decompress_one_strip(const uint8_t *filedata, size_t file_size,
                             uint32_t strip_offset, uint32_t strip_byte_count,
                             int width, int rows, uint8_t *out,
                             int early_change, uint8_t *scratch) {
    if (!filedata || !out)
        return -1;
    if (width <= 0 || rows <= 0)
        return -1;

    size_t row_bytes = ((size_t)width + 7) / 8;
    if (row_bytes == 0 || (size_t)rows > SIZE_MAX / row_bytes)
        return -1;
    size_t cap = row_bytes * (size_t)rows;
    if (cap == 0)
        return 0;

    size_t off = strip_offset;
    size_t cnt = strip_byte_count;
    if (off > file_size || cnt > file_size - off) {
        memset(out, 0, cap);
        return -1;
    }

    /* Preserve existing public signature: if caller passed scratch, use it as fixed cap */
    uint8_t *sc = scratch;
    size_t sc_cap = scratch ? cap : 0;
    int64_t got = lzw_decode_strip_safe(filedata + strip_offset,
                                        strip_byte_count,
                                        out, cap,
                                        early_change,
                                        scratch ? &sc : NULL,
                                        scratch ? &sc_cap : NULL);
    return got > 0 ? 0 : -1;
}

int lzw_decompress_strips(const uint8_t *filedata, size_t file_size,
                          const uint32_t *strip_offsets,
                          const uint32_t *strip_byte_counts,
                          int n_strips, int rows_per_strip,
                          int width, int height,
                          uint8_t *out, int early_change,
                          int *failed_strip) {
    if (failed_strip)
        *failed_strip = -1;
    if (!out)
        return -1;
    if (n_strips < 0 || width <= 0 || height < 0)
        return -1;
    if (height == 0)
        return 0;

    size_t row_bytes = ((size_t)width + 7) / 8;
    if (row_bytes == 0)
        return -1;
    if ((size_t)height > SIZE_MAX / row_bytes)
        return -1;
    size_t total_out = row_bytes * (size_t)height;

    /*
     * The strip arrays and filedata are only dereferenced when there is at
     * least one strip. A file with no StripOffsets (n_strips == 0) is a
     * legitimate malformed-input case and must not leave `out`
     * uninitialized: it falls through to the normal "layout doesn't cover
     * the image" path below (zero-filled, -1, failed_strip = 0). Missing
     * pointers with n_strips > 0 are a caller bug, but we still hand back
     * a fully-defined buffer rather than whatever was there before.
     */
    if (n_strips > 0 && (!filedata || !strip_offsets || !strip_byte_counts)) {
        memset(out, 0, total_out);
        if (failed_strip)
            *failed_strip = 0;
        return -1;
    }

    if (rows_per_strip <= 0) {
        memset(out, 0, total_out);
        if (failed_strip)
            *failed_strip = 0;
        return -1;
    }

    size_t alloc_n = (n_strips > 0) ? (size_t)n_strips : 1;
    if (alloc_n > SIZE_MAX / (3 * sizeof(int)))
        return -1;
    int *strip_y0 = (int*)malloc(3 * sizeof(int) * alloc_n);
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
               ((size_t)height - y) * row_bytes);
    }

    for (int i = 0; i < actual; i++) {
        size_t off = strip_offsets[i];
        size_t cnt = strip_byte_counts[i];
        strip_valid[i] = off <= file_size && cnt <= file_size - off;
    }

    int fail_idx = -1;

#ifdef _OPENMP
    /* Below ~1 MB of output a team costs more than it saves. */
    int max_threads = omp_get_max_threads();
    if (actual > 1 && total_out > ((size_t)1 << 20) && max_threads > 1) {
        int nt = max_threads < actual ? max_threads : actual;

#pragma omp parallel num_threads(nt)
        {
            uint8_t *scratch = NULL;
            size_t scratch_cap = 0;
            int local_fail = -1;

#pragma omp for schedule(dynamic)
            for (int i = 0; i < actual; i++) {
                uint8_t *dst = out + (size_t)strip_y0[i] * row_bytes;
                size_t cap = row_bytes * (size_t)strip_h[i];
                int64_t got;
                if (!strip_valid[i]) {
                    memset(dst, 0, cap);
                    got = 0;
                } else {
                    const uint8_t *sd = filedata + strip_offsets[i];
                    size_t sl = strip_byte_counts[i];
                    got = lzw_decode_strip_safe(sd, sl, dst, cap,
                                                early_change,
                                                &scratch, &scratch_cap);
                }
                if (got <= 0 && (local_fail < 0 || i < local_fail))
                    local_fail = i;
            }

            free(scratch); /* no-op (NULL) on all valid EarlyChange=1 files */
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
        uint8_t *scratch = NULL;
        size_t scratch_cap = 0;
        int seq_fail_idx = -1;

        for (int i = 0; i < actual; i++) {
            uint8_t *dst = out + (size_t)strip_y0[i] * row_bytes;
            size_t cap = row_bytes * (size_t)strip_h[i];
            int64_t got;
            if (!strip_valid[i]) {
                memset(dst, 0, cap);
                got = 0;
            } else {
                const uint8_t *sd = filedata + strip_offsets[i];
                size_t sl = strip_byte_counts[i];
                got = lzw_decode_strip_safe(sd, sl, dst, cap,
                                            early_change,
                                            &scratch, &scratch_cap);
            }
            if (got <= 0 && seq_fail_idx < 0)
                seq_fail_idx = i;
        }
        free(scratch);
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
