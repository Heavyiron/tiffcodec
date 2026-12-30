#include "deflate.h"
#include "strip_repeat.h"
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <limits.h>
#include <assert.h>
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <stdatomic.h>
#endif

#if defined(__AVX2__) || defined(__BMI2__)
#include <immintrin.h>
#elif defined(__SSSE3__)
#include <tmmintrin.h>
#endif
#if defined(__SSE2__)
#include <emmintrin.h>   /* include-guarded; guarantees SSE2 intrinsics on any -march */
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
#error "deflate.c assumes a little-endian host (unaligned 64-bit loads/stores)"
#endif

/* Export attribute for the public API. Override per build system, e.g.
 * -DDF_EXPORT='__attribute__((visibility("default")))' for a shared lib;
 * the default is plain C linkage, so the file compiles with no flags. */
#ifndef DF_EXPORT
#if defined(_WIN32) || defined(__CYGWIN__)
#define DF_EXPORT __declspec(dllexport)   /* a Windows DLL exports nothing unmarked */
#else
#define DF_EXPORT
#endif
#endif

#if defined(__GNUC__) || defined(__clang__)
#define DF_LIKELY(x)    __builtin_expect(!!(x), 1)
#define DF_UNLIKELY(x)  __builtin_expect(!!(x), 0)
#define DF_INLINE       static inline __attribute__((always_inline))
#define DF_NOINLINE     __attribute__((noinline))
#define DF_CTZ64(x)     __builtin_ctzll(x)
#elif defined(_MSC_VER)
#include <intrin.h>
#define DF_LIKELY(x)    (x)
#define DF_UNLIKELY(x)  (x)
#define DF_INLINE       static __forceinline
#define DF_NOINLINE     __declspec(noinline)
static __forceinline int DF_CTZ64(uint64_t x) { unsigned long i; _BitScanForward64(&i, x); return (int)i; }
#else
#define DF_LIKELY(x)    (x)
#define DF_UNLIKELY(x)  (x)
#define DF_INLINE       static inline
#define DF_NOINLINE
static inline int DF_CTZ64(uint64_t x) { int n = 0; while (!(x & 1)) { x >>= 1; n++; } return n; }
#endif
#if defined(__BMI2__)
#define XBITS(sv, tot, cb)  ((uint32_t)(_bzhi_u64((uint64_t)(sv), (unsigned)(tot)) >> (cb)))
#else
#define XBITS(sv, tot, cb)  ((uint32_t)(((sv) & (((uint64_t)1 << (tot)) - 1u)) >> (cb)))
#endif

/* MSVC compiles this file as plain C: no restrict keyword in C mode */
#if defined(_MSC_VER) && !defined(__clang__)
#define DF_RESTRICT
#else
#define DF_RESTRICT restrict
#endif
/* ================================================================
 * RFC 1951 constants
 * ================================================================ */

static const uint16_t len_base[29] = {
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
    35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258
};
static const uint8_t len_extra_bits[29] = {
    0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0
};
static const uint16_t dist_base[30] = {
    1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,
    257,385,513,769,1025,1537,2049,3073,4097,6145,8193,12289,16385,24577
};
static const uint8_t dist_extra_bits[30] = {
    0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13
};
static const uint8_t code_len_order[19] = {
    16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15
};

/* Reverse the low n bits of v (n in 1..16). */
DF_INLINE uint32_t rev_bits(uint32_t v, unsigned n) {
    v = ((v & 0x5555u) << 1) | ((v >> 1) & 0x5555u);
    v = ((v & 0x3333u) << 2) | ((v >> 2) & 0x3333u);
    v = ((v & 0x0F0Fu) << 4) | ((v >> 4) & 0x0F0Fu);
    v = ((v & 0x00FFu) << 8) | ((v >> 8) & 0x00FFu);
    return v >> (16 - n);
}

/* ================================================================
 * Decoder table entry layout (32 bit), shared by lit/len and dist tables:
 *   [7:0]   bits to consume: codeword + extra bits
 *   [11:8]  codeword bits, or sub-table index bits for F_SUB
 *   [12]    F_LIT   literal byte in [31:16]
 *   [13]    F_SUB   pointer to a sub-table starting at entry [31:16]
 *   [14]    F_EOB   end of block
 *   [15]    F_BAD   invalid code / unmapped slot
 *   [31:16] literal byte / length base / distance base / sub-table start
 * ================================================================ */
#define F_LIT 0x1000u
#define F_SUB 0x2000u
#define F_EOB 0x4000u
#define F_BAD 0x8000u

/* LIT_BITS is the LARGEST primary literal/length table; each dynamic block picks its own width (10..LIT_BITS) from the
 * room left in the output, since a block can never be larger than that: a wide table pays off only on big blocks
 * (on 8-bit gray data 12 bits are ~8% faster than 11, on 1-4 KB strips the 4096-entry build would dominate). */
#ifndef LIT_BITS
#define LIT_BITS   12
#endif
/* Literal entries with F_SUB set hold TWO literals ([31:16] = first | second << 8, [11:8] = length of the
 * first code, [7:0] = total bits): F_SUB is otherwise only used by sub-table pointers, which are not
 * literals. */
#define F_PAIR F_SUB
/* Length entries (no flag bits set) keep length-3 in [23:16]. A length entry with F_LL set is FUSED with the
 * literal that precedes it: [31:24] = that literal, [11:8] = total code bits (literal + length code), [4:0] =
 * total bits including the length's extra bits. F_LL lives in bit 6 of the low byte (total bits are < 32). */
/* F_LL sits in bit 6 and bit 5 is never set, so the low 6 bits of every entry are its bit count (< 32): a 64-bit
 * shift, which uses only the low 6 bits of the count, can take the entry itself. */
#ifndef DF_FUSE_LEN
#define DF_FUSE_LEN 1
#endif
#define F_LL   0x40u
#define NBITS(e) ((e) & 31u)
#define DIST_BITS  8
#define DIST_MASK  ((1u << DIST_BITS) - 1u)
#define LIT_CAP    ((1u << LIT_BITS) + 512)   /* >= ENOUGH(286, LIT_BITS, 15): 2342 for 11 bits */
#define DIST_CAP   1024          /* >= ENOUGH(30, 8, 15) */

/* level 10 = maximum compression (DP optimal parse) with no build flags */
#ifndef DF_OPTPARSE
#define DF_OPTPARSE 1                     /* level 10 = DP parse, no build flags needed */
#endif

#ifndef DF_MAX_LEVEL
#define DF_MAX_LEVEL (DF_OPTPARSE ? 10 : 9)   /* 10 = DP parse = maximum compression */
#endif
static uint32_t g_lit_tmpl[288];     /* per-symbol templates: value<<16 | flags | extra bits */
static uint32_t g_dist_tmpl[32];
static uint32_t g_cl_tmpl[19];
static uint32_t g_fixed_lit[LIT_CAP];
static uint32_t g_fixed_dist[DIST_CAP];

/* encoder tables */
static uint8_t  g_len_code[256];     /* length 3..258 -> length code 0..28 (index len-3) */
static uint8_t  g_dist_code[512];    /* zlib-style: d<=256: [d-1]; else [256+((d-1)>>7)] */
#if defined(__SSSE3__)
/* match copies with distance 2..15: byte i of the pattern is src[i % d]; the next 16 bytes are the same pattern
 * advanced by 16 % d, i.e. one more shuffle of the pattern itself */
static uint8_t g_rep_idx[16][16] __attribute__((aligned(16)));
static uint8_t g_rep_rot[16][16] __attribute__((aligned(16)));
#endif
static uint16_t g_fix_ll_code[288];  /* bit-reversed fixed Huffman codes */
static uint8_t  g_fix_ll_len[288];
static uint16_t g_fix_d_code[30];

#if defined(_WIN32)
static INIT_ONCE g_deflate_init = INIT_ONCE_STATIC_INIT;
#else
static atomic_int g_deflate_init = 0;
#endif

/* Builds a decode table. See entry layout above. Returns 0 or -1 (over-subscribed,
 * or incomplete -- except the RFC-permitted single 1-bit code for lit/dist). */
#if defined(__AVX2__)
/* Literal fusion pass, 8 slots per step. For a slot holding literal l1 the bits after its code are k = slot >> l1;
 * what follows is described by the single-symbol entry at k, read from a copy so earlier fusions do not leak in.
 * Two literals fuse (F_PAIR) when the second code fits in the remaining bits; literal + length fuse (F_LL) when the
 * length CODE fits (its extra bits are read from the bit buffer, not from the index). */
static void fuse_pass_avx2(uint32_t *tab, unsigned tbits) {
    const unsigned psize = 1u << tbits;
    uint32_t half[1u << (LIT_BITS - 1)];
    memcpy(half, tab, ((size_t)1 << (tbits - 1)) * sizeof(uint32_t));
    const __m256i vlit = _mm256_set1_epi32((int)F_LIT), v31 = _mm256_set1_epi32(31), v15 = _mm256_set1_epi32(15);
    const __m256i vhi = _mm256_set1_epi32(0x00FF0000), vfl = _mm256_set1_epi32(0xF000);
    const __m256i vpe = _mm256_set1_epi32((int)(F_LIT | F_PAIR)), vll = _mm256_set1_epi32((int)F_LL);
    const __m256i vtb = _mm256_set1_epi32((int)tbits), vkm = _mm256_set1_epi32((int)(psize / 2 - 1));
    const __m256i zero = _mm256_setzero_si256(), eight = _mm256_set1_epi32(8);
    __m256i sidx = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    for (unsigned s0 = 0; s0 < psize; s0 += 8, sidx = _mm256_add_epi32(sidx, eight)) {
        const __m256i e1 = _mm256_loadu_si256((const __m256i *)(tab + s0));
        const __m256i is_l1 = _mm256_cmpeq_epi32(_mm256_and_si256(e1, vlit), vlit);
        if (_mm256_testz_si256(is_l1, is_l1)) continue;
        const __m256i l1 = _mm256_and_si256(e1, v31);
        const __m256i k = _mm256_and_si256(_mm256_srlv_epi32(sidx, l1), vkm);
        const __m256i e2 = _mm256_i32gather_epi32((const int *)half, k, 4);
        const __m256i n2 = _mm256_and_si256(e2, v31);
        const __m256i c2 = _mm256_and_si256(_mm256_srli_epi32(e2, 8), v15);
        const __m256i room = _mm256_sub_epi32(vtb, l1);
        const __m256i is_lit2 = _mm256_cmpeq_epi32(_mm256_and_si256(e2, vlit), vlit);
        const __m256i is_len2 = _mm256_cmpeq_epi32(_mm256_and_si256(e2, vfl), zero);
        const __m256i n2_ok = _mm256_cmpeq_epi32(_mm256_cmpgt_epi32(n2, room), zero);
        const __m256i c2_ok = _mm256_cmpeq_epi32(_mm256_cmpgt_epi32(c2, room), zero);
        const __m256i cond_pe = _mm256_and_si256(_mm256_and_si256(is_l1, is_lit2), n2_ok);
        const __m256i cond_fe = _mm256_and_si256(_mm256_and_si256(is_l1, is_len2), _mm256_and_si256(c2_ok, _mm256_set1_epi32(DF_FUSE_LEN ? -1 : 0)));
        const __m256i l1n2 = _mm256_add_epi32(l1, n2);
        const __m256i hi1 = _mm256_and_si256(e1, vhi), hi2 = _mm256_and_si256(e2, vhi);
        const __m256i pe = _mm256_or_si256(_mm256_or_si256(vpe, hi1),
                           _mm256_or_si256(_mm256_slli_epi32(hi2, 8), _mm256_or_si256(_mm256_slli_epi32(l1, 8), l1n2)));
        const __m256i fe = _mm256_or_si256(_mm256_or_si256(hi2, _mm256_slli_epi32(hi1, 8)),
                           _mm256_or_si256(vll, _mm256_or_si256(_mm256_slli_epi32(_mm256_add_epi32(l1, c2), 8), l1n2)));
        __m256i res = _mm256_blendv_epi8(e1, pe, cond_pe);
        res = _mm256_blendv_epi8(res, fe, cond_fe);
        _mm256_storeu_si256((__m256i *)(tab + s0), res);
    }
}
#endif

static int build_table(uint32_t *tab, unsigned tbits, const uint8_t *lens, unsigned nsyms,
                       const uint32_t *tmpl, unsigned cap, int is_cl, int pairs)
{
    unsigned count[17] = {0};
    for (unsigned s = 0; s < nsyms; s++) count[lens[s]]++;
    unsigned nused = nsyms - count[0];
    count[0] = 0;

    const unsigned psize = 1u << tbits;
    if (nused == 0) {
        for (unsigned i = 0; i < psize; i++) tab[i] = F_BAD;
        return is_cl ? -1 : 0;
    }

    int left = 1; unsigned maxlen = 0;
    for (unsigned l = 1; l <= 15; l++) {
        left = (left << 1) - (int)count[l];
        if (left < 0) return -1;
        if (count[l]) maxlen = l;
    }
    if (left > 0 && (is_cl || maxlen != 1)) return -1;

    unsigned offs[17]; offs[1] = 0;
    for (unsigned l = 1; l <= 15; l++) offs[l + 1] = offs[l] + count[l];
    uint16_t sorted[288];
    for (unsigned s = 0; s < nsyms; s++) if (lens[s]) sorted[offs[lens[s]]++] = (uint16_t)s;

    unsigned rem[17]; memcpy(rem, count, sizeof rem);
    unsigned len = 0; uint32_t code = 0;
    unsigned next_free = psize, sub_start = 0, sub_bits = 0;
    uint32_t sub_prefix = 0xFFFFFFFFu;

    /* Primary table by doubling: symbols arrive in canonical order, i.e. by non-decreasing length, so the table
     * is kept at 2^cur_bits entries (every slot a replica of the codes shorter than cur_bits) and doubled by one
     * block copy whenever the length grows. A symbol then costs a single store. Unassigned slots stay F_BAD. */
    unsigned cur_bits = 0;
    tab[0] = F_BAD;
#if !defined(__AVX2__)
    struct { uint32_t r, e; uint8_t len; } lits[256];
    unsigned nlit = 0;
#endif

    for (unsigned i = 0; i < nused; i++) {
        while (rem[len] == 0) { len++; code <<= 1; }
        unsigned sym = sorted[i];
        uint32_t r = rev_bits(code, len);
        if (len <= tbits) {
            while (cur_bits < len) { memcpy(tab + (1u << cur_bits), tab, ((size_t)1 << cur_bits) * sizeof(uint32_t)); cur_bits++; }
            uint32_t e = tmpl[sym] + len + (len << 8);
            tab[r] = e;
#if !defined(__AVX2__)
            if (pairs && (e & F_LIT)) { lits[nlit].r = r; lits[nlit].e = e; lits[nlit].len = (uint8_t)len; nlit++; }
#endif
        } else {
            while (cur_bits < tbits) { memcpy(tab + (1u << cur_bits), tab, ((size_t)1 << cur_bits) * sizeof(uint32_t)); cur_bits++; }
            uint32_t prefix = r & (psize - 1);
            if (prefix != sub_prefix) {
                sub_bits = len - tbits;
                unsigned used = rem[len];
                while (used < (1u << sub_bits) && tbits + sub_bits < 15) {
                    sub_bits++;
                    used = (used << 1) + rem[tbits + sub_bits];
                }
                if (next_free + (1u << sub_bits) > cap) return -1;
                sub_prefix = prefix; sub_start = next_free; next_free += 1u << sub_bits;
                for (unsigned j = 0; j < (1u << sub_bits); j++) tab[sub_start + j] = F_BAD;
                tab[prefix] = F_SUB | (sub_start << 16) | tbits | (sub_bits << 8);
            }
            unsigned sl = len - tbits;
            if (sl > sub_bits) return -1;
            uint32_t e = tmpl[sym] + sl + (sl << 8);
            for (uint32_t j = r >> tbits; j < (1u << sub_bits); j += 1u << sl) tab[sub_start + j] = e;
        }
        code++; rem[len]--;
    }
    while (cur_bits < tbits) { memcpy(tab + (1u << cur_bits), tab, ((size_t)1 << cur_bits) * sizeof(uint32_t)); cur_bits++; }

#if defined(__AVX2__)
    if (pairs) fuse_pass_avx2(tab, tbits);
#else
    if (nlit) {
        /* Fuse two consecutive literals into one slot when both codes fit into the primary index: for the slots
         * of literal r1/l1, the bits after the first code are k = slot >> l1, and tab[k] says what follows. It is
         * genuine only if that is a literal whose length fits in the tbits - l1 bits that exist. Entries are read
         * from a copy (k < 2^(tbits-1)) so that earlier fusions do not leak into later ones. */
        uint32_t half[1u << (LIT_BITS - 1)];
        memcpy(half, tab, ((size_t)1 << (tbits - 1)) * sizeof(uint32_t));
        for (unsigned j = 0; j < nlit; j++) {
            const unsigned l1 = lits[j].len, lim = 1u << (tbits - l1), room = tbits - l1;
            const uint32_t e1 = lits[j].e, hi1 = e1 & 0x00FF0000u, base = F_LIT | F_PAIR | hi1 | (l1 << 8);
            uint32_t *dst = tab + lits[j].r;
            for (unsigned k = 0; k < lim; k++) {
                const uint32_t e2 = half[k];
                const unsigned c2 = (e2 >> 8) & 15, n2 = e2 & 31;       /* code bits / total bits of the second symbol */
                const uint32_t pe = base | ((e2 & 0x00FF0000u) << 8) | (l1 + n2);                 /* two literals */
                const uint32_t fe = (e2 & 0x00FF0000u) | (hi1 << 8) | F_LL | ((l1 + c2) << 8) | (l1 + n2); /* literal + length */
                const int is_lit = (e2 & F_LIT) != 0, is_len = (e2 & 0xF000u) == 0;
                const uint32_t pick = (is_lit && n2 <= room) ? pe : ((is_len && c2 <= room) ? fe : e1);
                dst[(size_t)k << l1] = pick;
            }
        }
    }
#endif
    return 0;
}

/* canonical codes, bit-reversed for the LSB-first writer */
static void make_codes(const uint8_t *lens, int n, uint16_t *codes) {
    unsigned bl_count[16] = {0};
    for (int i = 0; i < n; i++) bl_count[lens[i]]++;
    bl_count[0] = 0;
    unsigned next_code[16]; unsigned code = 0;
    for (int b = 1; b <= 15; b++) { code = (code + bl_count[b - 1]) << 1; next_code[b] = code; }
    for (int i = 0; i < n; i++)
        codes[i] = lens[i] ? (uint16_t)rev_bits(next_code[lens[i]]++, lens[i]) : 0;
}


static void deflate_init_tables(void) {
    for (int s = 0; s < 288; s++) {
        if (s < 256)       g_lit_tmpl[s] = F_LIT | ((uint32_t)s << 16);
        else if (s == 256) g_lit_tmpl[s] = F_EOB;
        else if (s <= 285) g_lit_tmpl[s] = ((uint32_t)(len_base[s - 257] - 3) << 16) | len_extra_bits[s - 257];
        else               g_lit_tmpl[s] = F_BAD;
    }
    for (int s = 0; s < 32; s++)
        g_dist_tmpl[s] = (s < 30) ? (((uint32_t)dist_base[s] << 16) | dist_extra_bits[s]) : F_BAD;
    for (int s = 0; s < 19; s++) g_cl_tmpl[s] = (uint32_t)s << 16;

#if defined(__SSSE3__)
    for (int d = 2; d < 16; d++)
        for (int i = 0; i < 16; i++) { g_rep_idx[d][i] = (uint8_t)(i % d); g_rep_rot[d][i] = (uint8_t)((16 + i) % d); }
#endif
    uint8_t ll[288], dl[32];
    for (int i = 0; i < 144; i++) ll[i] = 8;
    for (int i = 144; i < 256; i++) ll[i] = 9;
    for (int i = 256; i < 280; i++) ll[i] = 7;
    for (int i = 280; i < 288; i++) ll[i] = 8;
    for (int i = 0; i < 32; i++) dl[i] = 5;
    build_table(g_fixed_lit, LIT_BITS, ll, 288, g_lit_tmpl, LIT_CAP, 0, 1);
    build_table(g_fixed_dist, DIST_BITS, dl, 32, g_dist_tmpl, DIST_CAP, 0, 0);

    memcpy(g_fix_ll_len, ll, 288);
    make_codes(ll, 288, g_fix_ll_code);
    make_codes(dl, 30, g_fix_d_code);

    for (int c = 0; c < 29; c++)
        for (int l = len_base[c]; l < len_base[c] + (1 << len_extra_bits[c]) && l <= 258; l++)
            g_len_code[l - 3] = (uint8_t)c;
    g_len_code[258 - 3] = 28;
    for (int c = 0; c < 30; c++)
        for (int d = dist_base[c]; d < dist_base[c] + (1 << dist_extra_bits[c]); d++) {
            int idx = (d <= 256) ? d - 1 : 256 + ((d - 1) >> 7);
            g_dist_code[idx] = (uint8_t)c;
        }
}

#if defined(_WIN32)
static BOOL CALLBACK deflate_init_once(PINIT_ONCE once, PVOID parameter, PVOID *context) {
    (void)once;
    (void)parameter;
    (void)context;
    deflate_init_tables();
    return TRUE;
}
#endif

void deflate_init(void) {
#if defined(_WIN32)
    InitOnceExecuteOnce(&g_deflate_init, deflate_init_once, NULL, NULL);
#else
    if (atomic_load_explicit(&g_deflate_init, memory_order_acquire) == 2) return;
    int expected = 0;
    if (atomic_compare_exchange_strong_explicit(&g_deflate_init, &expected, 1,
                                                memory_order_relaxed, memory_order_relaxed)) {
        deflate_init_tables();
        atomic_store_explicit(&g_deflate_init, 2, memory_order_release);
    } else {
        while (atomic_load_explicit(&g_deflate_init, memory_order_acquire) != 2) { }
    }
#endif
}

/* ================================================================
 * Adler-32 (AVX2 maddubs / SSSE3 / scalar)
 * ================================================================ */
#define ADLER_BASE 65521u
#define ADLER_NMAX 5552u

#if defined(__AVX2__)
static uint32_t adler32_update_core(uint32_t adler, const uint8_t *p, size_t len) {
    uint64_t s1 = adler & 0xFFFFu, s2 = adler >> 16;
    const __m256i zero = _mm256_setzero_si256();
    const __m256i w8 = _mm256_setr_epi8(
        32,31,30,29,28,27,26,25,24,23,22,21,20,19,18,17,
        16,15,14,13,12,11,10, 9, 8, 7, 6, 5, 4, 3, 2, 1);
    const __m256i ones16 = _mm256_set1_epi16(1);
    // Adler over a constant run needs only its value and length.
    if (len >= 256) {
        const __m256i value = _mm256_set1_epi8((char)*p);
        size_t n = 0;
        while (n + 128 <= len) {
            __m256i diff = _mm256_or_si256(
                _mm256_or_si256(_mm256_xor_si256(value, _mm256_loadu_si256((const __m256i *)(p + n))),
                                _mm256_xor_si256(value, _mm256_loadu_si256((const __m256i *)(p + n + 32)))),
                _mm256_or_si256(_mm256_xor_si256(value, _mm256_loadu_si256((const __m256i *)(p + n + 64))),
                                _mm256_xor_si256(value, _mm256_loadu_si256((const __m256i *)(p + n + 96)))));
            if (!_mm256_testz_si256(diff, diff)) break;
            n += 128;
        }
        if (n) {
            uint64_t count = n % ADLER_BASE;
            uint64_t triangle = count * (count + 1) / 2;
            s2 = (s2 + count * s1 + triangle * *p) % ADLER_BASE;
            s1 = (s1 + count * *p) % ADLER_BASE;
            p += n;
            len -= n;
        }
    }
    while (len) {
        size_t chunk = len > ADLER_NMAX ? ADLER_NMAX : len;
        len -= chunk;
        if (chunk >= 32) {
            size_t vec = chunk & ~(size_t)31, groups = vec >> 5;
            __m256i vsum = zero, vpre = zero, vw = zero;
            size_t i = 0;
            for (; i + 128 <= vec; i += 128) {
                __m256i a = _mm256_loadu_si256((const __m256i *)(p + i));
                __m256i b = _mm256_loadu_si256((const __m256i *)(p + i + 32));
                __m256i c = _mm256_loadu_si256((const __m256i *)(p + i + 64));
                __m256i d = _mm256_loadu_si256((const __m256i *)(p + i + 96));
                __m256i sa = _mm256_sad_epu8(a, zero), sb = _mm256_sad_epu8(b, zero);
                __m256i sc = _mm256_sad_epu8(c, zero), sd = _mm256_sad_epu8(d, zero);
                __m256i pre = _mm256_add_epi64(_mm256_add_epi64(sa, sc),
                    _mm256_slli_epi64(_mm256_add_epi64(sa, sb), 1));
                vpre = _mm256_add_epi64(vpre, _mm256_add_epi64(_mm256_slli_epi64(vsum, 2), pre));
                vsum = _mm256_add_epi64(vsum, _mm256_add_epi64(_mm256_add_epi64(sa, sb), _mm256_add_epi64(sc, sd)));
                __m256i wa = _mm256_madd_epi16(_mm256_maddubs_epi16(a, w8), ones16);
                __m256i wb = _mm256_madd_epi16(_mm256_maddubs_epi16(b, w8), ones16);
                __m256i wc = _mm256_madd_epi16(_mm256_maddubs_epi16(c, w8), ones16);
                __m256i wd = _mm256_madd_epi16(_mm256_maddubs_epi16(d, w8), ones16);
                vw = _mm256_add_epi32(vw, _mm256_add_epi32(_mm256_add_epi32(wa, wb), _mm256_add_epi32(wc, wd)));
            }
            for (; i < vec; i += 32) {
                __m256i v = _mm256_loadu_si256((const __m256i *)(p + i));
                vpre = _mm256_add_epi64(vpre, vsum);
                vsum = _mm256_add_epi64(vsum, _mm256_sad_epu8(v, zero));
                __m256i wsum = _mm256_maddubs_epi16(v, w8);
                wsum = _mm256_madd_epi16(wsum, ones16);
                vw = _mm256_add_epi32(vw, wsum);
            }
            p += vec; chunk -= vec;
            uint64_t ts[4], tp[4]; uint32_t tw[8];
            _mm256_storeu_si256((__m256i *)ts, vsum);
            _mm256_storeu_si256((__m256i *)tp, _mm256_slli_epi64(vpre, 5));
            _mm256_storeu_si256((__m256i *)tw, vw);
            uint64_t wsum = 0;
            for (int k = 0; k < 8; k++) wsum += tw[k];
            s2 += 32ull * groups * s1 + (tp[0]+tp[1]+tp[2]+tp[3]) + wsum;
            s1 += ts[0]+ts[1]+ts[2]+ts[3];
            s1 %= ADLER_BASE; s2 %= ADLER_BASE;
        }
        while (chunk--) { s1 += *p++; s2 += s1; }
        s1 %= ADLER_BASE; s2 %= ADLER_BASE;
    }
    return (uint32_t)((s2 << 16) | s1);
}
#elif defined(__SSSE3__)
static uint32_t adler32_update_core(uint32_t adler, const uint8_t *p, size_t len) {
    uint64_t s1 = adler & 0xFFFFu, s2 = adler >> 16;
    const __m128i zero = _mm_setzero_si128();
    const __m128i wlo = _mm_setr_epi16(16,15,14,13,12,11,10,9);
    const __m128i whi = _mm_setr_epi16(8,7,6,5,4,3,2,1);
    while (len) {
        size_t chunk = len > ADLER_NMAX ? ADLER_NMAX : len;
        len -= chunk;
        if (chunk >= 16) {
            size_t vec = chunk & ~(size_t)15, groups = vec >> 4;
            __m128i vsum = zero, vpre = zero, vw = zero;
            for (size_t i = 0; i < vec; i += 16) {
                __m128i v = _mm_loadu_si128((const __m128i *)(p + i));
                vpre = _mm_add_epi64(vpre, vsum);
                vsum = _mm_add_epi64(vsum, _mm_sad_epu8(v, zero));
                __m128i mad = _mm_add_epi32(
                    _mm_madd_epi16(_mm_unpacklo_epi8(v, zero), wlo),
                    _mm_madd_epi16(_mm_unpackhi_epi8(v, zero), whi));
                vw = _mm_add_epi32(vw, mad);
            }
            p += vec; chunk -= vec;
            uint64_t ts[2], tp[2]; uint32_t tw[4];
            _mm_storeu_si128((__m128i *)ts, vsum);
            _mm_storeu_si128((__m128i *)tp, _mm_slli_epi64(vpre, 4));
            _mm_storeu_si128((__m128i *)tw, vw);
            s2 += 16ull * groups * s1 + (tp[0]+tp[1]) + (tw[0]+tw[1]+tw[2]+tw[3]);
            s1 += ts[0]+ts[1];
            s1 %= ADLER_BASE; s2 %= ADLER_BASE;
        }
        while (chunk--) { s1 += *p++; s2 += s1; }
        s1 %= ADLER_BASE; s2 %= ADLER_BASE;
    }
    return (uint32_t)((s2 << 16) | s1);
}
#else
static uint32_t adler32_update_core(uint32_t adler, const uint8_t *data, size_t len) {
    uint32_t a = adler & 0xFFFFu; uint64_t b = adler >> 16; size_t i = 0;
    while (i < len) {
        size_t chunk = len - i;
        if (chunk > ADLER_NMAX) chunk = ADLER_NMAX;
        const uint8_t *p = data + i; size_t j = 0;
        for (; j + 16 <= chunk; j += 16) {
            a += p[j+0]; b += a; a += p[j+1]; b += a;
            a += p[j+2]; b += a; a += p[j+3]; b += a;
            a += p[j+4]; b += a; a += p[j+5]; b += a;
            a += p[j+6]; b += a; a += p[j+7]; b += a;
            a += p[j+8]; b += a; a += p[j+9]; b += a;
            a += p[j+10]; b += a; a += p[j+11]; b += a;
            a += p[j+12]; b += a; a += p[j+13]; b += a;
            a += p[j+14]; b += a; a += p[j+15]; b += a;
        }
        for (; j < chunk; j++) { a += p[j]; b += a; }
        i += chunk; a %= ADLER_BASE; b %= ADLER_BASE;
    }
    return ((uint32_t)b << 16) | a;
}
#endif
static uint32_t adler32_calc(const uint8_t *p, size_t len) {
    return adler32_update_core(1u, p, len);
}

/* Fused adler + copy for the L0 stored writer: one pass over src feeds both
 * the checksum and the destination copy. Same accumulation math as
 * adler32_update_core, so a level-0 round-trip cross-checks the results. */
static uint32_t adler32_copy_fused(uint32_t adler, const uint8_t *p, size_t len,
                                   uint8_t *dst)
{
    uint64_t s1 = adler & 0xFFFFu, s2 = adler >> 16;
    size_t i = 0;
    while (i < len) {
        size_t chunk = len - i;
        if (chunk > ADLER_NMAX) chunk = ADLER_NMAX;
#if defined(__AVX2__)
        size_t vec = chunk & ~(size_t)31;
        const __m256i zero = _mm256_setzero_si256();
        const __m256i w8 = _mm256_setr_epi8(
            32,31,30,29,28,27,26,25,24,23,22,21,20,19,18,17,
            16,15,14,13,12,11,10, 9, 8, 7, 6, 5, 4, 3, 2, 1);
        const __m256i ones16 = _mm256_set1_epi16(1);
        __m256i vsum = zero, vpre = zero, vw = zero;
        for (size_t k = 0; k < vec; k += 32) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(p + i + k));
            _mm256_storeu_si256((__m256i *)(dst + i + k), v);
            vpre = _mm256_add_epi64(vpre, vsum);
            vsum = _mm256_add_epi64(vsum, _mm256_sad_epu8(v, zero));
            __m256i ws = _mm256_maddubs_epi16(v, w8);
            vw = _mm256_add_epi32(vw, _mm256_madd_epi16(ws, ones16));
        }
        uint64_t ts[4], tp[4]; uint32_t tw[8];
        _mm256_storeu_si256((__m256i *)ts, vsum);
        _mm256_storeu_si256((__m256i *)tp, _mm256_slli_epi64(vpre, 5));
        _mm256_storeu_si256((__m256i *)tw, vw);
        uint64_t wsum = 0;
        for (int k = 0; k < 8; k++) wsum += tw[k];
        s2 += 32ull * (vec >> 5) * s1 + (tp[0]+tp[1]+tp[2]+tp[3]) + wsum;
        s1 += ts[0]+ts[1]+ts[2]+ts[3];
#elif defined(__SSSE3__)
        size_t vec = chunk & ~(size_t)15;
        const __m128i zero = _mm_setzero_si128();
        const __m128i wlo = _mm_setr_epi16(16,15,14,13,12,11,10,9);
        const __m128i whi = _mm_setr_epi16(8,7,6,5,4,3,2,1);
        __m128i vsum = zero, vpre = zero, vw = zero;
        for (size_t k = 0; k < vec; k += 16) {
            __m128i v = _mm_loadu_si128((const __m128i *)(p + i + k));
            _mm_storeu_si128((__m128i *)(dst + i + k), v);
            vpre = _mm_add_epi64(vpre, vsum);
            vsum = _mm_add_epi64(vsum, _mm_sad_epu8(v, zero));
            __m128i mad = _mm_add_epi32(
                _mm_madd_epi16(_mm_unpacklo_epi8(v, zero), wlo),
                _mm_madd_epi16(_mm_unpackhi_epi8(v, zero), whi));
            vw = _mm_add_epi32(vw, mad);
        }
        uint64_t ts[2], tp[2]; uint32_t tw[4];
        _mm_storeu_si128((__m128i *)ts, vsum);
        _mm_storeu_si128((__m128i *)tp, _mm_slli_epi64(vpre, 4));
        _mm_storeu_si128((__m128i *)tw, vw);
        s2 += 16ull * (vec >> 4) * s1 + (tp[0]+tp[1]) + (tw[0]+tw[1]+tw[2]+tw[3]);
        s1 += ts[0]+ts[1];
#else
        size_t vec = 0;
#endif
        for (size_t j = i + vec; j < i + chunk; j++) {
            uint8_t b = p[j]; dst[j] = b; s1 += b; s2 += s1;
        }
        i += chunk;
        s1 %= ADLER_BASE; s2 %= ADLER_BASE;
    }
    return (uint32_t)((s2 << 16) | s1);
}

/* ================================================================
 * Inflate
 *
 * Bit buffer: 64-bit LSB-first accumulator, branch-free 8-byte refill
 * (bl ends in [56,63]; bits above bl are REAL following stream bits, so
 * re-ORing them on the next refill is idempotent). The hot loop runs while
 * >= 16 input bytes and >= 320 output bytes remain: no per-symbol bounds
 * checks, paired literals and bounded 16- or 32-byte vector copies.
 * The tail uses exact bounds; past the end of input the reader supplies
 * zero bytes and `extra` counts them so over-reading is detected.
 * ================================================================ */

typedef struct {
    const uint8_t *ip, *in_end;
    uint64_t bb;
    unsigned bl;
    unsigned extra;          /* zero bytes appended past the end of input */
} InfState;

DF_INLINE void st_refill(InfState *s) {
    if ((size_t)(s->in_end - s->ip) >= 8) {
        uint64_t v; memcpy(&v, s->ip, 8);
        s->bb |= v << s->bl;
        s->ip += (63 - s->bl) >> 3;
        s->bl |= 56;
    } else {
        while (s->bl <= 55) {
            if (s->ip < s->in_end) s->bb |= (uint64_t)*s->ip++ << s->bl;
            else s->extra++;
            s->bl += 8;
        }
    }
}
DF_INLINE int st_over(const InfState *s) { return s->extra && s->bl < (s->extra << 3); }
DF_INLINE uint32_t st_get(InfState *s, unsigned n) {      /* n <= 32 */
    if (s->bl < n) st_refill(s);
    uint32_t v = (uint32_t)(s->bb & (((uint64_t)1 << n) - 1u));
    s->bb >>= n; s->bl -= n;
    return v;
}

/* copy_match_fast writes PAST op+len. Worst-case total bytes written is
 * COPY_MAX (288), independent of len. Callers must guarantee room >= COPY_MAX,
 * NOT len + slack. FAST_OUT_MARGIN must exceed COPY_MAX plus a few literals. */
#define COPY_MAX 288


#if defined(__AVX2__)
#define CP32(d, s) _mm256_storeu_si256((__m256i *)(d), \
                       _mm256_loadu_si256((const __m256i *)(s)))
#define ST32(d, v) _mm256_storeu_si256((__m256i *)(d), (v))

/* The caller guarantees COPY_MAX writable bytes and a valid backward distance.
 * For dist >= 32, start with 64 bytes to avoid branching on short matches.
 * Keep the 32-byte copies in order since a later load can use earlier stores.
 * The loop rounds up to a multiple of 32, at most 288 bytes for len <= 258.
 * For dist == 1 the last store overlaps the unrolled fill or extends it to len. */
DF_INLINE void copy_match_fast(uint8_t *op, size_t dist, size_t len) {
    assert(dist >= 1);
    assert(len <= COPY_MAX);

    if (DF_LIKELY(dist >= 32)) {
        const uint8_t *src = op - dist;
        CP32(op, src);
        CP32(op + 32, src + 32);
        for (size_t i = 64; i < len; i += 32) CP32(op + i, src + i);
        return;
    }
    if (dist == 1) {
        __m256i v = _mm256_set1_epi8((char)op[-1]);
        if (len <= 32) { ST32(op, v); return; }
        if (len <= 64) { ST32(op, v); ST32(op + 32, v); return; }
        if (len <= 128) {
            ST32(op, v); ST32(op + 32, v);
            ST32(op + 64, v); ST32(op + 96, v);
            return;
        }
        ST32(op, v);       ST32(op + 32, v);
        ST32(op + 64, v);  ST32(op + 96, v);
        ST32(op + 128, v); ST32(op + 160, v);
        ST32(op + 192, v); ST32(op + 224, v);
        ST32(op + len - 32, v);
        return;
    }
    ptrdiff_t n = (ptrdiff_t)len;
    if (dist >= 16) {
        /* 16 <= dist < 32: each 16-byte chunk only reads bytes that are already final */
        const uint8_t *src = op - dist;
        do {
            _mm_storeu_si128((__m128i *)op, _mm_loadu_si128((const __m128i *)src));
            op += 16; src += 16; n -= 16;
        } while (n > 0);
        return;
    }
    /* 2 <= dist < 16: 16-byte periodic pattern from one load + one shuffle, then one shuffle per further chunk */
    __m128i cur = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(op - dist)),
                                   _mm_load_si128((const __m128i *)g_rep_idx[dist]));
    const __m128i rot = _mm_load_si128((const __m128i *)g_rep_rot[dist]);
    do {
        _mm_storeu_si128((__m128i *)op, cur);
        op += 16; n -= 16;
        cur = _mm_shuffle_epi8(cur, rot);
    } while (n > 0);
}
#else
/* Same 64-byte start, in ordered 16-byte copies for distances down to 16. */
DF_INLINE void copy_match_fast(uint8_t *op, size_t dist, size_t len) {
    const uint8_t *src = op - dist;
    if (DF_LIKELY(dist >= 16)) {
        memcpy(op, src, 16);           memcpy(op + 16, src + 16, 16);
        memcpy(op + 32, src + 32, 16); memcpy(op + 48, src + 48, 16);
        for (size_t i = 64; i < len; i += 32) {
            memcpy(op + i, src + i, 16);
            memcpy(op + i + 16, src + i + 16, 16);
        }
#if defined(__SSSE3__)
    } else if (dist >= 2) {
        __m128i cur = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)src), _mm_load_si128((const __m128i *)g_rep_idx[dist]));
        const __m128i rot = _mm_load_si128((const __m128i *)g_rep_rot[dist]);
        ptrdiff_t n = (ptrdiff_t)len;
        do { _mm_storeu_si128((__m128i *)op, cur); op += 16; n -= 16; cur = _mm_shuffle_epi8(cur, rot); } while (n > 0);
    } else if (dist == 1) {
        __m128i v = _mm_set1_epi8((char)src[0]);
        for (size_t i = 0; i < len; i += 32) {
            _mm_storeu_si128((__m128i *)(op + i), v);
            _mm_storeu_si128((__m128i *)(op + i + 16), v);
        }
    } else {
        for (size_t i = 0; i < len; i++) op[i] = src[i];
    }
}
#else
    } else if (dist >= 8) {
        uint8_t *end = op + len;
        do { memcpy(op, src, 8); op += 8; src += 8; } while (op < end);
    } else if (dist == 1) {
        uint64_t v = 0x0101010101010101ull * src[0];
        for (size_t i = 0; i < len; i += 8) memcpy(op + i, &v, 8);
    } else {
        size_t head = len < 8 ? len : 8, i = 0;
        for (; i < head; i++) op[i] = src[i];
        if (len > 8) {
            size_t d = dist; while (d < 8) d += dist;
            for (; i < len; i += 8) memcpy(op + i, op + i - d, 8);
        }
    }
}
#endif /* SSSE3 */
#endif /* AVX2 */
DF_INLINE void copy_match_exact(uint8_t *op, size_t dist, size_t len) {
    const uint8_t *src = op - dist;
    if (dist >= len) memcpy(op, src, len);
    else for (size_t i = 0; i < len; i++) op[i] = src[i];
}

#define FAST_IN_MARGIN   16
/* Two literal pairs and a fused literal can precede a wild match copy.
 * The larger fill of consecutive distance-1 matches checks its own bounds. */
#define FAST_OUT_MARGIN  320
_Static_assert(FAST_OUT_MARGIN >= COPY_MAX + 5,
               "FAST_OUT_MARGIN too small for COPY_MAX");
_Static_assert(FAST_IN_MARGIN >= 7 + 8,
               "FAST_IN_MARGIN must cover two refills in one iteration");

/* Returns 0 = end of block, 1 = output full, 2 = (fast only) hand over to the exact loop,
 * -1 = error. */
DF_INLINE int codes_loop(InfState *S, const uint32_t *DF_RESTRICT lt, const uint32_t *DF_RESTRICT dt, const uint32_t lmask,
                         uint8_t *out_start, uint8_t **opp, uint8_t *out_end, const int fast, int bounded)
{
    const uint8_t *ip = S->ip;
    const uint8_t *const in_end = S->in_end;
    uint64_t bb = S->bb;
    unsigned bl = S->bl, extra = S->extra;
    uint8_t *op = *opp;
    int rc;
    uint32_t e;
    size_t length, dist;

#define REFILL() do { \
        if (fast || (size_t)(in_end - ip) >= 8) { \
            uint64_t v_; memcpy(&v_, ip, 8); bb |= v_ << bl; ip += (63 - bl) >> 3; bl |= 56; \
        } else { \
            while (bl <= 55) { if (ip < in_end) bb |= (uint64_t)*ip++ << bl; else extra++; bl += 8; } \
        } } while (0)
#define CONSUME(n) do { bb >>= (n); bl -= (n); } while (0)
    /* the bounded loop works one symbol at a time: turn a two-literal entry back into its first literal */
#define UNPAIR(x) do { if (((x) & (F_LIT | F_PAIR)) == (F_LIT | F_PAIR)) \
        (x) = F_LIT | ((x) & 0x00FF0000u) | (((x) >> 8) & 0xF00u) | (((x) >> 8) & 0xFu); } while (0)

    for (;;) {
        if (fast) {
            if ((size_t)(in_end - ip) < FAST_IN_MARGIN || (size_t)(out_end - op) < FAST_OUT_MARGIN) { rc = 2; break; }
        } else {
            if (extra && bl < (extra << 3)) { rc = -1; break; }
            if (bounded && op == out_end) { rc = 1; break; }
        }
        REFILL();
        e = lt[bb & lmask];
        UNPAIR(e);
        if (e & F_LIT) {
            if (op == out_end) { rc = -1; break; }
            CONSUME(NBITS(e));
            if (!fast && extra && bl < (extra << 3)) { rc = -1; break; }
            *op++ = (uint8_t)(e >> 16);
            if (!fast) continue;
            e = lt[bb & lmask]; UNPAIR(e);
            if (e & F_LIT) {
                CONSUME(NBITS(e)); *op++ = (uint8_t)(e >> 16);
                e = lt[bb & lmask]; UNPAIR(e);
                if (e & F_LIT) { CONSUME(NBITS(e)); *op++ = (uint8_t)(e >> 16); continue; }
            }
        }
        if (e & F_SUB) {
            CONSUME(NBITS(e));                    /* a pointer entry holds the width of its primary table */
            e = lt[(e >> 16) + (bb & ((1u << ((e >> 8) & 15)) - 1u))];
            if (e & F_LIT) {
                if (op == out_end) { rc = -1; break; }
                CONSUME(NBITS(e));
                if (!fast && extra && bl < (extra << 3)) { rc = -1; break; }
                *op++ = (uint8_t)(e >> 16); continue;
            }
        }
        if (e & (F_EOB | F_BAD)) {
            if (e & F_BAD) { rc = -1; break; }
            CONSUME(NBITS(e));
            rc = (!fast && extra && bl < (extra << 3)) ? -1 : 0;
            break;
        }
		{   /* length = base + extra bits; a fused entry first emits its literal */
			uint64_t sv = bb; unsigned tot = NBITS(e);
			if (e & F_LL) {
				if (op == out_end) { rc = -1; break; }
				*op++ = (uint8_t)(e >> 24);
			}
			CONSUME(tot);
			length = (size_t)((e >> 16) & 0xFFu) + 3 + XBITS(sv, tot, (e >> 8) & 15);
		}
        if (bl < 28) REFILL();
        e = dt[bb & DIST_MASK];
        if (e & F_SUB) {
            CONSUME(DIST_BITS);
            e = dt[(e >> 16) + (bb & ((1u << ((e >> 8) & 15)) - 1u))];
        }
        if (e & F_BAD) { rc = -1; break; }
		{
			uint64_t sv = bb; unsigned tot = NBITS(e);
			CONSUME(tot);
			dist = (size_t)(e >> 16) + XBITS(sv, tot, (e >> 8) & 15);
		}
        if ((!fast && extra && bl < (extra << 3)) || dist == 0 || dist > (size_t)(op - out_start)) { rc = -1; break; }
        if (fast) {
            copy_match_fast(op, dist, length);
            op += length;
        } else {
            size_t room = (size_t)(out_end - op);
            if (length > room) { copy_match_exact(op, dist, room); op = out_end; rc = 1; break; }
			if (room >= COPY_MAX) copy_match_fast(op, dist, length);
			else copy_match_exact(op, dist, length);
            op += length;
        }
    }
#undef REFILL
#undef CONSUME
#undef UNPAIR
    S->ip = ip; S->bb = bb; S->bl = bl; S->extra = extra;
    *opp = op;
    return rc;
}

/* Two instantiations: while fewer than 32 KB have been produced a distance can point before the start of
 * the output and is checked; past that point every table distance (<= 32768) is valid by construction
 * and the check is gone. The checked variant returns (2) as soon as the output passes 32 KB so that
 * the caller can switch. */
#ifndef DF_EXC
#define DF_EXC 1
#endif
DF_INLINE int codes_fast_impl(InfState *S, const uint32_t *DF_RESTRICT lt, const uint32_t *DF_RESTRICT dt, const uint32_t lmask,
                              uint8_t *out_start, uint8_t **opp, uint8_t *out_end, const int check)
{
/* Fast loop with a PRELOADED litlen entry (the libdeflate scheme): the entry for the next symbol
 * is fetched before the match copy / next refill, so its load latency and the literal-vs-match
 * branch of the following iteration overlap with the copy instead of waiting behind it.
 * Invariants at the top of each iteration: bl >= 56 (every path ends with a refill), `e` = table entry for the next symbol
 * (looked up, not consumed). Exits with 2 (hand over to the exact loop) at a symbol boundary.
 * Returns 2 = margin reached, 0 = end of block, -1 = error. */
    const uint8_t *ip = S->ip;
    const uint8_t *const in_end = S->in_end;
    uint64_t bb = S->bb;
    unsigned bl = S->bl;
    uint8_t *op = *opp;
    int rc;
    uint32_t e;

/* only the low 6 bits of bl are meaningful here: entries are subtracted whole (their upper bits are garbage), as in
 * libdeflate, which saves the mask on every symbol */
#define FREFILL() do { uint64_t v_; memcpy(&v_, ip, 8); bb |= v_ << (bl & 63u); ip += ((~bl) >> 3) & 7u; bl |= 56; } while (0)
/* one or two literals per entry: always store two bytes (the second is overwritten by the next store when unused) */
#define FLIT(x) do { uint16_t l_ = (uint16_t)((x) >> 16); memcpy(op, &l_, 2); op += 1 + (((x) >> 13) & 1u); } while (0)
#define FCONSUME(n) do { bb >>= (n); bl -= (n); } while (0)
/* consume an entry: the shift count is the entry's low 6 bits and the compiler drops the (redundant) mask for SHRX, so
 * the entry feeds the shift directly; the bit counter uses a DIFFERENT mask (a bit count is always < 32) so the two
 * cannot be merged into one AND on the decode dependency chain. */
#define FCONSUME_E(x) do { bb >>= ((x) & 63u); bl -= (x); } while (0)
#if defined(__BMI2__)
#define FEXTRA(bits, entry) (_bzhi_u32((uint32_t)(bits), NBITS(entry)) >> (uint8_t)((entry) >> 8))
#else
#define FEXTRA(bits, entry) XBITS((bits), NBITS(entry), (uint8_t)((entry) >> 8))
#endif

    if ((size_t)(in_end - ip) < FAST_IN_MARGIN || (size_t)(out_end - op) < FAST_OUT_MARGIN) return 2;
    const uint8_t *const ip_lim = in_end - FAST_IN_MARGIN;      /* ip <= ip_lim  <=>  >= margin bytes left */
    uint8_t *op_lim = out_end - FAST_OUT_MARGIN;
    if (check && (size_t)(op_lim - out_start) > 32767) op_lim = out_start + 32767;   /* leave at the first symbol past 32 KB */
    FREFILL();
    e = lt[bb & lmask];
    for (;;) {
        if (ip > ip_lim || op > op_lim) { rc = 2; break; }
        uint64_t sv = bb;
        FCONSUME_E(e);
        if (e & F_LIT) {
            FLIT(e);
            e = lt[bb & lmask];
            if (e & F_LIT) {
                FCONSUME_E(e); FLIT(e);
                e = lt[bb & lmask];
                if (e & F_LIT) {
                    FCONSUME_E(e); FLIT(e);
                    e = lt[bb & lmask];
                    FREFILL();
                    continue;
                }
            }
            sv = bb;
            FCONSUME_E(e);
        }
#if DF_EXC
        if (DF_UNLIKELY(e & (F_SUB | F_EOB | F_BAD))) {   /* rare: sub-table pointer, end of block, invalid code */
            if (e & F_SUB) {                              /* pointer: primary bits already consumed */
                e = lt[(e >> 16) + (bb & ((1u << ((e >> 8) & 15)) - 1u))];
                sv = bb;
                FCONSUME_E(e);
                if (e & F_LIT) {
                    FLIT(e);
                    e = lt[bb & lmask];
                    FREFILL();
                    continue;
                }
            }
            if (e & (F_EOB | F_BAD)) { rc = (e & F_BAD) ? -1 : 0; break; }
        }
#else
        if (e & F_SUB) {                                  /* pointer: primary bits already consumed */
            e = lt[(e >> 16) + (bb & ((1u << ((e >> 8) & 15)) - 1u))];
            sv = bb;
            FCONSUME_E(e);
            if (e & F_LIT) {
                FLIT(e);
                e = lt[bb & lmask];
                FREFILL();
                continue;
            }
        }
        if (e & (F_EOB | F_BAD)) { rc = (e & F_BAD) ? -1 : 0; break; }
#endif
        {
            /* a fused entry also carries the literal in front of this match; always store it and advance by F_LL */
            *op = (uint8_t)(e >> 24);
            op += (e >> 6) & 1u;
            unsigned length = ((e >> 16) & 0xFFu) + 3 + FEXTRA(sv, e);
            e = dt[bb & DIST_MASK];
            /* Only primary-table literals fall through. Even after two 10-bit
             * literals and a 20-bit length, at least 16 bits remain for this lookup.
             * Refill before consuming the distance and preloading the next symbol. */
            if ((bl & 63u) < 15 + 13 + LIT_BITS) FREFILL();
            if (DF_UNLIKELY(e & (F_SUB | F_BAD))) {
                if (e & F_SUB) {
                    FCONSUME(DIST_BITS);
                    e = dt[(e >> 16) + (bb & ((1u << ((e >> 8) & 15)) - 1u))];
                }
                if (e & F_BAD) { rc = -1; break; }
            }
            sv = bb;
            FCONSUME_E(e);
            unsigned dist = (e >> 16) + FEXTRA(sv, e);
            if (check && (dist == 0 || dist > (size_t)(op - out_start))) { rc = -1; break; }
            e = lt[bb & lmask];                        /* preload next symbol before the copy */
            FREFILL();
            /* On solid areas, zero often codes both length 258 and distance 1.
             * Require both entries to consume exactly one bit with no extras.
             * After refill the low 32 bits are real, so 16 such pairs can be
             * folded into this distance-1 match. Guard the extra refill too. */
            enum { ONE_BIT = (1 << 8) | 1, RUN_BYTES = 16 * 258 };
            if (dist == 1 && DF_UNLIKELY((uint32_t)bb == 0) &&
                e == ((255u << 16) | ONE_BIT) && dt[0] == ((1u << 16) | ONE_BIT) &&
                (size_t)(out_end - op) >= length + RUN_BYTES && ip <= ip_lim) {
                memset(op, op[-1], length + RUN_BYTES);
                op += length + RUN_BYTES;
                FCONSUME(32);
                e = lt[bb & lmask];
                FREFILL();
                continue;
            }
            copy_match_fast(op, dist, length);
            op += length;
        }
    }
#undef FREFILL
#undef FLIT
#undef FCONSUME
#undef FCONSUME_E
#undef FEXTRA
    S->ip = ip; S->bb = bb; S->bl = bl & 63u;
    *opp = op;
    return rc;
}

static DF_NOINLINE int codes_fast_chk(InfState *S, const uint32_t *DF_RESTRICT lt, const uint32_t *DF_RESTRICT dt, const uint32_t lmask,
                                      uint8_t *out_start, uint8_t **opp, uint8_t *out_end)
{ return codes_fast_impl(S, lt, dt, lmask, out_start, opp, out_end, 1); }
static DF_NOINLINE int codes_fast_nochk(InfState *S, const uint32_t *DF_RESTRICT lt, const uint32_t *DF_RESTRICT dt, const uint32_t lmask,
                                        uint8_t *out_start, uint8_t **opp, uint8_t *out_end)
{ return codes_fast_impl(S, lt, dt, lmask, out_start, opp, out_end, 0); }

static int run_codes(InfState *S, const uint32_t *lt, const uint32_t *dt, const uint32_t lmask,
                     uint8_t *out_start, uint8_t **opp, uint8_t *out_end, int bounded)
{
    int rc = 2;
    if ((size_t)(*opp - out_start) < 32768) rc = codes_fast_chk(S, lt, dt, lmask, out_start, opp, out_end);
    if (rc == 2 && (size_t)(*opp - out_start) >= 32768) rc = codes_fast_nochk(S, lt, dt, lmask, out_start, opp, out_end);
    if (rc == 2) rc = codes_loop(S, lt, dt, lmask, out_start, opp, out_end, 0, bounded);
    return rc;
}

static int read_dynamic(InfState *s, uint32_t *lit_tab, uint32_t *dist_tab, unsigned lit_bits) {
    unsigned hlit  = st_get(s, 5) + 257;
    unsigned hdist = st_get(s, 5) + 1;
    unsigned hclen = st_get(s, 4) + 4;
    if (hlit > 286 || hdist > 30) return -1;

    uint8_t cl_lens[19] = {0};
    for (unsigned i = 0; i < hclen; i++) cl_lens[code_len_order[i]] = (uint8_t)st_get(s, 3);
    uint32_t cl_tab[128];
    if (build_table(cl_tab, 7, cl_lens, 19, g_cl_tmpl, 128, 1, 0) != 0) return -1;

    uint8_t lens[286 + 30];
    memset(lens, 0, sizeof lens);
    const unsigned total = hlit + hdist;
    unsigned idx = 0;
    while (idx < total) {
        st_refill(s);
        uint32_t e = cl_tab[s->bb & 127];
        if (e & F_BAD) return -1;
        unsigned n = (uint8_t)e; s->bb >>= n; s->bl -= n;
        unsigned sym = e >> 16;
        if (sym < 16) { lens[idx++] = (uint8_t)sym; }
        else {
            unsigned rep, val = 0;
            if (sym == 16) { if (!idx) return -1; val = lens[idx - 1]; rep = 3 + st_get(s, 2); }
            else if (sym == 17) rep = 3 + st_get(s, 3);
            else                rep = 11 + st_get(s, 7);
            if (idx + rep > total) return -1;
            memset(lens + idx, (int)val, rep); idx += rep;
        }
        if (st_over(s)) return -1;
    }
    if (lens[256] == 0) return -1;                         /* no end-of-block code */
    if (build_table(lit_tab, lit_bits, lens, hlit, g_lit_tmpl, LIT_CAP, 0, 1) != 0) return -1;
    if (build_table(dist_tab, DIST_BITS, lens + hlit, hdist, g_dist_tmpl, DIST_CAP, 0, 0) != 0) return -1;
    return 0;
}

static int64_t inflate_raw(const uint8_t *in, size_t len, uint8_t *out, size_t out_cap,
                           size_t *produced, size_t *consumed) {
    deflate_init();
    if (len == 0) return -1;

    InfState s; s.ip = in; s.in_end = in + len; s.bb = 0; s.bl = 0; s.extra = 0;
    uint8_t *op = out;
    uint8_t *const out_end = out + out_cap;
    uint32_t lit_tab[LIT_CAP];
    uint32_t dist_tab[DIST_CAP];

    for (;;) {
        uint32_t hdr = st_get(&s, 3);
        int final = (int)(hdr & 1);
        unsigned btype = hdr >> 1;
        int rc;

        if (btype == 0) {
            unsigned drop = s.bl & 7; s.bb >>= drop; s.bl -= drop;
            if (st_over(&s)) goto failed;
            /* give the whole buffered (real) bytes back to the input pointer */
            s.ip -= (s.bl >> 3) - s.extra;
            s.bb = 0; s.bl = 0; s.extra = 0;
            if ((size_t)(s.in_end - s.ip) < 4) goto failed;
            unsigned l  = s.ip[0] | ((unsigned)s.ip[1] << 8);
            unsigned nl = s.ip[2] | ((unsigned)s.ip[3] << 8);
            s.ip += 4;
            if ((l ^ 0xFFFFu) != nl) goto failed;
            size_t available = (size_t)(s.in_end - s.ip);
            size_t room = (size_t)(out_end - op);
            if (l > available) {
                if (produced) {
                    size_t prefix = available < room ? available : room;
                    memcpy(op, s.ip, prefix);
                    op += prefix;
                }
                goto failed;
            }
            if (l > room) {
                memcpy(op, s.ip, room);
                op = out_end;
                if (produced) goto failed;
                break;
            }
            memcpy(op, s.ip, l); op += l; s.ip += l;
            rc = 0;
        } else if (btype == 1) {
            rc = run_codes(&s, g_fixed_lit, g_fixed_dist, (1u << LIT_BITS) - 1u, out, &op, out_end, !produced);
        } else if (btype == 2) {
            const size_t room_out = (size_t)(out_end - op);
            const unsigned lit_bits = room_out >= ((size_t)128 << 10) ? LIT_BITS : (room_out >= ((size_t)16 << 10) ? 11u : 10u);
            if (read_dynamic(&s, lit_tab, dist_tab, lit_bits) != 0) goto failed;
            rc = run_codes(&s, lit_tab, dist_tab, (1u << lit_bits) - 1u, out, &op, out_end, !produced);
        } else goto failed;

        if (rc < 0 || st_over(&s) || (rc == 1 && produced)) goto failed;
        if (rc == 1 || (!produced && op == out_end) || final) break;
    }
    if (consumed) *consumed = (size_t)(s.ip - in) - ((s.bl >> 3) - s.extra);
    if (produced) *produced = (size_t)(op - out);
    return (int64_t)(op - out);

failed:
    if (produced) *produced = (size_t)(op - out);
    return -1;
}

int64_t deflate_decompress_prefix(const uint8_t *data, size_t len,
                                  uint8_t *out, size_t out_cap, size_t *produced) {
    if (!data || (!out && out_cap > 0) || len > PTRDIFF_MAX || out_cap > PTRDIFF_MAX) return -1;
    if (out_cap == 0) return 0;

    if (len >= 2 && (data[0] & 0x0F) == 8 && (data[0] >> 4) <= 7 &&
        (((uint32_t)data[0] << 8) | data[1]) % 31u == 0) {
        if ((data[1] & 0x20) != 0) return -1;
        size_t consumed;
        int64_t result = inflate_raw(data + 2, len - 2, out, out_cap, produced,
                                     produced ? &consumed : NULL);
        if (produced && result >= 0 && (len < 6 || consumed > len - 6)) return -1;
        return result;
    }
    return inflate_raw(data, len, out, out_cap, produced, NULL);
}

int64_t deflate_decompress_ex(const uint8_t *data, size_t len,
                              uint8_t *out, size_t out_cap) {
    return deflate_decompress_prefix(data, len, out, out_cap, NULL);
}

/* ================================================================
 * Deflate encoder
 *
 *  - LSB-first 64-bit bit writer; one unaligned 8-byte store per token,
 *    space is reserved per block, so no per-bit capacity checks.
 *  - LZ77: 12-byte and 4-byte hash chains over 16-bit positions, with one
 *    continuous window across blocks. The 12-byte chain skips candidates
 *    that only share a short prefix; the 4-byte chain is the fallback.
 *    Greedy for levels 1-4, lazy for 5-7, lazy2 for 8-9.
 *  - Blocks are cut by TOKEN count (not by input size): highly compressible
 *    1bpp data would otherwise pay a Huffman rebuild every few hundred
 *    symbols. Symbol frequencies are gathered while tokens are produced.
 *  - Every block is emitted as the cheapest of stored / fixed / dynamic
 *    (exact bit cost), so incompressible strips never expand and tiny
 *    strips (RowsPerStrip = 1) do not pay for a dynamic header.
 * ================================================================ */

#define WSIZE      32768
#define MAX_DIST   32768
#define MIN_MATCH  3
#define MAX_MATCH  258
#define TOK_MAX    32768
#define TOO_FAR    1024
#define LAZY_W     8
#ifndef INS_FULL_MAX
#define INS_FULL_MAX 16
#endif
#ifndef RUN_DIST
#define RUN_DIST 4
#endif
#ifndef INS_HEAD
#define INS_HEAD 4
#endif
#ifndef INS_TAIL
#define INS_TAIL 4
#endif

#ifdef DF_STATS
static unsigned long long st_lm, st_cand, st_prefilter_ok, st_ml, st_lit, st_match, st_lazy_hit;
#define DF_STAT(x) (x)
#else
#define DF_STAT(x) ((void)0)
#endif
typedef struct { uint16_t dist, val; } Token;

typedef struct {
    uint16_t *head, *head3, *prev;    /* head: 4-byte-hash chains; head3: single 3-byte probe */
    uint16_t *head12, *prev12;
    size_t    hp_cap;                 /* capacity of the larger head tables */
    Token    *tok;   size_t tok_cap;
    uint8_t  *out;   size_t out_cap;
#if DF_OPTPARSE
    void     *opt;   /* optimal parse context */
    unsigned  hint;  /* row pitch in bytes (distance hint); 0 = off */
#endif
} DefCtx;

#if DF_OPTPARSE
static void df_opt_free(void *p);
#endif
static void ctx_free(DefCtx *c) {
#if DF_OPTPARSE
    df_opt_free(c->opt);
#endif
    free(c->head); free(c->head3); free(c->prev);
    free(c->head12); free(c->prev12); free(c->tok); free(c->out);
    memset(c, 0, sizeof *c);
}

static int ctx_prepare(DefCtx *c, size_t len, int uniform, unsigned *hb_out, size_t *tok_cap) {
    size_t tc = len < TOK_MAX ? (len ? len : 1) : TOK_MAX;
    if (c->tok_cap < tc) {
        Token *t = (Token *)realloc(c->tok, tc * sizeof(Token));
        if (!t) return -1;
        c->tok = t; c->tok_cap = tc;
    }
    *tok_cap = tc;
    if (uniform) return 0;

    unsigned hb = 15;
    while (hb > 9 && ((size_t)1 << (hb - 1)) >= len) hb--;       /* 2^hb >= len, clamped to [512, 32768] */
    size_t hp = (size_t)1 << hb;
    size_t hp4 = (hb == 15) ? ((size_t)1 << 16) : hp;       /* 4-byte hash table: 2^16 buckets for big inputs */
    if (c->hp_cap < hp4) {
        uint16_t *h = (uint16_t *)realloc(c->head, hp4 * sizeof(uint16_t));
        if (!h) return -1;
        c->head = h;
        uint16_t *h3 = (uint16_t *)realloc(c->head3, hp * sizeof(uint16_t));
        if (!h3) return -1;
        c->head3 = h3;
        uint16_t *p = (uint16_t *)realloc(c->prev, hp * sizeof(uint16_t));
        if (!p) return -1;
        c->prev = p;
        uint16_t *hl = (uint16_t *)realloc(c->head12, hp4 * sizeof(uint16_t));
        if (!hl) return -1;
        c->head12 = hl;
        uint16_t *pl = (uint16_t *)realloc(c->prev12, hp * sizeof(uint16_t));
        if (!pl) return -1;
        c->prev12 = pl;
        c->hp_cap = hp4;
    }
    memset(c->head, 0, hp4 * sizeof(uint16_t));
    memset(c->head3, 0, hp * sizeof(uint16_t));
    memset(c->prev, 0, hp * sizeof(uint16_t));
    memset(c->head12, 0, hp4 * sizeof(uint16_t));
    memset(c->prev12, 0, hp * sizeof(uint16_t));
    *hb_out = hb;
    return 0;
}

/* ---------------- bit writer ---------------- */

typedef struct { uint8_t *buf; size_t pos; uint64_t acc; unsigned nb; } BW;

DF_INLINE void bw_flush(BW *w) {                          /* needs 8 spare bytes after pos */
    memcpy(w->buf + w->pos, &w->acc, 8);
    size_t k = w->nb >> 3;
    w->pos += k; w->acc >>= (k << 3); w->nb &= 7;
}
DF_INLINE void bw_put(BW *w, uint64_t v, unsigned n) {
    if (DF_UNLIKELY(w->nb + n > 56)) bw_flush(w);
    w->acc |= v << w->nb; w->nb += n;
}
/* Branchless put: always issues one 8-byte store; state after the call has
 * nb in [0,7]. Safe iff nb + n <= 63 (callers keep n <= 48: a fused
 * length+distance token is 20 + 28 bits, a literal pair 2 x 15). Writes
 * up to 8 bytes past w->pos -- caller's bw_reserve must have slack (we
 * reserve nt*6 + 1024 + 16, so a single put advancing pos by at most
 * (7 + 48) >> 3 = 6 bytes per token fits).
 * Note: the 8-byte store leaves garbage in high bytes of acc; it will be
 * overwritten by the next put (pos advanced by nb_new>>3). The final
 * stream byte(s) are handled explicitly by bw_flush / bw_align. */
DF_INLINE void bw_put_fast(BW *w, uint64_t v, unsigned n) {
    w->acc |= v << w->nb;
    w->nb += n;
    memcpy(w->buf + w->pos, &w->acc, 8);
    size_t bytes = w->nb >> 3;
    w->pos += bytes;
    w->acc >>= (bytes << 3);
    w->nb &= 7;
}
DF_INLINE void bw_put_fl(BW *w, uint64_t v, unsigned n) { bw_put(w, v, n); bw_flush(w); }
DF_INLINE void bw_align(BW *w) {                          /* pad to a byte boundary */
    bw_flush(w);
    if (w->nb) { w->pos++; w->acc = 0; w->nb = 0; }
}

static int bw_reserve(DefCtx *c, BW *w, size_t need) {
    need += 16;
    if (c->out_cap - w->pos >= need) return 0;
    size_t nc = c->out_cap ? c->out_cap : 4096;
    while (nc - w->pos < need) { if (nc > SIZE_MAX / 2) return -1; nc *= 2; }
    uint8_t *p = (uint8_t *)realloc(c->out, nc);
    if (!p) return -1;
    c->out = p; c->out_cap = nc; w->buf = p;
    return 0;
}

static int bw_reserve_exact(DefCtx *c, BW *w, size_t need) {
    need += 16;
    if (c->out_cap >= need) { w->buf = c->out; return 0; }
    uint8_t *p = (uint8_t *)realloc(c->out, need);
    if (!p) return -1;
    c->out = p; c->out_cap = need; w->buf = p;
    return 0;
}

/* ---------------- Huffman code lengths (length limited) ----------------
 * Radix-sorted leaves + two-queue merge; depths are assigned top-down; lengths
 * above maxlen are folded back with zlib's overflow fix-up, which keeps the
 * Kraft sum exact. freq values must be < 65536. */
static void build_lens(const uint32_t *freq, int n, int maxlen, uint8_t *lens) {
    memset(lens, 0, (size_t)n);
    uint16_t idx[288];
    int nz = 0;
    for (int i = 0; i < n; i++) if (freq[i]) idx[nz++] = (uint16_t)i;
    if (nz == 0) { if (n >= 2) lens[0] = lens[1] = 1; return; }
    if (nz == 1) { lens[idx[0]] = 1; lens[idx[0] == 0 ? 1 : 0] = 1; return; }

    uint16_t tmp[288];
    for (int pass = 0; pass < 2; pass++) {
        unsigned sh = (unsigned)pass * 8, cnt[256] = {0};
        uint16_t *src = pass ? tmp : idx, *dst = pass ? idx : tmp;
        for (int i = 0; i < nz; i++) { uint32_t f = freq[src[i]]; cnt[((f > 65535u ? 65535u : f) >> sh) & 255]++; }
        unsigned sum = 0;
        for (int b = 0; b < 256; b++) { unsigned cc = cnt[b]; cnt[b] = sum; sum += cc; }
        for (int i = 0; i < nz; i++) { uint32_t f = freq[src[i]]; dst[cnt[((f > 65535u ? 65535u : f) >> sh) & 255]++] = src[i]; }
    }

    uint32_t fr[576]; uint16_t par[576];
    for (int k = 0; k < nz; k++) fr[k] = freq[idx[k]];
    int lp = 0, mp = nz, mo = nz;
    while (mo < 2 * nz - 1) {
        int a, b;
        if (lp < nz && (mp >= mo || fr[lp] <= fr[mp])) a = lp++; else a = mp++;
        if (lp < nz && (mp >= mo || fr[lp] <= fr[mp])) b = lp++; else b = mp++;
        fr[mo] = fr[a] + fr[b]; par[a] = par[b] = (uint16_t)mo; mo++;
    }

    uint8_t depth[576]; unsigned bl_count[18] = {0}; int overflow = 0;
    depth[2 * nz - 2] = 0;
    for (int i = 2 * nz - 3; i >= 0; i--) {
        unsigned d = (unsigned)depth[par[i]] + 1;
        if (d > (unsigned)maxlen) { d = (unsigned)maxlen; overflow++; }
        depth[i] = (uint8_t)d;
        if (i < nz) bl_count[d]++;
    }
    while (overflow > 0) {
        int bits = maxlen - 1;
        while (bl_count[bits] == 0) bits--;
        bl_count[bits]--; bl_count[bits + 1] += 2; bl_count[maxlen]--;
        overflow -= 2;
    }
    int k = 0;                                     /* least frequent symbols get the longest codes */
    for (int l = maxlen; l >= 1; l--)
        for (unsigned cc = bl_count[l]; cc; cc--) lens[idx[k++]] = (uint8_t)l;
}

/* ---------------- dynamic header ---------------- */

typedef struct { uint8_t sym, nbits, val; } CLTok;

static int prep_header(const uint8_t *ll_len, int n_ll, const uint8_t *d_len, int n_d,
                       CLTok *toks, uint8_t *cl_len, uint16_t *cl_code, int *hclen_out,
                       uint64_t *hdr_bits)
{
    uint8_t comb[286 + 30];
    int total = n_ll + n_d, nt = 0;
    memcpy(comb, ll_len, (size_t)n_ll);
    memcpy(comb + n_ll, d_len, (size_t)n_d);

    for (int i = 0; i < total; ) {
        int cur = comb[i], run = 1;
        while (i + run < total && comb[i + run] == cur) run++;
        if (cur == 0) {
            int r = run;
            while (r >= 11) { int k = r > 138 ? 138 : r; toks[nt].sym = 18; toks[nt].nbits = 7; toks[nt].val = (uint8_t)(k - 11); nt++; r -= k; }
            if (r >= 3) { toks[nt].sym = 17; toks[nt].nbits = 3; toks[nt].val = (uint8_t)(r - 3); nt++; r = 0; }
            while (r-- > 0) { toks[nt].sym = 0; toks[nt].nbits = 0; toks[nt].val = 0; nt++; }
        } else {
            toks[nt].sym = (uint8_t)cur; toks[nt].nbits = 0; toks[nt].val = 0; nt++;
            int r = run - 1;
            while (r >= 3) { int k = r > 6 ? 6 : r; toks[nt].sym = 16; toks[nt].nbits = 2; toks[nt].val = (uint8_t)(k - 3); nt++; r -= k; }
            while (r-- > 0) { toks[nt].sym = (uint8_t)cur; toks[nt].nbits = 0; toks[nt].val = 0; nt++; }
        }
        i += run;
    }
    uint32_t cl_freq[19] = {0};
    for (int t = 0; t < nt; t++) cl_freq[toks[t].sym]++;
    build_lens(cl_freq, 19, 7, cl_len);
    make_codes(cl_len, 19, cl_code);
    int hclen = 19;
    while (hclen > 4 && cl_len[code_len_order[hclen - 1]] == 0) hclen--;
    uint64_t bits = 14 + 3u * (unsigned)hclen;
    for (int t = 0; t < nt; t++) bits += cl_len[toks[t].sym] + toks[t].nbits;
    *hclen_out = hclen; *hdr_bits = bits;
    return nt;
}

/* ---------------- block emission ---------------- */

typedef struct {
    uint32_t ll_freq[286];
    uint32_t d_freq[30];
    uint64_t extra_bits;
} BlkStats;

static void emit_tokens(BW *w, const Token *tok, size_t nt,
                        const uint16_t *llc, const uint8_t *lln,
                        const uint16_t *dc, const uint8_t *dn)
{
    for (size_t i = 0; i < nt; i++) {
        uint32_t d = tok[i].dist, v = tok[i].val;
        if (d == 0) {
            if (i + 1 < nt && tok[i + 1].dist == 0) {
                /* two literals in one put: <= 30 bits, one store instead of two */
                uint32_t v2 = tok[i + 1].val;
                uint64_t bits = (uint64_t)llc[v] | ((uint64_t)llc[v2] << lln[v]);
                bw_put_fast(w, bits, (unsigned)lln[v] + lln[v2]);
                i++;
            } else {
                bw_put_fast(w, llc[v], lln[v]);
            }
        } else {
            unsigned lc = g_len_code[v - 3], sym = 257 + lc;
            unsigned nl = lln[sym] + len_extra_bits[lc];
            uint64_t lv = llc[sym] | ((uint64_t)(v - len_base[lc]) << lln[sym]);
            unsigned dcd = d <= 256 ? g_dist_code[d - 1] : g_dist_code[256 + ((d - 1) >> 7)];
            unsigned nd = dn[dcd] + dist_extra_bits[dcd];
            uint64_t dv = dc[dcd] | ((uint64_t)(d - dist_base[dcd]) << dn[dcd]);
            /* length + distance in ONE store: nl <= 20, nd <= 28, nb <= 7
             * -> 55 bits <= 63, same bits, half the stores of two puts */
            bw_put_fast(w, lv | (dv << nl), nl + nd);
        }
    }
}

static int write_stored(DefCtx *c, BW *w, const uint8_t *data, size_t len, int final) {
    size_t pos = 0;
    do {
        size_t n = len - pos; if (n > 65535) n = 65535;
        int last = final && (pos + n == len);
        if (bw_reserve(c, w, n + 16)) return -1;
        bw_put(w, (uint64_t)last, 1); bw_put(w, 0, 2);
        bw_align(w);
        w->buf[w->pos++] = (uint8_t)n;          w->buf[w->pos++] = (uint8_t)(n >> 8);
        w->buf[w->pos++] = (uint8_t)~n;         w->buf[w->pos++] = (uint8_t)(~n >> 8);
        if (n) memcpy(w->buf + w->pos, data + pos, n);
        w->pos += n; pos += n;
    } while (pos < len);
    return 0;
}

/* L0: the stored layout is deterministic (2-byte zlib header, 64KB chunks,
 * 4-byte adler), so it is written straight into the caller's buffer in one
 * pass. The adler is fused with the copy: one read of src instead of two. */
static void write_stored_direct(const uint8_t *data, size_t len, uint8_t *dst) {
    uint8_t *p = dst;
    p[0] = 0x78; p[1] = 0x01; p += 2;
    uint32_t ad = 1;
    size_t pos = 0;
    do {
        size_t n = len - pos; if (n > 65535) n = 65535;
        unsigned last = (pos + n == len);
        p[0] = (uint8_t)last;
        p[1] = (uint8_t)n;   p[2] = (uint8_t)(n >> 8);
        p[3] = (uint8_t)~n;  p[4] = (uint8_t)((~n) >> 8);
        if (n) ad = adler32_copy_fused(ad, data + pos, n, p + 5);
        p += 5 + n; pos += n;
    } while (pos < len);
    p[0] = (uint8_t)(ad >> 24); p[1] = (uint8_t)(ad >> 16);
    p[2] = (uint8_t)(ad >> 8);  p[3] = (uint8_t)ad;
}

static size_t stored_stream_size(size_t len) {
    size_t nc = len ? (len + 65534) / 65535 : 1;
    return 6 + nc * 5 + len;
}

/* Exported for the TIFF layer: pre-layout strip offsets and write each strip
 * straight into the final buffer. Byte-identical to zlib level 0. */
DF_EXPORT int deflate_compress_stored_to(const uint8_t *data, size_t len,
                               uint8_t *dst, size_t dst_cap) {
    if ((!data && len) || !dst) return -1;
    size_t need = stored_stream_size(len);
    if (need > (size_t)INT_MAX || dst_cap < need) return -1;
    write_stored_direct(data, len, dst);
    return (int)need;
}

static int flush_block(DefCtx *c, BW *w, const uint8_t *data, size_t bstart, size_t bend,
                       const Token *tok, size_t nt, BlkStats *st, int final)
{
    const size_t blen = bend - bstart;
    st->ll_freq[256] = 1;

    uint64_t fix_bits = 3 + st->extra_bits, dyn_bits;
    for (int s = 0; s < 286; s++) fix_bits += (uint64_t)st->ll_freq[s] * g_fix_ll_len[s];
    for (int s = 0; s < 30; s++)  fix_bits += (uint64_t)st->d_freq[s] * 5;

    uint8_t ll_len[286], d_len[30];
    uint16_t ll_code[286], d_code[30];
    build_lens(st->ll_freq, 286, 15, ll_len);
    build_lens(st->d_freq, 30, 15, d_len);
    int n_ll = 286; while (n_ll > 257 && ll_len[n_ll - 1] == 0) n_ll--;
    int n_d = 30;   while (n_d > 1 && d_len[n_d - 1] == 0) n_d--;

    CLTok cl_toks[286 + 30]; uint8_t cl_len[19]; uint16_t cl_code[19];
    int hclen; uint64_t hdr_bits;
    int ncl = prep_header(ll_len, n_ll, d_len, n_d, cl_toks, cl_len, cl_code, &hclen, &hdr_bits);

    dyn_bits = 3 + hdr_bits + st->extra_bits;
    for (int s = 0; s < 286; s++) dyn_bits += (uint64_t)st->ll_freq[s] * ll_len[s];
    for (int s = 0; s < 30; s++)  dyn_bits += (uint64_t)st->d_freq[s] * d_len[s];

    uint64_t nchunks = blen ? (blen + 65534) / 65535 : 1;
    uint64_t stored_bits = blen * 8 + nchunks * 42 + 7;

    if (bw_reserve(c, w, nt * 6 + 1024)) return -1;

    if (stored_bits < fix_bits && stored_bits < dyn_bits)
        return write_stored(c, w, data + bstart, blen, final);

    if (fix_bits <= dyn_bits) {
        static const uint8_t fdn[30] = {5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5};
        bw_put(w, (uint64_t)final, 1); bw_put(w, 1, 2);
        emit_tokens(w, tok, nt, g_fix_ll_code, g_fix_ll_len, g_fix_d_code, fdn);
        bw_put(w, g_fix_ll_code[256], g_fix_ll_len[256]);
        bw_flush(w);
        return 0;
    }

    make_codes(ll_len, 286, ll_code);
    make_codes(d_len, 30, d_code);
    bw_put_fl(w, (uint64_t)final, 1); bw_put_fl(w, 2, 2);
    bw_put_fl(w, (uint64_t)(n_ll - 257), 5);
    bw_put_fl(w, (uint64_t)(n_d - 1), 5);
    bw_put_fl(w, (uint64_t)(hclen - 4), 4);
    for (int j = 0; j < hclen; j++) bw_put_fl(w, cl_len[code_len_order[j]], 3);
    for (int t = 0; t < ncl; t++) {
        bw_put(w, cl_code[cl_toks[t].sym], cl_len[cl_toks[t].sym]);
        if (cl_toks[t].nbits) bw_put(w, cl_toks[t].val, cl_toks[t].nbits);
        bw_flush(w);
    }
    emit_tokens(w, tok, nt, ll_code, ll_len, d_code, d_len);
    bw_put(w, ll_code[256], ll_len[256]);
    bw_flush(w);
    return 0;
}

/* ---------------- LZ77 matcher ---------------- */

typedef struct { uint16_t good, lazy, nice, chain; uint8_t is_lazy; uint8_t max_insert; uint8_t lazy2; } Cfg;

/* good: shrink the chain once a match this long is in hand; lazy: do not look for a
 * better match one byte ahead if the current one is >= lazy; nice: stop at this length;
 * max_insert: greedy levels only insert hash entries inside matches up to this length. */
#ifdef DF_TUNE
#define CFG_QUAL
#else
#define CFG_QUAL const
#endif
static CFG_QUAL Cfg g_cfg[10] = {
    /* good(unused) lazy(unused) nice chain(depth) lazy? max_ins lazy2 */
    {  0,   0,   0,    0, 0,  0,  0 },   /* 0: stored */
    {  0,   0,   8,    4, 0, 16,  0 },   /* 1-4: greedy */
    {  0,   0,  10,    6, 0, 16,  0 },
    {  0,   0,  14,   12, 0, 32,  0 },
    {  0,   0,  30,   16, 0, 64,  0 },
    {  0,   0,  30,   16, 1,  0,  0 },   /* 5-7: lazy */
    {  0,   0,  65,   24, 1,  0,  0 },
    {  0,   0, 258,   32, 1,  0,  0 },
    {  0,   0, 258,   32, 1,  0,  1 },   /* 8: lazy2, shallow */
    {  0,   0, 258,   96, 1,  0,  1 },   /* 9: lazy2 */
};

#ifdef DF_TUNE
void df_set_cfg(int lvl, int good, int lazy, int nice, int chain, int is_lazy, int max_insert, int lazy2) {
    g_cfg[lvl].lazy2=(uint8_t)lazy2;
    g_cfg[lvl].good=(uint16_t)good; g_cfg[lvl].lazy=(uint16_t)lazy; g_cfg[lvl].nice=(uint16_t)nice;
    g_cfg[lvl].chain=(uint16_t)chain; g_cfg[lvl].is_lazy=(uint8_t)is_lazy; g_cfg[lvl].max_insert=(uint8_t)max_insert;
}
#endif

#if defined(__GNUC__) || defined(__clang__)
#define DF_BSR(x) (31 - __builtin_clz((unsigned)(x)))
#else
static inline int DF_BSR(unsigned x) { int n = 0; while (x >>= 1) n++; return n; }
#endif

DF_INLINE uint32_t hash3_at(const uint8_t *p, size_t avail, unsigned hshift) {
    uint32_t v;
    if (avail >= 4) { memcpy(&v, p, 4); v &= 0xFFFFFFu; }
    else v = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16);
    return (v * 2654435761u) >> hshift;
}
DF_INLINE uint32_t hash4_at(const uint8_t *p, unsigned hshift) {       /* needs 4 bytes */
    uint32_t v; memcpy(&v, p, 4);
    return (v * 0x9E3779B1u) >> hshift;
}

DF_INLINE unsigned match_len(const uint8_t *a, const uint8_t *b, unsigned max_len) {
    unsigned l = 0;
#if defined(__AVX2__)
    /* Short matches can stop at the first differing vector. */
    while (l + 32 <= max_len) {
        __m256i x = _mm256_loadu_si256((const __m256i *)(a + l));
        __m256i y = _mm256_loadu_si256((const __m256i *)(b + l));
        uint32_t m = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(x, y));
        if (m != 0xFFFFFFFFu) return l + (unsigned)DF_CTZ64((uint64_t)(~m));
        l += 32;
    }
#endif
    while (l + 8 <= max_len) {
        uint64_t x, y; memcpy(&x, a + l, 8); memcpy(&y, b + l, 8);
        if (x != y) return l + (unsigned)(DF_CTZ64(x ^ y) >> 3);
        l += 8;
    }
    while (l < max_len && a[l] == b[l]) l++;
    return l;
}

typedef struct {
    uint16_t *head, *head3, *prev, *head12, *prev12;
    unsigned  pmask, hshift, hshift4, hshift12;
} MF;

#if defined(__GNUC__) || defined(__clang__)
#define DF_PREFETCH(a) __builtin_prefetch((a), 1, 3)
#else
#define DF_PREFETCH(a) ((void)0)
#endif

DF_INLINE uint32_t ld32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
DF_INLINE uint64_t ld64(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }

#define LONG_KEY 12
#define SHORT_CHAIN 32
DF_INLINE uint64_t lkey(const uint8_t *p) { return ld64(p) ^ ((uint64_t)ld32(p + 8) * 0xC2B2AE3D27D4EB4Full); }
DF_INLINE int lkey_eq(const uint8_t *a, const uint8_t *b) { return ld64(a) == ld64(b) && ld32(a + 8) == ld32(b + 8); }
DF_INLINE uint32_t lhash(uint64_t v, unsigned shift) { return (uint32_t)((v * 0x9E3779B185EBCA87ull) >> shift); }

/* Inserts pos and returns best_len unchanged if no longer match is found.
 * Requires total - pos >= 3; *dist_out is valid only when best_len grows.
 * Chain links store positions modulo 2^16. Verify candidates against the input
 * because hash collisions and window aliases can produce unrelated positions. */
DF_INLINE unsigned lm(const uint8_t *data, size_t pos, size_t total, const MF *mf,
                      unsigned best_len, unsigned nice, unsigned chain, unsigned *dist_out)
{
    DF_STAT(st_lm++);
    const uint8_t *p = data + pos;
    size_t avail = total - pos;
    uint16_t *DF_RESTRICT head = mf->head, *DF_RESTRICT head3 = mf->head3, *DF_RESTRICT prev = mf->prev;
    const unsigned pmask = mf->pmask;
    const unsigned max_len = avail < MAX_MATCH ? (unsigned)avail : MAX_MATCH;

    uint32_t h3 = hash3_at(p, avail, mf->hshift);
    uint16_t c3 = head3[h3];
    head3[h3] = (uint16_t)pos;

    if (avail >= 4) {
        const uint32_t seq4 = ld32(p);
        uint32_t h4 = (seq4 * 0x9E3779B1u) >> mf->hshift4;
        /* prev[] stores the ABSOLUTE (mod 2^16) position of the previous entry of the same hash, so a
         * chain step is `cp = prev[cp & pmask]` (and + load) and the distance is derived off the
         * critical path. Output is byte-identical to the former delta layout. */
        uint16_t cp = head[h4];
        unsigned d = (uint16_t)((uint16_t)pos - cp);
        prev[pos & pmask] = cp;
        head[h4] = (uint16_t)pos;
        if (avail >= 5) {
            uint32_t nx4 = ld32(p + 1);
            DF_PREFETCH(&head[(nx4 * 0x9E3779B1u) >> mf->hshift4]);
            DF_PREFETCH(&head3[((nx4 & 0xFFFFFFu) * 2654435761u) >> mf->hshift]);
        }
        if (avail >= LONG_KEY) {
            uint16_t *DF_RESTRICT head12 = mf->head12, *DF_RESTRICT prev12 = mf->prev12;
            const uint32_t h = lhash(lkey(p), mf->hshift12);
            uint16_t cp12 = head12[h];
            prev12[pos & pmask] = cp12;
            head12[h] = (uint16_t)pos;
            if (avail > LONG_KEY) DF_PREFETCH(&head12[lhash(lkey(p + 1), mf->hshift12)]);
            if (best_len < max_len) {
                unsigned d12 = (uint16_t)((uint16_t)pos - cp12), depth = chain;
                for (;;) {
                    if (d12 - 1 >= MAX_DIST || d12 > pos) break;
                    const uint8_t *cand12 = p - d12;
                    DF_STAT(st_cand++);
                    if (lkey_eq(cand12, p) && (best_len < LONG_KEY || ld32(cand12 + best_len - 3) == ld32(p + best_len - 3))) {
                        DF_STAT(st_ml++);
                        unsigned l = LONG_KEY + match_len(cand12 + LONG_KEY, p + LONG_KEY, max_len - LONG_KEY);
                        if (l > best_len) {
                            best_len = l; *dist_out = d12;
                            if (l >= nice || l >= max_len) return best_len;
                        }
                    }
                    if (--depth == 0) break;
                    cp12 = prev12[cp12 & pmask];
                    unsigned dn = (uint16_t)((uint16_t)pos - cp12);
                    if (dn <= d12) break;
                    d12 = dn;
                }
            }
            /* Any improvement on a long match must share its 12-byte key. */
            if (best_len >= LONG_KEY) return best_len;
            if (chain > SHORT_CHAIN) chain = SHORT_CHAIN;
        }
        if (best_len < max_len) {
            const uint8_t *cand;
            if (best_len < 4) {
                /* no match of length >= 4 yet: first candidate whose first 4 bytes agree */
                for (;;) {
                    if (d - 1 >= MAX_DIST || d > pos) goto probe3;
                    cand = p - d;
                    if (ld32(cand) == seq4) break;
                    if (--chain == 0) goto probe3;
                    cp = prev[cp & pmask];
                    unsigned dn = (uint16_t)((uint16_t)pos - cp);
                    if (dn <= d) goto probe3;               /* wrapped / no older entry */
                    d = dn;
                }
                DF_STAT(st_ml++);
                unsigned l = 4 + match_len(cand + 4, p + 4, max_len - 4);
                if (l > best_len) {
                    best_len = l; *dist_out = d;
                    if (l >= nice || l >= max_len) return best_len;
                }
                if (--chain == 0) return best_len;
                cp = prev[cp & pmask];
                unsigned dn = (uint16_t)((uint16_t)pos - cp);
                if (dn <= d) return best_len;
                d = dn;
            }
            /* have a length >= 4 match: later candidates must beat it, so test the last 4 bytes of
             * the would-be longer match first, then the first 4 */
            for (;;) {
                if (d - 1 >= MAX_DIST || d > pos) break;
                cand = p - d;
                DF_STAT(st_cand++);
                if (ld32(cand + best_len - 3) == ld32(p + best_len - 3) && ld32(cand) == seq4) {
                    DF_STAT(st_ml++);
                    unsigned l = 4 + match_len(cand + 4, p + 4, max_len - 4);
                    if (l > best_len) {
                        best_len = l; *dist_out = d;
                        if (l >= nice || l >= max_len) return best_len;
                    }
                }
                if (--chain == 0) break;
                cp = prev[cp & pmask];
                unsigned dn = (uint16_t)((uint16_t)pos - cp);
                if (dn <= d) break;
                d = dn;
            }
            return best_len;
        }
    }
probe3:
    if (best_len < MIN_MATCH) {                               /* 3-byte probe */
        size_t d = (uint16_t)((uint16_t)pos - c3);
        if (d - 1 < MAX_DIST && d <= pos) {
            const uint8_t *cand = p - d;
            if (cand[0] == p[0] && cand[1] == p[1] && cand[2] == p[2]) { best_len = 3; *dist_out = (unsigned)d; }
        }
    }
    return best_len;
}

DF_INLINE void ins_range(const uint8_t *data, size_t total, const MF *mf, size_t from, size_t to)
{
    if (total < 4 || from >= to) return;
    if (to > total - 3) to = total - 3;
    uint16_t *DF_RESTRICT head = mf->head, *DF_RESTRICT prev = mf->prev;
    uint16_t *DF_RESTRICT head12 = mf->head12, *DF_RESTRICT prev12 = mf->prev12;
    const unsigned pmask = mf->pmask, hs = mf->hshift4;
    /* Update both chains in position order, including hash collisions.
     * Only the 4-byte chain can be extended in the last LONG_KEY-1 bytes.
     * The 3-byte probe is updated only at searched positions. */
    size_t q = from;
    const size_t limit = total >= LONG_KEY ? total - (LONG_KEY - 1) : 0;
    const size_t end = to < limit ? to : limit;
    for (; q < end; q++) {
        uint32_t h = lhash(lkey(data + q), mf->hshift12);
        uint32_t h4 = hash4_at(data + q, hs);
        prev12[q & pmask] = head12[h];
        head12[h] = (uint16_t)q;
        prev[q & pmask] = head[h4];
        head[h4] = (uint16_t)q;
    }
    for (; q < to; q++) {
        uint32_t h4 = hash4_at(data + q, hs);
        prev[q & pmask] = head[h4];
        head[h4] = (uint16_t)q;
    }
}

/* True iff every one of the first n bytes at p equals ch.  Broadcast-constant
 * compares with four independent streams (AVX2, else SSE2), exiting on the
 * first mismatching vector: the old whole-buffer uniformity test was an
 * overlapping memcmp (data vs data+1), which the CRT cannot vectorize at full
 * width, while this runs at plain memory bandwidth. */
static int df_all_eq(const uint8_t *p, size_t n, uint8_t ch) {
#if defined(__AVX2__)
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
#elif defined(__SSE2__)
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

#ifndef DF_PRICE_STEP
#define DF_PRICE_STEP 512
#endif
#ifndef DF_PRICE_MAXL
#define DF_PRICE_MAXL 8
#endif

/* the match costs less than the literals it covers (under the current code lengths) */
DF_INLINE int df_worth(const uint8_t *data, size_t p, unsigned l, unsigned d,
                              const uint8_t *plit, const uint8_t *plen, const uint8_t *pdist) {
    unsigned b = plen[l] + pdist[d <= 256 ? g_dist_code[d - 1] : g_dist_code[256 + ((d - 1) >> 7)]];
    for (unsigned k = 0; k < l; k++) {
        if (b < plit[data[p + k]]) return 1;
        b -= plit[data[p + k]];
    }
    return 0;
}

/* Each window is parsed in three steps. (1) Outside runs of four or more
 * 00 or FF bytes, the forward scan inserts positions into the hash chains and
 * searches them for the longest match and for the nearest DF_OPT_NC ones. (2) A backward
 * dynamic program chooses literals and matches of the least price; the prices are the Huffman
 * code lengths of the block so far (1/8 bit units), refreshed after every window. (3) The chosen
 * tokens are emitted. In runs we also consider copies that span the transition
 * to a different byte. Step (2) is repeated with prices that include
 * the tokens of the previous pass. */
#if DF_OPTPARSE
#ifdef DF_OPT_DEBUG
#include <stdio.h>
#endif
#ifndef DF_OPT_WIN
#define DF_OPT_WIN 131072
#endif
#ifndef DF_OPT_DEPTH
#define DF_OPT_DEPTH 128
#endif
#ifndef DF_OPT_PASSES
#define DF_OPT_PASSES 2
#endif
#ifndef DF_OPT_NC
#define DF_OPT_NC 4
#endif
#ifndef DF_OPT_STEPS
#define DF_OPT_STEPS 16
#endif
#ifndef DF_OPT_INH
#define DF_OPT_INH 1
#endif
#ifndef DF_OPT_SORTED
#define DF_OPT_SORTED 1
#endif
#ifndef DF_OPT_LEVEL
#define DF_OPT_LEVEL 10
#endif
#ifndef DF_OPT_NCAP
#define DF_OPT_NCAP 258
#endif
#ifndef DF_OPT_EXTEND
#define DF_OPT_EXTEND 1
#endif
/* Distance hint (row pitch in bytes) is a RUNTIME parameter now: DefCtx.hint, set by the
 * strip entry to row_bytes (the previous row is the typical match source); 0 = off.
 * DF_OPT_HINT, when compiled in, is only the fallback of the single-shot entry. */
#ifndef DF_OPT_HINT
#define DF_OPT_HINT 0                      /* single-shot fallback; 0 = off */
#endif
#define DF_OPT_INF 0x7fffff00u

typedef struct {
    uint32_t *cand, *nearest, *cost, *chosen, *hint;   /* per window position: len | dist << 16;
                                              * nearest holds DF_OPT_NC entries per position */
    Token    *wtok, *btok;                 /* tokens of the current and of the best pass */
    size_t    cap;
    uint32_t  lit[256], len_cost[259], run_arc[259], dslot[30];
} OptCtx;

static void df_opt_free(void *p) {
    OptCtx *o = (OptCtx *)p;
    if (!o) return;
    free(o->cand); free(o->wtok);
}

static int df_opt_prepare(DefCtx *c, size_t win) {
    if (!c->opt) {
        c->opt = calloc(1, sizeof(OptCtx));
        if (!c->opt) return -1;
    }
    OptCtx *o = (OptCtx *)c->opt;
    if (o->cap < win) {
        uint32_t *m = (uint32_t *)realloc(o->cand, (win * (4 + DF_OPT_NC) + 1) * sizeof(uint32_t));
        if (!m) return -1;
        o->cand = m; o->nearest = m + win; o->cost = m + win + win * DF_OPT_NC;
        o->chosen = o->cost + win + 1; o->hint = o->chosen + win;
        Token *t = (Token *)realloc(o->wtok, win * 2 * sizeof(Token));
        if (!t) return -1;
        o->wtok = t; o->btok = t + win;
        o->cap = win;
    }
    return 0;
}

/* Prices from the Huffman code lengths of the statistics; symbols not seen yet cost
 * 8 bits (literals and lengths) or 6 bits (distances). Without any statistics: a seed. */
static void df_opt_price(OptCtx *o, const BlkStats *st) {
    int used = 0;
    for (int i = 0; i < 286; i++) used += st->ll_freq[i] != 0;
    if (used) {
        uint32_t fl[286], fd[30];
        uint8_t ll[286], dl[30];
        memcpy(fl, st->ll_freq, sizeof fl);
        memcpy(fd, st->d_freq, sizeof fd);
        fl[256]++;
        build_lens(fl, 286, 15, ll);
        build_lens(fd, 30, 15, dl);
        for (int i = 0; i < 256; i++) o->lit[i] = 8u * (ll[i] ? ll[i] : 8);
        for (int l = 3; l <= MAX_MATCH; l++) {
            unsigned lc = g_len_code[l - 3];
            unsigned b = ll[257 + lc] ? ll[257 + lc] : 8;
            o->len_cost[l] = 8u * b + 8u * len_extra_bits[lc];
        }
        for (int i = 0; i < 30; i++) o->dslot[i] = 8u * (dl[i] ? dl[i] : 6) + 8u * dist_extra_bits[i];
    } else {
        for (int i = 0; i < 256; i++) o->lit[i] = 48;
        for (int l = 3; l <= MAX_MATCH; l++) o->len_cost[l] = 48 + 8u * len_extra_bits[g_len_code[l - 3]];
        for (int i = 0; i < 30; i++) o->dslot[i] = 40 + 8u * dist_extra_bits[i];
    }
    for (int l = 3; l <= MAX_MATCH; l++) o->run_arc[l] = o->len_cost[l] + o->dslot[0];
}

DF_INLINE uint32_t df_opt_dcost(const OptCtx *o, unsigned d) {
    return o->dslot[d <= 256 ? g_dist_code[d - 1] : g_dist_code[256 + ((d - 1) >> 7)]];
}

/* min(best, min over lo <= l <= hi of len_cost[l] + cost[l]); needs lo >= 3 */
DF_INLINE uint32_t df_opt_min_range(const uint32_t *len_cost, const uint32_t *cost, unsigned lo, unsigned hi,
                                    uint32_t best) {
    if (hi < lo) return best;
    if (hi - lo < 9) {
        for (unsigned l = lo; l <= hi; l++) {
            uint32_t c = len_cost[l] + cost[l];
            if (c < best) best = c;
        }
        return best;
    }
#if defined(__AVX2__)
    __m256i v = _mm256_set1_epi32((int)DF_OPT_INF);
    unsigned at = lo;
    for (; at + 8 <= hi + 1; at += 8) {
        __m256i a = _mm256_loadu_si256((const __m256i *)(len_cost + at));
        __m256i b = _mm256_loadu_si256((const __m256i *)(cost + at));
        v = _mm256_min_epu32(v, _mm256_add_epi32(a, b));
    }
    __m256i a = _mm256_loadu_si256((const __m256i *)(len_cost + hi - 7));
    __m256i b = _mm256_loadu_si256((const __m256i *)(cost + hi - 7));
    v = _mm256_min_epu32(v, _mm256_add_epi32(a, b));
    __m128i lo4 = _mm_min_epu32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    lo4 = _mm_min_epu32(lo4, _mm_shuffle_epi32(lo4, 0x4e));
    uint32_t r = (uint32_t)_mm_cvtsi128_si32(_mm_min_epu32(lo4, _mm_shuffle_epi32(lo4, 0xb1)));
    return r < best ? r : best;
#else
    for (unsigned l = lo; l <= hi; l++) {
        uint32_t c = len_cost[l] + cost[l];
        if (c < best) best = c;
    }
    return best;
#endif
}

/* min over 3 <= l <= limit of len_cost[l] + cost[l] */
DF_INLINE uint32_t df_opt_min_len(const uint32_t *len_cost, const uint32_t *cost, unsigned limit) {
    return limit < MIN_MATCH ? DF_OPT_INF : df_opt_min_range(len_cost, cost, MIN_MATCH, limit, DF_OPT_INF);
}

DF_INLINE int df_opt_run(const uint8_t *p, size_t avail) {
    if (avail < 4) return 0;
    uint32_t word = ld32(p);
    return word == 0 || word == UINT32_MAX;
}

typedef struct { unsigned d, tail, cover; } RunEnd;

static void df_opt_dp(const uint8_t *data, size_t a, size_t b, size_t total, OptCtx *o) {
    const uint32_t *cand = o->cand, *nearest = o->nearest, *hint = o->hint;
    uint32_t *cost = o->cost, *chosen = o->chosen;
    const size_t n = b - a;
    cost[n] = 0;
    size_t e = b;                         /* end of the current run, clipped to this window */
    RunEnd re[DF_OPT_NC + 2];
    int nr = 0;                            /* number of entries in re */
    for (size_t p = b; p-- > a; ) {
        const size_t i = p - a;
        if (p == 0) {                       /* no distance is valid at the first byte */
            cost[0] = o->lit[data[0]] + cost[1];
            chosen[0] = 0;
            continue;
        }
        uint32_t best = o->lit[data[p]] + cost[i + 1];
        uint32_t ch = 0;
        if (data[p] != data[p - 1]) {
            /* The key at p - 3 includes the first different byte, so the
             * forward scan has populated its candidates. Extend them back
             * into the run, up to the longest encodable copy. */
            e = p;
            nr = 0;
            const uint8_t v = data[p - 1];
            if (i >= 3 && (v == 0 || v == 255) && data[p - 2] == v && data[p - 3] == v) {
                size_t j = i - 3;
                for (int t = 0; t <= DF_OPT_NC + 1; t++) {
                    uint32_t c = t < DF_OPT_NC ? nearest[j * DF_OPT_NC + t] : t == DF_OPT_NC ? cand[j] : hint[j];
                    if (!c) continue;
                    unsigned nd = c >> 16, nl = c & 0xFFFFu;
                    if (nl < 4) continue;                 /* must reach p itself */
                    int dup = 0;
                    for (int q = 0; q < nr; q++) if (re[q].d == nd) { dup = 1; break; }
                    if (dup) continue;
                    size_t s = p - 3 - nd, cv = 0;
                    const uint64_t word = v * UINT64_C(0x0101010101010101);
                    while (cv + 8 <= MAX_MATCH && s >= cv + 8 && ld64(data + s - cv - 8) == word) cv += 8;
                    while (cv < MAX_MATCH && s >= cv + 1 && data[s - cv - 1] == v) cv++;
                    /* Three bytes of nl are already included in k. */
                    re[nr].d = nd; re[nr].tail = nl - 3; re[nr].cover = (unsigned)cv;
                    nr++;
                }
            }
        }
        if (df_opt_run(data + p, total - p)) {
            const size_t k = e - p;
            if (data[p - 1] == data[p] && k >= MIN_MATCH) {
                unsigned l = k < MAX_MATCH ? (unsigned)k : MAX_MATCH;
                /* Price against the actual suffix, including paths that
                 * leave the run early via a copy from a previous row. */
                uint32_t cr = l < MAX_MATCH ? df_opt_min_len(o->run_arc, cost + i, l)
                                            : o->run_arc[l] + cost[i + l];
                if (cr <= best) { best = cr; ch = (1u << 16) | l; }
            }
            for (int t = 0; k < MAX_MATCH && t < nr; t++) {
                const size_t k3 = k - 3;
                if (re[t].cover < k3) continue;
                size_t L = k + re[t].tail;
                if (L > MAX_MATCH) L = MAX_MATCH;
                if (L > b - p) L = b - p;
                if (L < 4) continue;
                uint32_t cd = o->len_cost[L] + df_opt_dcost(o, re[t].d) + cost[i + L];
                if (cd < best) { best = cd; ch = ((uint32_t)re[t].d << 16) | (uint32_t)L; }
            }
        } else {
            /* A match may start here. The candidates (the nearest ones and the longest one) are
             * sorted by length, so each one only adds its new lengths to the running minimum:
             * a shorter length at the same distance is never dearer. */
            uint32_t cs[DF_OPT_NC + 2];
            int nc = 0;
            for (int t = 0; t < DF_OPT_NC; t++) if (nearest[i * DF_OPT_NC + t]) cs[nc++] = nearest[i * DF_OPT_NC + t];
            for (int k = 0; k < 2; k++) {
                uint32_t extra = k ? hint[i] : cand[i];
                if (!extra) continue;
                int dup = 0;
                for (int q = 0; q < nc; q++) if ((cs[q] >> 16) == (extra >> 16)) { dup = 1; break; }
                if (!dup) cs[nc++] = extra;
            }
            for (int t = 1; t < nc; t++) {               /* insertion sort by length */
                uint32_t c = cs[t];
                int q = t;
                while (q > 0 && (cs[q - 1] & 0xFFFFu) > (c & 0xFFFFu)) { cs[q] = cs[q - 1]; q--; }
                cs[q] = c;
            }
            uint32_t bestm = DF_OPT_INF, win = 0, run = DF_OPT_INF;
            unsigned prev = MIN_MATCH - 1;
            for (int t = 0; t < nc; t++) {
                unsigned l = cs[t] & 0xFFFFu, d = cs[t] >> 16;
                unsigned limit = l < b - p ? l : (unsigned)(b - p);
                if (limit < MIN_MATCH) continue;
                if (limit > prev) {
#if DF_OPT_SORTED
                    run = df_opt_min_range(o->len_cost, cost + i, prev + 1, limit, run);
#else
                    run = df_opt_min_len(o->len_cost, cost + i, limit);
#endif
                    prev = limit;
                }
                uint32_t cst = run + df_opt_dcost(o, d);
                if (cst <= bestm) { bestm = cst; win = (cs[t] & 0xFFFF0000u) | limit; }
            }
            /* a match wins a tie with a literal; among matches the longest one does */
            if (bestm <= best) { best = bestm; ch = win; }
        }
        cost[i] = best;
        chosen[i] = ch;
    }
}

/* Tokens of the chosen path. A stored length is an upper bound: the length that attains
 * the stored cost is found by searching downwards, so equal costs keep the longest match. */
static size_t df_opt_tokens(const uint8_t *data, size_t a, size_t b, const OptCtx *o, Token *out) {
    size_t n = 0;
    for (size_t p = a; p < b; ) {
        const size_t i = p - a;
        uint32_t ch = o->chosen[i];
        unsigned d = ch >> 16, l = ch & 0xFFFFu;
        if (!d) {
            out[n].dist = 0;
            out[n].val = data[p];
            n++;
            p++;
            continue;
        }
        uint32_t target = o->cost[i] - df_opt_dcost(o, d);
        while (l > MIN_MATCH && o->len_cost[l] + o->cost[i + l] != target) l--;
        out[n].dist = (uint16_t)d;
        out[n].val = (uint16_t)l;
        n++;
        p += l;
    }
    return n;
}

/* exact price of a token list under the current prices (1/8 bit units) */
static uint64_t df_opt_bits(const OptCtx *o, const Token *t, size_t n) {
    uint64_t s = 0;
    for (size_t i = 0; i < n; i++)
        s += t[i].dist ? (uint64_t)o->len_cost[t[i].val] + df_opt_dcost(o, t[i].dist) : o->lit[t[i].val];
    return s;
}

static void df_opt_stat(BlkStats *st, const Token *t, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (!t[i].dist) { st->ll_freq[t[i].val]++; continue; }
        unsigned lc = g_len_code[t[i].val - 3];
        unsigned dc = t[i].dist <= 256 ? g_dist_code[t[i].dist - 1] : g_dist_code[256 + ((t[i].dist - 1) >> 7)];
        st->ll_freq[257 + lc]++;
        st->d_freq[dc]++;
    }
}
#endif

/* Compresses data into c->out as a zlib stream. */
static int deflate_core(DefCtx *c, const uint8_t *data, size_t total, int level,
                        size_t out_base, size_t *out_len)
{
    deflate_init();
    if (level < 0) level = 0;
    if (level > DF_MAX_LEVEL) level = DF_MAX_LEVEL;

    BW w; w.buf = c->out; w.pos = out_base; w.acc = 0; w.nb = 0;
    if (c->out_cap < out_base) return -1;  /* caller invariant: out_base <= out_cap */

    if (level == 0) {
        size_t sz = stored_stream_size(total);
        if (bw_reserve_exact(c, &w, out_base + sz)) return -1;
        write_stored_direct(data, total, w.buf + out_base);
        *out_len = sz;
        return 0;
    }

#ifdef DF_TUNE
    const int uniform = 0;
#else
    const int uniform = total >= 64 && df_all_eq(data + 1, total - 1, data[0]);
#endif
    unsigned hb = 0; size_t tok_cap;
    if (ctx_prepare(c, total, uniform, &hb, &tok_cap) != 0) return -1;
    if (bw_reserve(c, &w, 64)) return -1;
    w.buf[w.pos++] = 0x78;
    w.buf[w.pos++] = (level <= 1) ? 0x01 : (level <= 5) ? 0x5E : (level == 6) ? 0x9C : 0xDA;  /* 7-10: 0xDA */
    {
        const Cfg *cf = &g_cfg[level > 9 ? 9 : level];
        Token *tok = c->tok;
        BlkStats st; memset(&st, 0, sizeof st);
        size_t nt = 0, pos = 0, bstart = 0, ins_next = 0;
#ifndef DF_EXTEND
#define DF_EXTEND 1
#endif
#ifndef DF_PRICE
#define DF_PRICE 0
#endif
#ifndef DF_HINT
#define DF_HINT 0
#endif
#ifndef DF_HINT_MIN
#define DF_HINT_MIN 0
#endif
#ifndef DF_HINT_LIT
#define DF_HINT_LIT 0
#endif
#ifndef DF_HINT_NZ
#define DF_HINT_NZ 0
#endif
#if DF_PRICE
            uint8_t plit[256], plen[MAX_MATCH + 1], pdist[30];   /* code lengths + extra bits */
            size_t pnext = 0;
            memset(plit, 8, sizeof plit); memset(plen, 8, sizeof plen); memset(pdist, 6, sizeof pdist);
#define DF_PRICE_REFRESH() do { if (DF_UNLIKELY(nt == 0 || nt >= pnext)) { \
            uint32_t fl_[286]; uint8_t ll_[286], dl_[30]; \
            memcpy(fl_, st.ll_freq, sizeof fl_); fl_[256]++; \
            build_lens(fl_, 286, 15, ll_); build_lens(st.d_freq, 30, 15, dl_); \
            for (int i_ = 0; i_ < 256; i_++) plit[i_] = ll_[i_] ? ll_[i_] : 8; \
            for (unsigned l_ = MIN_MATCH; l_ <= MAX_MATCH; l_++) { unsigned c_ = g_len_code[l_ - 3]; \
                plen[l_] = (ll_[257 + c_] ? ll_[257 + c_] : 8) + len_extra_bits[c_]; } \
            for (int i_ = 0; i_ < 30; i_++) pdist[i_] = (dl_[i_] ? dl_[i_] : 6) + dist_extra_bits[i_]; \
            pnext = nt + DF_PRICE_STEP; } } while (0)
#else
#define DF_PRICE_REFRESH() ((void)0)
#endif

#define FLUSH_IF_FULL(P) do { if (DF_UNLIKELY(nt == tok_cap)) { \
            if (flush_block(c, &w, data, bstart, (P), tok, nt, &st, 0)) return -1; \
            bstart = (P); nt = 0; memset(&st, 0, sizeof st); } } while (0)
#define PUSH_LIT(P) do { DF_STAT(st_lit++); FLUSH_IF_FULL(P); uint8_t b_ = data[(P)]; \
            tok[nt].dist = 0; tok[nt].val = b_; nt++; st.ll_freq[b_]++; } while (0)
#define PUSH_MATCH(P, L, D) do { DF_STAT(st_match++); FLUSH_IF_FULL(P); \
            unsigned lc_ = g_len_code[(L) - 3], dd_ = (D); \
            unsigned dc_ = dd_ <= 256 ? g_dist_code[dd_ - 1] : g_dist_code[256 + ((dd_ - 1) >> 7)]; \
            tok[nt].dist = (uint16_t)dd_; tok[nt].val = (uint16_t)(L); nt++; \
            st.ll_freq[257 + lc_]++; st.d_freq[dc_]++; \
            st.extra_bits += len_extra_bits[lc_] + dist_extra_bits[dc_]; } while (0)

        if (uniform) {
            PUSH_LIT(0);
            pos = 1;
            /* Uniform run: every match but the last has len == MAX_MATCH and
             * dist == 1, so the code lookups and extra-bit sums are constant;
             * hoist them out of the ~len/258-iteration loop. Tokens and stats
             * are pushed exactly as PUSH_MATCH would, so flush_block sees the
             * identical block. */
            const unsigned lc_f = g_len_code[MAX_MATCH - 3];
            const unsigned dc_f = g_dist_code[0];
            const unsigned ex_f = len_extra_bits[lc_f] + dist_extra_bits[dc_f];
            while (total - pos >= MIN_MATCH) {
                unsigned len = total - pos < MAX_MATCH ? (unsigned)(total - pos) : MAX_MATCH;
                if (DF_UNLIKELY(len != MAX_MATCH)) { PUSH_MATCH(pos, len, 1); pos += len; break; }
                DF_STAT(st_match++);
                FLUSH_IF_FULL(pos);
                tok[nt].dist = 1; tok[nt].val = MAX_MATCH; nt++;
                st.ll_freq[257 + lc_f]++;
                st.d_freq[dc_f]++;
                st.extra_bits += ex_f;
                pos += MAX_MATCH;
            }
            for (; pos < total; pos++) { PUSH_LIT(pos); }
        } else {
            /* Last long copy beyond the common 1-4 byte repeating patterns.
             * Local to this stream, so the distance stays within the decoded prefix. */
            unsigned recent_dist = 0;
            MF mf; mf.head = c->head; mf.head3 = c->head3; mf.prev = c->prev;
            mf.head12 = c->head12; mf.prev12 = c->prev12;
            mf.pmask = (1u << hb) - 1u; mf.hshift = 32 - hb; mf.hshift4 = 32 - (hb == 15 ? 16 : hb);
            mf.hshift12 = mf.hshift4 + 32;
#if DF_OPTPARSE
            if (level == DF_OPT_LEVEL && df_opt_prepare(c, DF_OPT_WIN) == 0) {
                /* A previous row outside the Deflate window cannot be a match source. */
                const unsigned rhint = c->hint <= MAX_DIST ? c->hint : 0;
                OptCtx *o = (OptCtx *)c->opt;
                const size_t win = DF_OPT_WIN;
                df_opt_price(o, &st);
                unsigned nnd[DF_OPT_NC], nnl[DF_OPT_NC];    /* the nearest matches there, by distance */
                int ncnt = 0;
                while (pos < total) {
                    size_t b = total - pos < win ? total : pos + win;
                    /* 1. Skip the same run positions as the backward pass.
                     *    A match of length l at p-1 is a match of length l-1 at p, so the nearest
                     *    entries are inherited and only the entries that are new at p are looked up
                     *    in the chain; the longest match is searched for at every position. */
                    for (size_t p = pos; p < b; p++) {
                        size_t i = p - pos;
                        if (df_opt_run(data + p, total - p)) { ncnt = 0; continue; }   /* never read there */
                        o->cand[i] = 0;
                        for (int t = 0; t < DF_OPT_NC; t++) o->nearest[i * DF_OPT_NC + t] = 0;
                        o->hint[i] = 0;
                        if (total - p < MIN_MATCH) continue;
                        const unsigned maxlen = total - p < MAX_MATCH ? (unsigned)(total - p) : MAX_MATCH;
                        unsigned d = 0;
                        unsigned l = lm(data, p, total, &mf, MIN_MATCH - 1, MAX_MATCH, DF_OPT_DEPTH, &d);
                        if (l >= MIN_MATCH) o->cand[i] = ((uint32_t)d << 16) | l;
                        if (rhint && p >= rhint && maxlen >= 4 && ld32(data + p - rhint) == ld32(data + p))
                            o->hint[i] = ((uint32_t)rhint << 16) | (4u + match_len(data + p - rhint + 4, data + p + 4, maxlen - 4));
                        int keep = 0;
                        const unsigned cap = maxlen < DF_OPT_NCAP ? maxlen : DF_OPT_NCAP;
                        for (int q = 0; q < ncnt; q++) {     /* stored length is min(real, cap); real shrinks by one per byte */
                            unsigned l = nnl[q];
                            if (l - 1 >= cap) l = cap;
                            else if (l == cap) l = data[p + cap - 1 - nnd[q]] == data[p + cap - 1] ? cap : cap - 1;
                            else l--;
                            if (l >= 4) { nnd[keep] = nnd[q]; nnl[keep] = l; keep++; }
                        }
                        ncnt = DF_OPT_INH ? keep : 0;
                        if (total - p >= 4) {
                            uint16_t cp = mf.prev[p & mf.pmask];   /* previous head: the nearest entry */
                            unsigned nd = (uint16_t)((uint16_t)p - cp);
                            for (int steps = 0; steps < DF_OPT_STEPS; steps++) {
                                if (nd - 1 >= MAX_DIST || nd > p) break;
                                if (ncnt == DF_OPT_NC && nd >= nnd[DF_OPT_NC - 1]) break;
                                const uint8_t *c = data + p - nd;
                                int known = 0;
                                for (int q = 0; q < ncnt; q++) if (nnd[q] == nd) { known = 1; break; }
                                if (!known && ld32(c) == ld32(data + p)) {
                                    unsigned nl = 4 + match_len(c + 4, data + p + 4, (maxlen < DF_OPT_NCAP ? maxlen : DF_OPT_NCAP) - 4);
                                    int at = ncnt < DF_OPT_NC ? ncnt++ : DF_OPT_NC - 1;
                                    while (at > 0 && nnd[at - 1] > nd) { nnd[at] = nnd[at - 1]; nnl[at] = nnl[at - 1]; at--; }
                                    nnd[at] = nd; nnl[at] = nl;
                                }
                                cp = mf.prev[cp & mf.pmask];
                                unsigned nn = (uint16_t)((uint16_t)p - cp);
                                if (nn <= nd) break;
                                nd = nn;
                            }
                        }
                        for (int q = 0; q < ncnt; q++) o->nearest[i * DF_OPT_NC + q] = ((uint32_t)nnd[q] << 16) | nnl[q];
#if DF_OPT_DEBUG
                        if (p >= DF_OPT_DEBUG && p < DF_OPT_DEBUG + 40 && pos == 0)
                            fprintf(stderr, "p=%zu cand=%u/%u near=%u/%u %u/%u %u/%u %u/%u\n", p, o->cand[i] >> 16, o->cand[i] & 0xFFFF,
                                    o->nearest[i * DF_OPT_NC + 0] >> 16, o->nearest[i * DF_OPT_NC + 0] & 0xFFFF, o->nearest[i * DF_OPT_NC + 1] >> 16, o->nearest[i * DF_OPT_NC + 1] & 0xFFFF,
                                    o->nearest[i * DF_OPT_NC + 2] >> 16, o->nearest[i * DF_OPT_NC + 2] & 0xFFFF, o->nearest[i * DF_OPT_NC + 3] >> 16, o->nearest[i * DF_OPT_NC + 3] & 0xFFFF);
#endif
                    }
                    /* 2.-3. prices, DP and tokens; the next pass sees the tokens of the previous one */
                    /* Every pass is priced exactly under the code lengths of its own tokens, and
                     * the cheapest pass is emitted: a later pass is not necessarily a better one. */
                    size_t wt = 0, bt = 0;
                    uint64_t best_bits = (uint64_t)-1;
                    for (int pass = 0; pass <= DF_OPT_PASSES; pass++) {
                        BlkStats stt = st;
                        if (wt) df_opt_stat(&stt, o->wtok, wt);
                        df_opt_price(o, &stt);
                        if (wt) {
                            uint64_t bits = df_opt_bits(o, o->wtok, wt);
                            if (bits < best_bits) { best_bits = bits; bt = wt; memcpy(o->btok, o->wtok, wt * sizeof(Token)); }
                        }
                        if (pass == DF_OPT_PASSES) break;
                        df_opt_dp(data, pos, b, total, o);
                        wt = df_opt_tokens(data, pos, b, o, o->wtok);
                    }
                    wt = bt;
                    const Token *em = o->btok;
#if DF_OPT_EXTEND
                    {   /* a match that follows a literal may start one byte earlier */
                        size_t q = pos, m = 0;
                        for (size_t k = 0; k < wt; k++) {
                            Token t = o->btok[k];
                            if (t.dist && m && !o->wtok[m - 1].dist && t.val < MAX_MATCH && t.dist < q && data[q - 1 - t.dist] == data[q - 1]) { m--; q--; t.val++; }
                            o->wtok[m++] = t;
                            q += t.dist ? t.val : 1;
                        }
                        wt = m; em = o->wtok;
                    }
#endif
                    size_t p = pos;
                    for (size_t k = 0; k < wt; k++) {
                        if (!em[k].dist) { PUSH_LIT(p); p++; }
                        else { PUSH_MATCH(p, em[k].val, em[k].dist); p += em[k].val; }
                    }
                    pos = b;
                    df_opt_price(o, &st);
                }
            } else
#endif
            while (pos < total) {
                if (total - pos < MIN_MATCH) { PUSH_LIT(pos); pos++; continue; }
                unsigned dist = 0;
                unsigned mlen = lm(data, pos, total, &mf, 2, cf->nice, cf->chain, &dist);
                ins_next = pos + 1;
                /* A run can hide the previous row deep in the hash chain.
                 * Replace it only with a verified full-length copy. Check
                 * the last word first to cheaply reject a different row. */
                if (level == 9 && dist == 1 && mlen < MAX_MATCH && recent_dist && total - pos >= MAX_MATCH &&
                    ld32(data + pos + MAX_MATCH - 4) == ld32(data + pos - recent_dist + MAX_MATCH - 4) &&
                    !memcmp(data + pos, data + pos - recent_dist, MAX_MATCH - 4)) {
                    mlen = MAX_MATCH;
                    dist = recent_dist;
                }
#if DF_HINT
                /* distance hint (row pitch): the chains keep only the nearest entries, a copy of the
                 * previous row can be farther than all of them */
                if (pos >= DF_HINT && total - pos >= 8 && (!DF_HINT_NZ || data[pos]) && ld32(data + pos - DF_HINT) == ld32(data + pos)) {
                    unsigned lim_ = total - pos < MAX_MATCH ? (unsigned)(total - pos) : MAX_MATCH;
                    unsigned hl_ = 4 + match_len(data + pos - DF_HINT + 4, data + pos + 4, lim_ - 4);
                    if (hl_ > mlen + DF_HINT_MIN && (mlen >= MIN_MATCH || hl_ >= DF_HINT_LIT)) { mlen = hl_; dist = DF_HINT; }
                }
#endif
#if DF_PRICE
                DF_PRICE_REFRESH();
                if (mlen < MIN_MATCH || (mlen <= DF_PRICE_MAXL && !df_worth(data, pos, mlen, dist, plit, plen, pdist))) { PUSH_LIT(pos); pos++; continue; }
#else
                if (mlen < MIN_MATCH || (mlen == MIN_MATCH && dist > TOO_FAR)) { PUSH_LIT(pos); pos++; continue; }
#endif

                if (cf->is_lazy) {
                    /* libdeflate-style lazy parse: look one byte ahead (two with lazy2) unless the match is
                     * already >= nice. The lookahead searches with half (quarter) of the depth and asks for
                     * matches of length >= cur (min_len cur-1), preferring a longer OR a much closer one:
                     * LAZY_W*(next-cur) + (log2 dist_cur - log2 dist_next) > 2 (> 6 for the second lookahead). */
                    while (mlen < cf->nice && total - (pos + 1) >= MIN_MATCH) {
                        unsigned nd = 0;
                        unsigned nl = lm(data, pos + 1, total, &mf, mlen - 1, cf->nice, cf->chain >> 1, &nd);
                        ins_next = pos + 2;
                        if (nl >= mlen && LAZY_W * (int)(nl - mlen) + (DF_BSR(dist) - DF_BSR(nd)) > 2) {
#if DF_EXTEND
                            /* the copy may start one byte earlier: the literal at pos is not pushed yet */
                            if (nd <= pos && data[pos - nd] == data[pos] && nl < MAX_MATCH) { mlen = nl + 1; dist = nd; }
                            else
#endif
                            {
                                PUSH_LIT(pos); pos++; mlen = nl; dist = nd;
                                if (mlen == MIN_MATCH && dist > TOO_FAR) { mlen = 0; break; }
                                continue;
                            }
                        }
                        if (cf->lazy2 && total - (pos + 2) >= MIN_MATCH) {
                            unsigned nd2 = 0;
                            unsigned nl2 = lm(data, pos + 2, total, &mf, mlen - 1, cf->nice, cf->chain >> 2, &nd2);
                            ins_next = pos + 3;
                            if (nl2 >= mlen && LAZY_W * (int)(nl2 - mlen) + (DF_BSR(dist) - DF_BSR(nd2)) > 6) {
#if DF_EXTEND
                                int ext_ = 0;
                                if (nd2 <= pos && data[pos - nd2] == data[pos] && data[pos + 1 - nd2] == data[pos + 1] && nl2 + 2 <= MAX_MATCH) ext_ = 2;
                                else if (nd2 <= pos + 1 && data[pos + 1 - nd2] == data[pos + 1] && nl2 < MAX_MATCH) ext_ = 1;
                                if (ext_ == 2) { mlen = nl2 + 2; dist = nd2; }
                                else if (ext_ == 1) { PUSH_LIT(pos); pos++; mlen = nl2 + 1; dist = nd2; }
                                else
#endif
                                { PUSH_LIT(pos); PUSH_LIT(pos + 1); pos += 2; mlen = nl2; dist = nd2; }
                                continue;
                            }
                        }
                        break;
                    }
                    if (mlen == 0) { continue; }          /* dropped a 3-byte far match: pos already advanced */
                }
                if (dist > 4 && mlen >= 64) recent_dist = dist;
                PUSH_MATCH(pos, mlen, dist);
                size_t end = pos + mlen;
                if (!cf->is_lazy && mlen > cf->max_insert) { /* greedy: skip inserting inside long matches */ }
                else if (mlen > INS_FULL_MAX && dist <= RUN_DIST) {
                    /* long run (dist <= RUN_DIST): every position inside has the same hash, so only
                     * the first/last few entries are worth inserting */
                    ins_range(data, total, &mf, ins_next, ins_next + INS_HEAD);
                    ins_range(data, total, &mf, end - INS_TAIL, end);
                }
                else ins_range(data, total, &mf, ins_next, end);
                pos = end; ins_next = end;
            }
        }
        if (flush_block(c, &w, data, bstart, total, tok, nt, &st, 1)) return -1;
#undef FLUSH_IF_FULL
#undef PUSH_LIT
#undef PUSH_MATCH
    }

    if (bw_reserve(c, &w, 16)) return -1;
    bw_flush(&w);
    if (w.nb) { w.pos++; w.nb = 0; w.acc = 0; }
    uint32_t ad;
    if (uniform) {
        /* Reduce n first: ADLER_BASE is odd and the triangular sum is modulo ADLER_BASE. */
        uint64_t n = total % ADLER_BASE;
        uint32_t a = (1 + n * data[0]) % ADLER_BASE;
        uint32_t b = (n + (n * (n + 1) / 2) * data[0]) % ADLER_BASE;
        ad = (b << 16) | a;
    } else {
        ad = adler32_calc(data, total);
    }
    w.buf[w.pos++] = (uint8_t)(ad >> 24); w.buf[w.pos++] = (uint8_t)(ad >> 16);
    w.buf[w.pos++] = (uint8_t)(ad >> 8);  w.buf[w.pos++] = (uint8_t)ad;
    *out_len = w.pos - out_base;
    return 0;
}

int deflate_compress(const uint8_t *data, size_t len, int level,
                     uint8_t **out, size_t *out_len) {
    if (!out || !out_len || (!data && len > 0)) return -1;
    DefCtx c; memset(&c, 0, sizeof c);
#if DF_OPTPARSE
    c.hint = DF_OPT_HINT;                          /* no row pitch here: explicit hint only */
#endif
    size_t n = 0;
    if (deflate_core(&c, data, len, level, 0, &n) != 0) { ctx_free(&c); return -1; }
    uint8_t *p = (uint8_t *)realloc(c.out, n ? n : 1);
    if (p) c.out = p;
    *out = c.out; *out_len = n;
    c.out = NULL;
    ctx_free(&c);
    return 0;
}

/* ================================================================
 * Strip wrappers
 * ================================================================ */
typedef struct { uint8_t *data; size_t cap, used; } Arena;
typedef struct { Arena *arena; size_t off, len; int ok; } StripArena;

static int compress_one_strip_arena(DefCtx *ctx, Arena *ar,
                                    const uint8_t *src, size_t len, int level,
                                    StripArena *sb)
{
    sb->arena = NULL; sb->off = 0; sb->len = 0; sb->ok = 0;
    /* Share the arena buffer with DefCtx: deflate_core writes at offset ar->used
     * and may realloc ar->data; sync back afterwards. */
    ctx->out = ar->data;
    ctx->out_cap = ar->cap;
    size_t n = 0;
    int rc = deflate_core(ctx, src, len, level, ar->used, &n);
    ar->data = ctx->out;
    ar->cap = ctx->out_cap;
    if (rc != 0) return -1;
    size_t padded = (n + 1) & ~(size_t)1;
    if (ar->used + padded > ar->cap) return -1;  /* deflate_core promised space; defensive */
    sb->arena = ar;
    sb->off = ar->used;
    sb->len = n;
    sb->ok = 1;
    ar->used += padded;
    if (padded > n) ar->data[ar->used - 1] = 0;  /* deterministic pad byte */
    return 0;
}

int deflate_compress_strips_parallel_ex(const uint8_t *pixels, int width, int height,
                                        int rows_per_strip, int level,
                                        uint8_t **out, size_t *out_len,
                                        uint32_t **strip_offsets,
                                        uint32_t **strip_byte_counts,
                                        int *n_strips, int nthreads) {
    if (!pixels || !out || !out_len || !strip_offsets || !strip_byte_counts || !n_strips)
        return -1;
    if (width <= 0 || height <= 0 || rows_per_strip <= 0) return -1;
    if (level < 0) level = 0;
    if (level > DF_MAX_LEVEL) level = DF_MAX_LEVEL;
    deflate_init();
#ifndef _OPENMP
    (void)nthreads;                    /* consumed by the OpenMP branch only */
#endif

    size_t row_bytes = ((size_t)width + 7) / 8;
    size_t ns64 = ((size_t)height + (size_t)rows_per_strip - 1) / (size_t)rows_per_strip;
    if (ns64 == 0 || ns64 > (size_t)INT_MAX) return -1;
    int ns = (int)ns64;
    if (level == 0) {
        /* deterministic sizes -> one buffer, no per-strip malloc/copy/assembly */
        size_t cap = 0;
        for (int s = 0; s < ns; s++) {
            size_t y0 = (size_t)s * (size_t)rows_per_strip;
            size_t h = (size_t)rows_per_strip;
            if (h > (size_t)height - y0) h = (size_t)height - y0;
            size_t sz = stored_stream_size((size_t)row_bytes * h);
            cap += (sz + 1) & ~(size_t)1;
        }
        if (cap > UINT32_MAX) return -1;
        uint8_t *buf = (uint8_t *)malloc(cap ? cap : 1);
        uint32_t *offs = (uint32_t *)malloc(sizeof(uint32_t) * (size_t)ns);
        uint32_t *cnts = (uint32_t *)malloc(sizeof(uint32_t) * (size_t)ns);
        if (buf && offs && cnts) {
            size_t pos = 0;
            for (int s = 0; s < ns; s++) {
                size_t y0 = (size_t)s * (size_t)rows_per_strip;
                size_t h = (size_t)rows_per_strip;
                if (h > (size_t)height - y0) h = (size_t)height - y0;
                size_t sz = stored_stream_size((size_t)row_bytes * h);
                offs[s] = (uint32_t)pos; cnts[s] = (uint32_t)sz;
                write_stored_direct(pixels + y0 * (size_t)row_bytes,
                                    (size_t)row_bytes * h, buf + pos);
                pos += sz;
                if (sz & 1) { buf[pos] = 0; pos++; }   /* even offsets, as in the generic path */
            }
            *out = buf; *out_len = pos;
            *strip_offsets = offs; *strip_byte_counts = cnts;
            *n_strips = ns;
            return 0;
        }
        free(buf); free(offs); free(cnts);   /* fall through to generic */
    }
    size_t total_raw = (size_t)row_bytes * (size_t)height;
    (void)total_raw;

    StripArena *strips = (StripArena *)calloc((size_t)ns, sizeof(StripArena));
    if (!strips) return -1;

    int nt_used = 0;
    Arena *arenas = NULL;

#ifdef _OPENMP
    if (ns > 1 && total_raw > ((size_t)1 << 20) &&
        (nthreads > 1 || (nthreads <= 0 && omp_get_max_threads() > 1))) {
        int nt = (nthreads > 0) ? nthreads : omp_get_max_threads();
        if (nt > ns) nt = ns;
        arenas = (Arena *)calloc((size_t)nt, sizeof(Arena));
        if (arenas) {
            nt_used = nt;
            #pragma omp parallel num_threads(nt)
            {
                int tid = omp_get_thread_num();
                Arena *ar = &arenas[tid];
                DefCtx ctx; memset(&ctx, 0, sizeof ctx);
#if DF_OPTPARSE
                ctx.hint = (unsigned)row_bytes;    /* row pitch: previous row is the match source */
#endif
                #pragma omp for schedule(dynamic)
                for (int s = 0; s < ns; s++) {
                    size_t y0 = (size_t)s * (size_t)rows_per_strip;
                    size_t h = (size_t)rows_per_strip;
                    if (h > (size_t)height - y0) h = (size_t)height - y0;
                    compress_one_strip_arena(&ctx, ar,
                        pixels + y0 * (size_t)row_bytes, (size_t)row_bytes * h,
                        level, &strips[s]);
                }
                /* the arena buffer (ctx.out == ar->data) stays owned by ar:
                 * the assembly loop below reads it and it is freed exactly
                 * once, after assembly; ctx only owns the per-thread tables */
                ctx.out = NULL;
                ctx_free(&ctx);
            }
        }
    }
    if (!arenas)
#endif
    {
        /* serial fallback: one arena, no OpenMP */
        arenas = (Arena *)calloc(1, sizeof(Arena));
        if (!arenas) { free(strips); return -1; }
        nt_used = 1;
        DefCtx ctx; memset(&ctx, 0, sizeof ctx);
#if DF_OPTPARSE
        ctx.hint = (unsigned)row_bytes;            /* row pitch: previous row is the match source */
#endif
        for (int s = 0; s < ns; s++) {
            size_t y0 = (size_t)s * (size_t)rows_per_strip;
            size_t h = (size_t)rows_per_strip;
            if (h > (size_t)height - y0) h = (size_t)height - y0;
            compress_one_strip_arena(&ctx, &arenas[0],
                pixels + y0 * (size_t)row_bytes, (size_t)row_bytes * h,
                level, &strips[s]);
        }
        ctx.out = NULL;             /* arenas[0].data freed once after assembly */
        ctx_free(&ctx);
    }

    /* total size + bounds check */
    size_t total = 0;
    for (int i = 0; i < ns; i++) {
        if (!strips[i].ok || strips[i].len > UINT32_MAX) goto fail;
        total += (strips[i].len + 1) & ~(size_t)1;
        if (total > UINT32_MAX) goto fail;
    }

    uint8_t *buf = (uint8_t *)malloc(total ? total : 1);
    uint32_t *offs = (uint32_t *)malloc(sizeof(uint32_t) * (size_t)ns);
    uint32_t *counts = (uint32_t *)malloc(sizeof(uint32_t) * (size_t)ns);
    if (!buf || !offs || !counts) {
        free(buf); free(offs); free(counts);
        goto fail;
    }

    size_t pos = 0;
    for (int i = 0; i < ns; i++) {
        offs[i] = (uint32_t)pos;
        counts[i] = (uint32_t)strips[i].len;
        if (strips[i].len)
            memcpy(buf + pos, strips[i].arena->data + strips[i].off, strips[i].len);
        if (strips[i].len & 1) buf[pos + strips[i].len] = 0;
        pos += (strips[i].len + 1) & ~(size_t)1;
    }
    free(strips);
    for (int t = 0; t < nt_used; t++) free(arenas[t].data);
    free(arenas);

    *out = buf; *out_len = pos;
    *strip_offsets = offs; *strip_byte_counts = counts;
    *n_strips = ns;
    return 0;

fail:
    free(strips);
    for (int t = 0; t < nt_used; t++) free(arenas[t].data);
    free(arenas);
    return -1;
}

/* ================================================================
 * Strip decoding
 * ================================================================ */

static int64_t decode_strip_safe(const uint8_t *sd, size_t sl, uint8_t *dst, size_t cap) {
    if (cap == 0) return 0;
    if (sl == 0) { memset(dst, 0, cap); return -1; }
    /* Strip recovery uses the byte count even if the stream did not finish. */
    size_t produced = 0;
    (void)deflate_decompress_prefix(sd, sl, dst, cap, &produced);
    if (produced < cap) memset(dst + produced, 0, cap - produced);
    return (int64_t)produced;
}

int deflate_decompress_one_strip(const uint8_t *filedata, size_t file_size,
                                 uint32_t strip_offset, uint32_t strip_byte_count,
                                 int width, int rows, uint8_t *out) {
    if (!filedata || !out || width <= 0 || rows <= 0) return -1;
    size_t row_bytes = ((size_t)width + 7) / 8;
    if ((size_t)rows > SIZE_MAX / row_bytes) return -1;
    size_t cap = row_bytes * (size_t)rows;
    size_t off = strip_offset, cnt = strip_byte_count;
    if (off > file_size || cnt > file_size - off) { memset(out, 0, cap); return -1; }
    int64_t got = decode_strip_safe(filedata + strip_offset, strip_byte_count, out, cap);
    return got > 0 ? 0 : -1;
}

int deflate_decompress_strips(const uint8_t *filedata, size_t file_size,
                              const uint32_t *strip_offsets,
                              const uint32_t *strip_byte_counts,
                              int n_strips, int rows_per_strip,
                              int width, int height, uint8_t *out,
                              int *failed_strip) {
    if (failed_strip) *failed_strip = -1;
    if (!out || n_strips < 0 || width <= 0 || height < 0) return -1;
    if (height == 0) return 0;

    size_t row_bytes = ((size_t)width + 7) / 8;
    if ((size_t)height > SIZE_MAX / row_bytes) return -1;
    size_t total_out = row_bytes * (size_t)height;

    if (n_strips > 0 && (!filedata || !strip_offsets || !strip_byte_counts)) {
        memset(out, 0, total_out);
        if (failed_strip) *failed_strip = 0;
        return -1;
    }
    if (rows_per_strip <= 0) {
        memset(out, 0, total_out);
        if (failed_strip) *failed_strip = 0;
        return -1;
    }

    /* Pre-count needed strips: min(n_strips, ceil(height / rows_per_strip)). */
    int needed = height / rows_per_strip + (height % rows_per_strip != 0 ? 1 : 0);
    int actual = n_strips < needed ? n_strips : needed;

    enum { STACK_META_MAX = 256 };
    struct StripMeta { int y0, h, valid; };
    if ((size_t)actual > SIZE_MAX / sizeof(struct StripMeta)) return -1;
    struct StripMeta stack_meta[STACK_META_MAX];
    struct StripMeta *meta = (actual > 0 && actual <= STACK_META_MAX)
        ? stack_meta
        : (struct StripMeta *)malloc(sizeof(struct StripMeta) * (size_t)(actual > 0 ? actual : 1));
    if (!meta) return -1;

    int y = 0;
    for (int i = 0; i < actual; i++) {
        int h = rows_per_strip;
        if (h > height - y) h = height - y;
        meta[i].y0 = y;
        meta[i].h  = h;
        y += h;
    }
    if (y < height) memset(out + (size_t)y * row_bytes, 0,
                            ((size_t)height - (size_t)y) * row_bytes);

    for (int i = 0; i < actual; i++) {
        size_t off = strip_offsets[i], cnt = strip_byte_counts[i];
        meta[i].valid = !(off > file_size || cnt > file_size - off);
    }

    int fail_idx = -1;

#ifdef _OPENMP
    if (actual > 1 && total_out > (1u << 20)) {
        int nt = omp_get_max_threads();
        if (nt > actual) nt = actual;
        #pragma omp parallel num_threads(nt)
        {
            int local = -1;
            TCStripRepeat repeat = {0};
            #pragma omp for schedule(dynamic)
            for (int i = 0; i < actual; i++) {
                uint8_t *dst = out + (size_t)meta[i].y0 * row_bytes;
                size_t cap = row_bytes * (size_t)meta[i].h;
                int64_t got;
                if (!meta[i].valid) { memset(dst, 0, cap); got = 0; }
                else {
                    const uint8_t *sd = filedata + strip_offsets[i];
                    size_t sl = strip_byte_counts[i];
                    if (tc_strip_repeat(&repeat, sd, sl, dst, cap)) continue;
                    got = decode_strip_safe(sd, sl, dst, cap);
                    if (got > 0 && (size_t)got == cap)
                        tc_strip_remember(&repeat, sd, sl, dst, cap, total_out);
                }
                if (got <= 0 && (local < 0 || i < local)) local = i;
            }
            tc_strip_finish(&repeat);
            if (local != -1) {
                #pragma omp critical
                { if (fail_idx < 0 || local < fail_idx) fail_idx = local; }
            }
        }
    } else
#endif
    {
        TCStripRepeat repeat = {0};
        for (int i = 0; i < actual; i++) {
            uint8_t *dst = out + (size_t)meta[i].y0 * row_bytes;
            size_t cap = row_bytes * (size_t)meta[i].h;
            int64_t got;
            if (!meta[i].valid) { memset(dst, 0, cap); got = 0; }
            else {
                const uint8_t *sd = filedata + strip_offsets[i];
                size_t sl = strip_byte_counts[i];
                if (tc_strip_repeat(&repeat, sd, sl, dst, cap)) continue;
                got = decode_strip_safe(sd, sl, dst, cap);
                if (got > 0 && (size_t)got == cap)
                    tc_strip_remember(&repeat, sd, sl, dst, cap, total_out);
            }
            if (got <= 0 && fail_idx < 0) fail_idx = i;
        }
        tc_strip_finish(&repeat);
    }

    if (meta != stack_meta) free(meta);

    if (fail_idx < 0 && y < height) {
        if (failed_strip) *failed_strip = actual;
        return -1;
    }
    if (fail_idx >= 0) {
        if (failed_strip) *failed_strip = (fail_idx < actual) ? fail_idx : -1;
        return -1;
    }
    return 0;
}

/* build tag: names the compiled configuration */
#define DF_STR_(x) #x
#define DF_STR(x) DF_STR_(x)

DF_EXPORT const char *deflate_build_info(void) {
    return "deflate final 1.1 v19"
#if DF_OPTPARSE
        " L10 win=" DF_STR(DF_OPT_WIN) " nc=" DF_STR(DF_OPT_NC) " passes=" DF_STR(DF_OPT_PASSES) " hint=run"
#else
#if DF_EXTEND
        " extend"
#else
        " base-parse"
#endif
#if DF_EXC
        " exc"
#endif
#if DF_PRICE
        " price"
#endif
#if DF_HINT
        " hint=" DF_STR(DF_HINT)
#endif
#endif
#if defined(__AVX2__)
        " AVX2"
#elif defined(__SSSE3__)
        " SSSE3"
#elif defined(__SSE2__)
        " SSE2"
#else
        " scalar"
#endif
#if defined(__BMI2__)
        " BMI2"
#endif
#ifdef _OPENMP
        " OMP"
#endif
#ifdef NDEBUG
        " NDEBUG"
#endif
        " built " __DATE__ " " __TIME__;
}
