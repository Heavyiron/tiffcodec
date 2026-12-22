#ifndef TIFFCODEC_BITIO_H
#define TIFFCODEC_BITIO_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#if defined(_MSC_VER)
#include <stdlib.h>
#endif

/* bw_putbits_fast() does bswap + a single 8-byte store, which only produces
 * the correct byte order on a little-endian host. Fail loudly instead of
 * silently emitting reversed bytes (deflate.c carries the same guard). */
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
#error "bitio.h: bw_putbits_fast assumes a little-endian host (bswap + 8-byte store)"
#endif
#if defined(_MSC_VER) && !defined(__LITTLE_ENDIAN__) && !defined(_M_X64) && !defined(_M_IX86) && !defined(_M_ARM64)
#error "bitio.h: unknown endianness for this MSVC target"
#endif

/* MSVC compiles these files as plain C: the `restrict` keyword is not
 * available in C mode there. Same approach as DF_RESTRICT in deflate.c. */
#if defined(_MSC_VER) && !defined(__clang__)
#define BW_RESTRICT
#else
#define BW_RESTRICT restrict
#endif

typedef struct {
    uint8_t *buf;
    size_t   cap;
    size_t   byte_pos;
    uint64_t acc;
    int      nbits;
    int      overflow;
} BitWriter;

typedef struct {
    const uint8_t *buf;
    size_t   len;
    size_t   byte_pos;
    uint64_t acc;
    int      nbits;
} BitReader;

#ifndef BW_BSWAP64
#if defined(__GNUC__) || defined(__clang__)
#define BW_BSWAP64(x) __builtin_bswap64((uint64_t)(x))
#elif defined(_MSC_VER)
#define BW_BSWAP64(x) _byteswap_uint64((uint64_t)(x))
#else
#error "BW_BSWAP64 needs a byte-swap intrinsic"
#endif
#endif

#ifndef BW_LIKELY
#if defined(__GNUC__) || defined(__clang__)
#define BW_LIKELY(x)   __builtin_expect(!!(x), 1)
#define BW_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define BW_LIKELY(x)   (x)
#define BW_UNLIKELY(x) (x)
#endif
#endif

/* ================================================================ */
/* BitWriter                                                        */
/* ================================================================ */

static inline void bw_init(BitWriter *bw, uint8_t *buf, size_t cap) {
    bw->buf      = buf;
    bw->cap      = cap;
    bw->byte_pos = 0;
    bw->acc      = 0;
    bw->nbits    = 0;
    bw->overflow = 0;
}

/*
 * Safe MSB-first bit writer.
 *
 * Semantics:
 * - code is masked to nbits;
 * - buffer capacity is checked;
 * - overflow is set on failure.
 *
 * Inline, and capacity is checked once per flushed group of bytes rather
 * than once per byte.
 *
 * Contract: nbits <= 32 and bw->nbits <= 7, so the shift below stays in
 * [25, 63]. The `pos > cap` test keeps `cap - pos` from wrapping around if
 * a caller ever left byte_pos past cap via the unchecked bw_putbits_fast.
 */
static inline void bw_putbits(BitWriter *BW_RESTRICT bw, uint32_t code, int nbits) {
    if (BW_UNLIKELY(nbits <= 0 || bw->overflow))
        return;

    uint64_t acc = bw->acc;
    int      n   = bw->nbits;
    size_t   pos = bw->byte_pos;
    uint8_t *buf = bw->buf;
    size_t   cap = bw->cap;

    uint32_t mask = (nbits >= 32) ? 0xFFFFFFFFu : ((1u << nbits) - 1u);
    acc |= (uint64_t)(code & mask) << (64 - n - nbits);
    n   += nbits;

    if (n >= 8) {
        int flush_bytes = n >> 3;
        if (BW_UNLIKELY(pos > cap || cap - pos < (size_t)flush_bytes)) {
            /* Slow path: write as much as fits, then mark overflow. With
             * pos > cap the loop body never runs, which is what we want. */
            while (n >= 8 && pos < cap) {
                buf[pos++] = (uint8_t)(acc >> 56);
                acc <<= 8;
                n -= 8;
            }
            bw->acc      = acc;
            bw->nbits    = n;
            bw->byte_pos = pos;
            bw->overflow = 1;
            return;
        }
        /* Fast path: enough space for every byte that is ready now. */
        while (n >= 8) {
            buf[pos++] = (uint8_t)(acc >> 56);
            acc <<= 8;
            n -= 8;
        }
    }

    bw->acc      = acc;
    bw->nbits    = n;
    bw->byte_pos = pos;
}

/*
 * Trusted fast path.
 *
 * Requirements:
 * - nbits > 0;
 * - code already contains only the needed low nbits;
 * - bw->nbits + nbits <= 64;
 * - at least 8 bytes of free space after byte_pos.
 *
 * Masking, overflow and capacity checks are intentionally skipped.
 *
 * Widest caller today: the fused G4 horizontal code, 3 + 12 + 12 = 27 bits,
 * plus up to 7 pending bits -> n <= 34, so the retained shift is <= 32. The
 * n >= 64 test closes the contract for any future caller: shifting a
 * uint64_t by 64 is undefined, and the accumulator must become empty in
 * that case. The branch is never taken today, so it costs nothing.
 */
static inline void bw_putbits_fast(BitWriter *BW_RESTRICT bw, uint32_t code, int nbits) {
    /* Single unaligned 64-bit store instead of a per-byte flush loop.
     * Bytes past the advanced position are scratch and get overwritten by
     * the next call. Little-endian host assumed (bswap, guarded above). */
    uint64_t acc = bw->acc | ((uint64_t)code << (64 - bw->nbits - nbits));
    int      n   = bw->nbits + nbits;
    uint64_t be  = BW_BSWAP64(acc);
    memcpy(bw->buf + bw->byte_pos, &be, 8);
    bw->byte_pos += (size_t)(n >> 3);
    bw->acc       = (n >= 64) ? 0 : (acc << (n & ~7));
    bw->nbits     = n & 7;
}

static inline void bw_flush(BitWriter *bw) {
    if (bw->overflow)
        return;
    if (bw->nbits > 0) {
        if (BW_UNLIKELY(bw->byte_pos >= bw->cap)) {
            bw->overflow = 1;
            return;
        }
        bw->buf[bw->byte_pos++] = (uint8_t)(bw->acc >> 56);
        bw->acc   = 0;
        bw->nbits = 0;
    }
}

/*
 * After bw_flush() this is exactly byte_pos. Before flushing it counts the
 * pending partial byte too.
 */
static inline size_t bw_size(const BitWriter *bw) {
    return bw->byte_pos + (bw->nbits > 0 ? 1 : 0);
}

/* ================================================================ */
/* BitReader                                                        */
/* ================================================================ */

static inline void br_init(BitReader *br, const uint8_t *buf, size_t len) {
    br->buf      = buf;
    br->len      = len;
    br->byte_pos = 0;
    br->acc      = 0;
    br->nbits    = 0;
}

/*
 * Bulk refill. `pos` can never exceed `len`: the 8-byte path requires
 * len - pos >= 8 and advances by at most 7, the tail path stops at len.
 * So `len - pos` below cannot wrap.
 *
 * The advance is floor((63 - n) / 8), i.e. the number of FULLY absorbed
 * bytes, not 8. When n % 8 == 0 that is one byte conservative: the last
 * byte is re-read on the next refill. Bits below the claimed nbits are
 * real following stream bits, so re-ORing them is idempotent.
 */
static inline void br_refill(BitReader *BW_RESTRICT br) {
    uint64_t acc = br->acc;
    int      n   = br->nbits;
    size_t   pos = br->byte_pos;
    const uint8_t *buf = br->buf;
    size_t   len = br->len;

    if (BW_LIKELY(len - pos >= 8)) {
        uint64_t v;
        memcpy(&v, buf + pos, 8);
        acc |= BW_BSWAP64(v) >> n;
        pos += (size_t)((63 - n) >> 3);
        n   |= 56;
    } else {
        while (n <= 56 && pos < len) {
            acc |= (uint64_t)buf[pos] << (56 - n);
            pos++;
            n += 8;
        }
    }

    br->acc      = acc;
    br->nbits    = n;
    br->byte_pos = pos;
}

#if defined(__GNUC__) || defined(__clang__)
#define BR_ALWAYS_INLINE __attribute__((always_inline)) inline
#elif defined(_MSC_VER)
#define BR_ALWAYS_INLINE __forceinline
#else
#define BR_ALWAYS_INLINE inline
#endif

/*
 * Refill ONLY when the accumulator cannot satisfy this peek. The bulk path
 * of br_refill() guarantees nbits >= 56, so one refill covers the next ~5
 * peeks (widths here are 3..13 bits). Skipping redundant refills removes
 * most of the loads on the hot decode path without changing semantics.
 *
 * always_inline: called several times per decoded symbol; as an
 * out-of-line call it would cost more than the work it does.
 *
 * Truncated input: past the end the reader supplies zero bits. Index 0 of
 * every decode table (white, black, mode) is unmapped, because no ITU code
 * consists of all zeros across the full window, so a truncated stream is
 * rejected rather than silently decoded as garbage.
 */
static BR_ALWAYS_INLINE uint32_t br_peekbits(BitReader *BW_RESTRICT br, int nbits) {
    if (nbits <= 0)
        return 0;
    if (BW_UNLIKELY(br->nbits < nbits))
        br_refill(br);
    return (uint32_t)(br->acc >> (64 - nbits));
}

static inline void br_consume(BitReader *BW_RESTRICT br, int nbits) {
    if (nbits <= 0)
        return;
    if (nbits > br->nbits)
        nbits = (br->nbits > 0) ? br->nbits : 0;
    br->acc <<= nbits;
    br->nbits -= nbits;
    if (br->nbits < 0)
        br->nbits = 0;
}

#endif /* TIFFCODEC_BITIO_H */