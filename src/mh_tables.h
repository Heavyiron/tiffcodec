#ifndef TIFFCODEC_MH_TABLES_H
#define TIFFCODEC_MH_TABLES_H

#include <stdint.h>
#include "bitio.h"

/* Modified-Huffman run-length codes, per ITU-T T.4.
 * Used by CCITT G3 1D and by G4/T.6 Horizontal mode. */
typedef struct {
    uint16_t code;   /* right-justified code value */
    uint8_t  bits;   /* code length in bits */
    uint16_t run;    /* run length this code represents */
} MHCode;

/* Decode lookup tables.
 *
 * Sizes differ by colour: the longest white code is 12 bits (extended
 * makeup), while black makeup codes for runs 512..1728 are 13 bits.
 * Splitting gives 8 KB + 16 KB = 24 KB total (vs 64 KB for the old
 * 2 x 8192 x 4-byte layout), and each entry is 2 bytes instead of 4, so
 * twice as many entries fit per cache line. 24 KB stays inside a 48 KB L1D
 * alongside the row being painted.
 *
 * Encoding of `run`:
 *   0..63   -> terminating run (0..63)
 *   64..103 -> makeup run (n - 63) * 64, i.e. 64..2560
 * `bits == 0` means "invalid code" (no entry); such slots carry
 * MH_INVALID_RUN (>= 104), so `run < 64` is an exact "valid terminating
 * code" predicate for the decoder fast path. */
#define WHITE_DECODE_BITS 12
#define WHITE_DECODE_SIZE (1u << WHITE_DECODE_BITS)
#define BLACK_DECODE_BITS 13
#define BLACK_DECODE_SIZE (1u << BLACK_DECODE_BITS)

typedef struct {
    uint8_t bits;    /* 0 = invalid, otherwise 1..13 */
    uint8_t run;     /* see encoding above */
} MHDecodeEntry;

/* Marker for unmapped decode-table slots (bits == 0). Must stay >= 104 so
 * that `run < 64` remains an exact "valid terminating code" test. */
#define MH_INVALID_RUN 0xFF

/* 2D mode codes, ITU-T T.6 */
typedef enum {
    MODE_PASS = 0,
    MODE_HORIZONTAL,
    MODE_V0,
    MODE_VR1,
    MODE_VL1,
    MODE_VR2,
    MODE_VL2,
    MODE_VR3,
    MODE_VL3,
    MODE_INVALID
} G4Mode;

#define MH_PAIR_BITS 12
extern uint16_t mh_vertical_pair[1u << MH_PAIR_BITS];

#define MODE_DECODE_BITS 7
#define MODE_DECODE_SIZE (1 << MODE_DECODE_BITS)

/* ================================================================ */
/* Tables defined in mh_tables.c                                    */
/* ================================================================ */

extern MHDecodeEntry mh_white_decode_tbl[WHITE_DECODE_SIZE];
extern MHDecodeEntry mh_black_decode_tbl[BLACK_DECODE_SIZE];
typedef struct {
    uint8_t kind;
    int8_t delta;
    uint8_t bits;
    uint8_t reserved; /* Four-byte table stride. */
} MHModeDecodeEntry;
extern MHModeDecodeEntry mh_mode_decode_tbl[MODE_DECODE_SIZE];

/* Encode tables */
extern uint16_t mh_term_code[2][64];
extern uint8_t  mh_term_bits[2][64];

/* index = run / 64, valid 1..40 */
extern uint16_t mh_makeup_code[2][41];
extern uint8_t  mh_makeup_bits[2][41];

/* Direct mode encode tables, indexed by G4Mode 0..8 */
extern uint16_t mh_mode_code[9];
extern uint8_t  mh_mode_bits[9];

/* Idempotent and thread-safe. Call once before first use, e.g. from
 * g4_init(). Uses acquire/release on the init flag, so the tables are
 * guaranteed visible to any thread that observes the flag set. */
void mh_tables_init(void);

/* ================================================================ */
/* Inline hot-path functions                                        */
/* ================================================================ */

/*
 * Fast MH run encoder.
 *
 * color: 0 = white, 1 = black.
 *
 * MH makeup runs are all multiples of 64 from 64 through 2560, so the best
 * makeup code is simply min(2560, (run / 64) * 64) -- no linear search.
 *
 * Uses bw_putbits_fast: the caller must have reserved space (g4 reserves
 * per row via g4_row_reserve). Widest single call is a 13-bit makeup.
 */
static inline void mh_encode_run(BitWriter *BW_RESTRICT bw, int color, int run) {
    int c = color ? 1 : 0;
    if (run < 0)
        run = 0;

    /* Very long runs: emit 2560 makeup codes as many times as needed. */
    while (run >= 2560) {
        bw_putbits_fast(bw, mh_makeup_code[c][40], mh_makeup_bits[c][40]);
        run -= 2560;
    }

    /* One ordinary makeup code, if needed. */
    if (run >= 64) {
        int idx = run >> 6;   /* run / 64 */
        bw_putbits_fast(bw, mh_makeup_code[c][idx], mh_makeup_bits[c][idx]);
        run &= 63;            /* run % 64 */
    }

    /* Terminating code. */
    bw_putbits_fast(bw, mh_term_code[c][run], mh_term_bits[c][run]);
}

/*
 * Fast MH run decoder.
 *
 * Returns the total run length, or -1 on an invalid/corrupt stream.
 * The loop guard bounds a never-terminating stream: 65536 iterations times
 * the maximum 2560-pixel makeup is > 167 million pixels, effectively
 * unbounded for real scans while still guaranteed to terminate.
 */
static inline int mh_decode_run(BitReader *BW_RESTRICT br, int color) {
    const MHDecodeEntry *tbl;
    int dbits;

    if (color) {
        tbl   = mh_black_decode_tbl;
        dbits = BLACK_DECODE_BITS;
    } else {
        tbl   = mh_white_decode_tbl;
        dbits = WHITE_DECODE_BITS;
    }

    uint32_t peek = br_peekbits(br, dbits);
    const MHDecodeEntry *e = &tbl[peek];

    /* Term-only fast path: on real scans most runs are < 64 pels, so the
     * first code is already the terminating one. `run < 64` is an exact
     * predicate for a valid terminating code (makeups are 64..103, unmapped
     * slots carry MH_INVALID_RUN), so this path is taken only for genuinely
     * valid term codes and everything else falls through. Saves one branch
     * and the loop-guard bookkeeping versus checking bits == 0 first. */
    if (BW_UNLIKELY(e->bits == 0 || e->bits > br->nbits))
        return -1;
    if (BW_LIKELY(e->run < 64)) {
        br_consume(br, e->bits);
        return e->run;
    }

    /* Makeup: consume it here, then finish with the term loop below. */
    br_consume(br, e->bits);
    int total = (e->run - 63) * 64;

    for (int guard = 0; guard < (1 << 16); guard++) {
        peek = br_peekbits(br, dbits);
        e = &tbl[peek];
        if (BW_UNLIKELY(e->bits == 0 || e->bits > br->nbits))
            return -1;
        br_consume(br, e->bits);
        int v = e->run;
        if (v < 64) {
            total += v;
            return total;
        }
        total += (v - 63) * 64;
    }
    return -1;
}

/*
 * Fast G4 mode encoder.
 */
static inline void mode_encode(BitWriter *BW_RESTRICT bw, G4Mode m) {
    if ((unsigned)m < 9u) {
        bw_putbits(bw, mh_mode_code[m], mh_mode_bits[m]);
    }
}

/*
 * Fast G4 mode decoder.
 */
static inline G4Mode mode_decode(BitReader *BW_RESTRICT br) {
    MHModeDecodeEntry entry = mh_mode_decode_tbl[br_peekbits(br, MODE_DECODE_BITS)];
    if (BW_UNLIKELY(entry.kind == MODE_INVALID))
        return MODE_INVALID;
    br_consume(br, entry.bits);
    return (G4Mode)entry.kind;
}

#endif /* TIFFCODEC_MH_TABLES_H */