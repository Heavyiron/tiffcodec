#include "mh_tables.h"
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(_MSC_VER)
#include <intrin.h>
#endif

/* ================================================================ */
/* Public tables                                                    */
/* ================================================================ */

MHDecodeEntry mh_white_decode_tbl[WHITE_DECODE_SIZE];
MHDecodeEntry mh_black_decode_tbl[BLACK_DECODE_SIZE];
MHModeDecodeEntry mh_mode_decode_tbl[MODE_DECODE_SIZE];
uint16_t mh_vertical_pair[1u << MH_PAIR_BITS];

uint16_t mh_term_code[2][64];
uint8_t  mh_term_bits[2][64];
uint16_t mh_makeup_code[2][41];
uint8_t  mh_makeup_bits[2][41];
uint16_t mh_mode_code[9];
uint8_t  mh_mode_bits[9];

/* One-shot init flag.
 *
 * Was `static volatile int`. volatile provides neither acquire nor release
 * ordering: the compiler may move the plain table stores across the flag
 * store, and on a weakly-ordered CPU another thread can observe
 * initialized == 1 before the table contents become visible. That is
 * benign on x86 TSO (which is why it worked) but is a real correctness gap.
 * deflate.c next door already uses acquire/release; this mirrors it. */
static int initialized = 0;

#if defined(__GNUC__) || defined(__clang__)
#  define MH_INIT_DONE()     __atomic_load_n(&initialized, __ATOMIC_ACQUIRE)
#  define MH_INIT_PUBLISH()  __atomic_store_n(&initialized, 1, __ATOMIC_RELEASE)
#elif defined(_MSC_VER)
/* LONG and int are both 32-bit on Windows. InterlockedExchange is a full
 * barrier, i.e. stronger than the release store we actually need. */
#  define MH_INIT_DONE()     (initialized)
#  define MH_INIT_PUBLISH()  (void)_InterlockedExchange((volatile long *)&initialized, 1)
#else
/* Last-resort fallback: volatile-qualified access. Correct on TSO hosts
 * (x86/x64); on a weakly-ordered target with neither GCC atomics nor MSVC
 * intrinsics this file would need a platform-specific barrier. */
#  define MH_INIT_DONE()     (*(volatile int *)&initialized)
#  define MH_INIT_PUBLISH()  (*(volatile int *)&initialized = 1)
#endif

/* ================================================================ */
/* Raw ITU-T tables                                                 */
/* ================================================================ */

typedef struct {
    const char *bits;
    uint16_t run;
} RawCode;

static const RawCode raw_white_term[64] = {
    {"00110101", 0}, {"000111", 1}, {"0111", 2}, {"1000", 3},
    {"1011", 4}, {"1100", 5}, {"1110", 6}, {"1111", 7},
    {"10011", 8}, {"10100", 9}, {"00111", 10}, {"01000", 11},
    {"001000", 12}, {"000011", 13}, {"110100", 14}, {"110101", 15},
    {"101010", 16}, {"101011", 17}, {"0100111", 18}, {"0001100", 19},
    {"0001000", 20}, {"0010111", 21}, {"0000011", 22}, {"0000100", 23},
    {"0101000", 24}, {"0101011", 25}, {"0010011", 26}, {"0100100", 27},
    {"0011000", 28}, {"00000010", 29}, {"00000011", 30}, {"00011010", 31},
    {"00011011", 32}, {"00010010", 33}, {"00010011", 34}, {"00010100", 35},
    {"00010101", 36}, {"00010110", 37}, {"00010111", 38}, {"00101000", 39},
    {"00101001", 40}, {"00101010", 41}, {"00101011", 42}, {"00101100", 43},
    {"00101101", 44}, {"00000100", 45}, {"00000101", 46}, {"00001010", 47},
    {"00001011", 48}, {"01010010", 49}, {"01010011", 50}, {"01010100", 51},
    {"01010101", 52}, {"00100100", 53}, {"00100101", 54}, {"01011000", 55},
    {"01011001", 56}, {"01011010", 57}, {"01011011", 58}, {"01001010", 59},
    {"01001011", 60}, {"00110010", 61}, {"00110011", 62}, {"00110100", 63}
};

static const RawCode raw_white_makeup[27] = {
    {"11011", 64}, {"10010", 128}, {"010111", 192}, {"0110111", 256},
    {"00110110", 320}, {"00110111", 384}, {"01100100", 448}, {"01100101", 512},
    {"01101000", 576}, {"01100111", 640}, {"011001100", 704}, {"011001101", 768},
    {"011010010", 832}, {"011010011", 896}, {"011010100", 960}, {"011010101", 1024},
    {"011010110", 1088}, {"011010111", 1152}, {"011011000", 1216}, {"011011001", 1280},
    {"011011010", 1344}, {"011011011", 1408}, {"010011000", 1472}, {"010011001", 1536},
    {"010011010", 1600}, {"011000", 1664}, {"010011011", 1728}
};

static const RawCode raw_black_term[64] = {
    {"0000110111", 0}, {"010", 1}, {"11", 2}, {"10", 3},
    {"011", 4}, {"0011", 5}, {"0010", 6}, {"00011", 7},
    {"000101", 8}, {"000100", 9}, {"0000100", 10}, {"0000101", 11},
    {"0000111", 12}, {"00000100", 13}, {"00000111", 14}, {"000011000", 15},
    {"0000010111", 16}, {"0000011000", 17}, {"0000001000", 18}, {"00001100111", 19},
    {"00001101000", 20}, {"00001101100", 21}, {"00000110111", 22}, {"00000101000", 23},
    {"00000010111", 24}, {"00000011000", 25}, {"000011001010", 26}, {"000011001011", 27},
    {"000011001100", 28}, {"000011001101", 29}, {"000001101000", 30}, {"000001101001", 31},
    {"000001101010", 32}, {"000001101011", 33}, {"000011010010", 34}, {"000011010011", 35},
    {"000011010100", 36}, {"000011010101", 37}, {"000011010110", 38}, {"000011010111", 39},
    {"000001101100", 40}, {"000001101101", 41}, {"000011011010", 42}, {"000011011011", 43},
    {"000001010100", 44}, {"000001010101", 45}, {"000001010110", 46}, {"000001010111", 47},
    {"000001100100", 48}, {"000001100101", 49}, {"000001010010", 50}, {"000001010011", 51},
    {"000000100100", 52}, {"000000110111", 53}, {"000000111000", 54}, {"000000100111", 55},
    {"000000101000", 56}, {"000001011000", 57}, {"000001011001", 58}, {"000000101011", 59},
    {"000000101100", 60}, {"000001011010", 61}, {"000001100110", 62}, {"000001100111", 63}
};

static const RawCode raw_black_makeup[27] = {
    {"0000001111", 64}, {"000011001000", 128}, {"000011001001", 192},
    {"000001011011", 256}, {"000000110011", 320}, {"000000110100", 384},
    {"000000110101", 448}, {"0000001101100", 512}, {"0000001101101", 576},
    {"0000001001010", 640}, {"0000001001011", 704}, {"0000001001100", 768},
    {"0000001001101", 832}, {"0000001110010", 896}, {"0000001110011", 960},
    {"0000001110100", 1024}, {"0000001110101", 1088}, {"0000001110110", 1152},
    {"0000001110111", 1216}, {"0000001010010", 1280}, {"0000001010011", 1344},
    {"0000001010100", 1408}, {"0000001010101", 1472}, {"0000001011010", 1536},
    {"0000001011011", 1600}, {"0000001100100", 1664}, {"0000001100101", 1728}
};

/* Extended (shared white/black) makeup codes, ITU-T T.4 Table 3. */
static const RawCode raw_ext_makeup[13] = {
    {"00000001000", 1792}, {"00000001100", 1856}, {"00000001101", 1920},
    {"000000010010", 1984}, {"000000010011", 2048}, {"000000010100", 2112},
    {"000000010101", 2176}, {"000000010110", 2240}, {"000000010111", 2304},
    {"000000011100", 2368}, {"000000011101", 2432}, {"000000011110", 2496},
    {"000000011111", 2560}
};

static const RawCode raw_modes[9] = {
    {"0001", MODE_PASS},
    {"001", MODE_HORIZONTAL},
    {"1", MODE_V0},
    {"011", MODE_VR1},
    {"010", MODE_VL1},
    {"000011", MODE_VR2},
    {"000010", MODE_VL2},
    {"0000011", MODE_VR3},
    {"0000010", MODE_VL3}
};

/* ================================================================ */
/* Helpers                                                          */
/* ================================================================ */

static uint16_t parse_bits(const char *s, uint8_t *out_bits) {
    uint16_t v = 0;
    uint8_t  n = 0;
    while (*s) {
        v = (uint16_t)((v << 1) | (*s == '1' ? 1 : 0));
        n++;
        s++;
    }
    *out_bits = n;
    return v;
}

/*
 * Fills `tbl` (size 1 << decode_bits) with MHDecodeEntry for the given
 * terminating and makeup code sets.
 *
 * Encoding of `run`:
 *   terminating: 0..63
 *   makeup:      63 + (run / 64)  ->  64..103
 *
 * `bits == 0` marks an unused slot; the decoder treats it as invalid.
 * Unused slots carry run = MH_INVALID_RUN (>= 104) so that `run < 64` stays
 * an exact "valid terminating code" predicate for the fast path.
 *
 * The ITU code sets are prefix-free, so the makeup pass cannot overwrite a
 * terminating entry: no makeup code is a prefix of any terminating code.
 */
static void build_decode_table(const MHCode *term, int nterm,
                               const MHCode *makeup, int nmakeup,
                               MHDecodeEntry *tbl, int decode_bits) {
    const int size = 1 << decode_bits;
    for (int i = 0; i < size; i++) {
        tbl[i].run  = MH_INVALID_RUN;
        tbl[i].bits = 0;
    }

    for (int i = 0; i < nterm; i++) {
        const MHCode *c = &term[i];
        if (c->bits > decode_bits)
            continue;                          /* cannot happen for T.4 tables */
        int      shift = decode_bits - c->bits;
        uint32_t base  = ((uint32_t)c->code) << shift;
        uint32_t count = 1u << shift;
        for (uint32_t j = 0; j < count; j++) {
            tbl[base + j].run  = (uint8_t)c->run;
            tbl[base + j].bits = c->bits;
        }
    }

    for (int i = 0; i < nmakeup; i++) {
        const MHCode *c = &makeup[i];
        if (c->bits > decode_bits)
            continue;
        int      shift = decode_bits - c->bits;
        uint32_t base  = ((uint32_t)c->code) << shift;
        uint32_t count = 1u << shift;
        uint8_t  enc   = (uint8_t)(63 + (c->run >> 6));   /* 64..103 */
        for (uint32_t j = 0; j < count; j++) {
            tbl[base + j].run  = enc;
            tbl[base + j].bits = c->bits;
        }
    }
}

/* ================================================================ */
/* Initialization                                                   */
/* ================================================================ */

void mh_tables_init(void) {
    if (MH_INIT_DONE())
        return;

    /* Named critical section: unnamed OpenMP criticals all share ONE global
     * lock across the program, which would couple this init with the
     * per-thread fail_idx critical in g4_decompress_strips(). */
#ifdef _OPENMP
#pragma omp critical(mh_tables_init)
#endif
    {
        if (!MH_INIT_DONE()) {
            memset(mh_white_decode_tbl,  0, sizeof(mh_white_decode_tbl));
            memset(mh_black_decode_tbl,  0, sizeof(mh_black_decode_tbl));
            memset(mh_mode_decode_tbl,   0, sizeof(mh_mode_decode_tbl));
            memset(mh_term_code,         0, sizeof(mh_term_code));
            memset(mh_term_bits,         0, sizeof(mh_term_bits));
            memset(mh_makeup_code,       0, sizeof(mh_makeup_code));
            memset(mh_makeup_bits,       0, sizeof(mh_makeup_bits));
            memset(mh_mode_code,         0, sizeof(mh_mode_code));
            memset(mh_mode_bits,         0, sizeof(mh_mode_bits));

            MHCode white_term[64], black_term[64];
            MHCode white_makeup[40], black_makeup[40];

            /* Terminating codes and encode term tables. */
            for (int i = 0; i < 64; i++) {
                uint8_t  bits;
                uint16_t code;

                code = parse_bits(raw_white_term[i].bits, &bits);
                white_term[i].code = code;
                white_term[i].bits = bits;
                white_term[i].run  = raw_white_term[i].run;
                mh_term_code[0][raw_white_term[i].run] = code;
                mh_term_bits[0][raw_white_term[i].run] = bits;

                code = parse_bits(raw_black_term[i].bits, &bits);
                black_term[i].code = code;
                black_term[i].bits = bits;
                black_term[i].run  = raw_black_term[i].run;
                mh_term_code[1][raw_black_term[i].run] = code;
                mh_term_bits[1][raw_black_term[i].run] = bits;
            }

            /* White makeup: normal + extended. */
            int nw = 0;
            for (int i = 0; i < 27; i++) {
                uint8_t  bits;
                uint16_t code = parse_bits(raw_white_makeup[i].bits, &bits);
                uint16_t run  = raw_white_makeup[i].run;
                white_makeup[nw].code = code;
                white_makeup[nw].bits = bits;
                white_makeup[nw].run  = run;
                nw++;
                int idx = run >> 6;
                mh_makeup_code[0][idx] = code;
                mh_makeup_bits[0][idx] = bits;
            }
            for (int i = 0; i < 13; i++) {
                uint8_t  bits;
                uint16_t code = parse_bits(raw_ext_makeup[i].bits, &bits);
                uint16_t run  = raw_ext_makeup[i].run;
                white_makeup[nw].code = code;
                white_makeup[nw].bits = bits;
                white_makeup[nw].run  = run;
                nw++;
                int idx = run >> 6;
                mh_makeup_code[0][idx] = code;
                mh_makeup_bits[0][idx] = bits;
            }

            /* Black makeup: normal + extended. */
            int nb = 0;
            for (int i = 0; i < 27; i++) {
                uint8_t  bits;
                uint16_t code = parse_bits(raw_black_makeup[i].bits, &bits);
                uint16_t run  = raw_black_makeup[i].run;
                black_makeup[nb].code = code;
                black_makeup[nb].bits = bits;
                black_makeup[nb].run  = run;
                nb++;
                int idx = run >> 6;
                mh_makeup_code[1][idx] = code;
                mh_makeup_bits[1][idx] = bits;
            }
            for (int i = 0; i < 13; i++) {
                uint8_t  bits;
                uint16_t code = parse_bits(raw_ext_makeup[i].bits, &bits);
                uint16_t run  = raw_ext_makeup[i].run;
                black_makeup[nb].code = code;
                black_makeup[nb].bits = bits;
                black_makeup[nb].run  = run;
                nb++;
                int idx = run >> 6;
                mh_makeup_code[1][idx] = code;
                mh_makeup_bits[1][idx] = bits;
            }

            /* Decode tables (split by colour, 2-byte entries). */
            build_decode_table(white_term, 64, white_makeup, nw,
                               mh_white_decode_tbl, WHITE_DECODE_BITS);
            build_decode_table(black_term, 64, black_makeup, nb,
                               mh_black_decode_tbl, BLACK_DECODE_BITS);

            /* Mode encode/decode tables. Index 0 (seven zero bits) stays
             * unmapped: no T.6 mode code is a prefix of 0000000, which is
             * what makes a truncated stream fail instead of decoding as
             * garbage. */
            for (int i = 0; i < MODE_DECODE_SIZE; i++)
                mh_mode_decode_tbl[i].kind = MODE_INVALID;
            static const int8_t mode_delta[9] = {
                [MODE_VR1] = 1, [MODE_VL1] = -1,
                [MODE_VR2] = 2, [MODE_VL2] = -2,
                [MODE_VR3] = 3, [MODE_VL3] = -3
            };
            for (int i = 0; i < 9; i++) {
                uint8_t  bits;
                uint16_t code = parse_bits(raw_modes[i].bits, &bits);
                int      m    = (int)raw_modes[i].run;
                mh_mode_code[m] = code;
                mh_mode_bits[m] = bits;
                int      shift = MODE_DECODE_BITS - bits;
                uint32_t base  = ((uint32_t)code) << shift;
                uint32_t count = 1u << shift;
                MHModeDecodeEntry entry = { (uint8_t)m, mode_delta[m], bits, 0 };
                for (uint32_t j = 0; j < count; j++)
                    mh_mode_decode_tbl[base + j] = entry;
            }

            /* 8 KiB table. Zero means scalar fallback. The low nibble
             * counts consumed bits; the other two fields hold biased deltas.
             * Zero padding the second lookup is safe only when the complete
             * second code fits in this prefix. */
            for (unsigned i = 0; i < (1u << MH_PAIR_BITS); ++i) {
                unsigned window = i << (2 * MODE_DECODE_BITS - MH_PAIR_BITS);
                MHModeDecodeEntry a = mh_mode_decode_tbl[window >> MODE_DECODE_BITS];
                if (a.kind < MODE_V0 || a.kind > MODE_VL3) continue;
                unsigned j = (window >> (MODE_DECODE_BITS - a.bits)) & (MODE_DECODE_SIZE - 1);
                MHModeDecodeEntry b = mh_mode_decode_tbl[j];
                if (b.kind < MODE_V0 || b.kind > MODE_VL3 || a.bits + b.bits > MH_PAIR_BITS)
                    continue;
                mh_vertical_pair[i] = (uint16_t)((a.bits + b.bits) |
                    ((a.delta + 3) << 4) | ((b.delta + 3) << 8));
            }

            /* Release store: every table write above happens-before any
             * thread that observes the flag via the acquire load. */
            MH_INIT_PUBLISH();
        }
    }
}