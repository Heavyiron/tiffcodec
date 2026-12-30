#ifndef TC_STRIP_REPEAT_H
#define TC_STRIP_REPEAT_H

#include <stdint.h>
#include <string.h>
#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <immintrin.h>
#define TC_STREAM_STRIPS 1
#endif

/* Private to one worker and one image. Only directly decoded strips may
 * become references. Never read a streaming destination before the fence. */
typedef struct {
    const uint8_t *input, *pixels;
    size_t count, size;
    int solid, streamed;
} TCStripRepeat;

static inline void tc_strip_remember(TCStripRepeat *r, const uint8_t *input,
                                     size_t count, const uint8_t *pixels,
                                     size_t size, size_t total) {
    if (total >= (32u << 20) && size >= (64u << 10) && count && size / count >= 8) {
        r->input = input;
        r->pixels = pixels;
        r->count = count;
        r->size = size;
        r->solid = -1;
    }
}

static inline int tc_strip_repeat(TCStripRepeat *r, const uint8_t *input,
                                  size_t count, uint8_t *dst, size_t size) {
#ifdef TC_STREAM_STRIPS
    if (!r->input || count != r->count || size != r->size ||
        memcmp(input, r->input, count)) return 0;

    const uint8_t *src = r->pixels;
    if (r->solid < 0) r->solid = !memcmp(src, src + 1, size - 1);
    /* Leave both partial cache lines to ordinary stores. */
    size_t k = (-(uintptr_t)dst) & 63;
    memcpy(dst, src, k);
#if defined(__AVX2__)
    const __m256i fill = _mm256_set1_epi8((char)src[0]);
    for (; k <= size - 64; k += 64) {
        for (size_t j = k; j < k + 64; j += 32)
            _mm256_stream_si256((__m256i *)(dst + j), r->solid ? fill :
                                _mm256_loadu_si256((const __m256i *)(src + j)));
    }
#else
    const __m128i fill = _mm_set1_epi8((char)src[0]);
    for (; k <= size - 64; k += 64) {
        for (size_t j = k; j < k + 64; j += 16)
            _mm_stream_si128((__m128i *)(dst + j), r->solid ? fill :
                             _mm_loadu_si128((const __m128i *)(src + j)));
    }
#endif
    memcpy(dst + k, src + k, size - k);
    r->streamed = 1;
    return 1;
#else
    (void)r; (void)input; (void)count; (void)dst; (void)size;
    return 0;
#endif
}

static inline void tc_strip_finish(const TCStripRepeat *r) {
#ifdef TC_STREAM_STRIPS
    if (r->streamed) _mm_sfence();
#else
    (void)r;
#endif
}
#endif
