#ifndef TIFFCODEC_BITBLIT_H
#define TIFFCODEC_BITBLIT_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* All functions in this module operate directly on packed 1bpp buffers
 * (MSB-first, bit==1 => BLACK, row stride == ceil(width/8) bytes, no row
 * padding) -- the same buffers the G4 and LZW codecs already use. Nothing here expands pixels to 8-bit except bb_expand_region
 *, whose job that is.
 * IMPORTANT allocation requirement: every buffer passed to these functions
 * (both as source and destination) must be allocated with ONE EXTRA GUARD
 * BYTE at the end beyond the tight row_bytes*height size, and that guard
 * byte must be zeroed. This lets the bit-shifting routines safely read one
 * byte past a misaligned final column without a bounds check on every
 * access. bb_alloc_packed() does this for you.
 */

/* Releases cached scratch allocations owned by the calling thread. */
void bb_release_thread_caches(void);

/* Allocates row_bytes(width)*height + 1 bytes, zero-filled. Free with tc_free(). */
uint8_t *bb_alloc_packed(int width, int height);

static inline int bb_row_bytes(int width) { return (width + 7) / 8; }

/* Finds the tight bounding box of BLACK pixels (bit==1).
 * Returns 0 if the image is entirely white (no bbox), 1 otherwise.
 * right/bottom are EXCLUSIVE (like Python slicing). */
int bb_find_bbox(const uint8_t *buf, int width, int height,
                  int *left, int *top, int *right, int *bottom);

/* Extracts the sub-rectangle [left,top)-[right,bottom) into a freshly
 * allocated packed buffer. Caller frees with tc_free(). */
uint8_t *bb_crop(const uint8_t *buf, int width, int height,
                  int left, int top, int right, int bottom,
                  int *out_width, int *out_height);

/* Pastes `src` onto `dst` at (dst_x, dst_y) using bitwise OR (so existing
 * black ink on the canvas is preserved -- safe for laying out
 * non-overlapping tiles on a blank/white canvas). Silently clips any part
 * of src that falls outside dst's bounds. */
void bb_blit_or(uint8_t *dst, int dst_width, int dst_height,
                 const uint8_t *src, int src_width, int src_height,
                 int dst_x, int dst_y);

/* Same as bb_blit_or, but rotates src by angle_cw (0/90/180/270) before
 * compositing -- avoids allocating an intermediate rotated buffer when
 * you're just going to blit it once and discard it. src_width/src_height
 * are src's dimensions BEFORE rotation. */
void bb_blit_or_rotate(uint8_t *dst, int dst_width, int dst_height,
                        const uint8_t *src, int src_width, int src_height,
                        int dst_x, int dst_y, int angle_cw);

/* ORs the sub-rectangle [left,top)-[right,bottom) of src into dst at
 * (dst_x, dst_y), optionally rotated by 0 or 180 degrees, clipped to dst.
 * Equivalent to cropping, optionally rotating by 180 degrees, and OR-blitting,
 * but with no temporary full-size buffer. The rect is clamped to src like bb_crop
 * (right/bottom exclusive). src needs the usual guard byte. Angles other
 * than 0/180 are a no-op (use bb_blit_or_rotate for 90/270). */
void bb_blit_or_rect(uint8_t *dst, int dst_width, int dst_height,
                      const uint8_t *src, int src_width, int src_height,
                      int left, int top, int right, int bottom,
                      int dst_x, int dst_y, int angle_cw);

/* Inverts every bit in a packed 1bpp buffer (toggles black/white), for
 * normalizing PhotometricInterpretation=1 (BlackIsZero) source data. */
void bb_invert(uint8_t *buf, int width, int height);

/* Clears the unused padding bits at the end of each row (columns >= width
 * in the last byte of each row). Needed after bb_invert() on non-8-aligned
 * widths, since inverting also flips the don't-care padding bits. */
void bb_clear_pad_bits(uint8_t *buf, int width, int height);

/* Nearest-neighbor expansion from 1-bit packed to 8-bit output with on-the-fly crop, scale, and rotation.
 * Source region: [sx, sy, sx+sw, sy+sh) within packed (src_w × src_h).
 * Output: out_w × out_h pixels, out_stride bytes per row.
 * mode=0: grayscale — 1 byte/pixel (0=black, 255=white).
 * mode=1: RGB — 3 bytes/pixel (rgb_color for bit==1, white for bit==0).
 * mode=2: RGBA — 4 bytes/pixel (rgb_color for RGB, alpha=255 for bit==1, alpha=0 for bit==0).
 * rgb_color: pointer to 3 bytes [R,G,B], used when mode != 0.
 * angle_cw: rotation angle in degrees clockwise (0, 90, 180, 270). */
void bb_expand_region(const uint8_t *packed, int src_w, int src_h,
                      int sx, int sy, int sw, int sh,
                      uint8_t *out, int out_w, int out_h,
                      int out_stride, int mode, const uint8_t *rgb_color,
                      int angle_cw);

void bb_expand_nn_transposed(const uint8_t *packed, int src_rb, uint8_t *out,
                             int out_w, int out_h, int out_stride, int mode,
                             const int *source_rows, const int *source_cols,
                             uint8_t blue, uint8_t green, uint8_t red);

void bb_expand_region_into(const uint8_t *packed, int src_w, int src_h,
                            int sx, int sy, int sw, int sh,
                            uint8_t *out_base, size_t out_offset,
                            int out_w, int out_h, int out_stride,
                            int mode, const uint8_t *rgb_color, int angle_cw);

/* Applies the legacy checkerboard (2x2 cells, 4x4 repeat) to `canvas` in place, except black
 * features smaller than ~2*min_radius pixels in every dimension, which
 * are left solid (protected). min_radius<=0 disables protection (mask
 * applied everywhere); clamped to <=4 for performance. See bitblit.c for
 * the morphological-closing technique used. */
/* Returns 0 on success, -1 on allocation failure. */
int bb_texturize(uint8_t *canvas, int width, int height, int min_radius);

/* Same as bb_texturize(), but the checkerboard pattern's phase is computed
 * using (row_offset + local_y) instead of just local_y -- needed when
 * `canvas` is actually a sub-strip of a larger image (e.g. streamed
 * rendering), so the pattern stays phase-correct across strip
 * boundaries regardless of where each strip starts. row_offset=0 is
 * exactly equivalent to bb_texturize(). */
int bb_texturize_ex(uint8_t *canvas, int width, int height, int min_radius, int row_offset);

/* As above with a repeating 8x8 AND-mask. Bit 63 is the top left pixel,
 * bit 0 the bottom right. A set bit preserves the original ink. */
int bb_texturize_pattern(uint8_t *canvas, int width, int height, int min_radius,
                         int row_offset, uint64_t pattern);

/* Removes isolated small black connected components: any component whose
 * bounding box fits within dot_size x dot_size pixels AND has no other
 * black content within cell_size pixels of it (checked component-to-
 * component, not just pixel proximity -- a component's own pixels never
 * count as "another" neighbor, so a dense regular halftone screen is left
 * alone while stray single-pixel noise gets cleaned). Processes the
 * canvas in tiles internally, so memory use is bounded regardless of
 * canvas size. dot_size is clamped to [1, 512], and cell_size to
 * [clamped dot_size, 1024]. For streamed rendering, provide a halo of
 * at least the sum of the clamped sizes in rows. Uses run-based connected
 * components with exact bounding boxes. */
/* Returns 0 on success, -1 on allocation failure. */
int bb_clean_isolated_dots(uint8_t *canvas, int width, int height,
                            int dot_size, int cell_size);

#ifdef __cplusplus
}
#endif

#endif
