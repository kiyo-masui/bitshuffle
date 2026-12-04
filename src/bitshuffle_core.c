/*
 * Bitshuffle - Filter for improving compression of typed binary data.
 *
 * Author: Kiyoshi Masui <kiyo@physics.ubc.ca>
 * Website: https://www.github.com/kiyo-masui/bitshuffle
 * Created: 2014
 *
 * See LICENSE file for details about copyright and rights to use.
 *
 */

#include "bitshuffle_core.h"
#include "bitshuffle_internals.h"

#include <stdio.h>
#include <string.h>


#if defined(__AVX512F__) && defined (__AVX512BW__) && defined(__AVX2__) && defined(__SSE2__)
#define USEAVX512
#endif

#if defined(__AVX2__) && defined (__SSE2__)
#define USEAVX2
#endif

#if defined(__SSE2__) || defined(NO_WARN_X86_INTRINSICS)
#define USESSE2
#endif

#if defined(__ARM_NEON__) || (__ARM_NEON)
#ifdef __aarch64__
#define USEARMNEON
#endif
#endif

// Conditional includes for SSE2 and AVX2.
#ifdef USEAVX2
#include <immintrin.h>
#elif defined USESSE2
#include <emmintrin.h>
#elif defined USEARMNEON
#include <arm_neon.h>
#endif

#if defined(_OPENMP) && defined(_MSC_VER)
typedef int64_t omp_size_t;
#else
typedef size_t omp_size_t;
#endif

#if defined(_MSC_VER)
  typedef uint16_t alias_uint16_t;
#else
  typedef uint16_t alias_uint16_t __attribute__((may_alias));
#endif

// Macros.
#define CHECK_MULT_EIGHT(n) do { if ((n) % 8) return -80; } while (0)
#define MAX(X,Y) ((X) > (Y) ? (X) : (Y))
#ifndef SIZE_MAX
#define SIZE_MAX ((size_t)-1)
#endif


/* ---- Functions indicating compile time instruction set. ---- */

int bshuf_using_NEON(void) {
#ifdef USEARMNEON
    return 1;
#else
    return 0;
#endif
}


int bshuf_using_SSE2(void) {
#ifdef USESSE2
    return 1;
#else
    return 0;
#endif
}


int bshuf_using_AVX2(void) {
#ifdef USEAVX2
    return 1;
#else
    return 0;
#endif
}


int bshuf_using_AVX512(void) {
#ifdef USEAVX512
    return 1;
#else
    return 0;
#endif
}

/* ---- Worker code not requiring special instruction sets. ----
 *
 * The following code does not use any x86 specific vectorized instructions
 * and should compile on any machine
 *
 */

/* Transpose 8x8 bit array packed into a single quadword *x*.
 * *t* is workspace. */
#define TRANS_BIT_8X8(x, t) {                                               \
        t = (x ^ (x >> 7)) & 0x00AA00AA00AA00AALL;                          \
        x = x ^ t ^ (t << 7);                                               \
        t = (x ^ (x >> 14)) & 0x0000CCCC0000CCCCLL;                         \
        x = x ^ t ^ (t << 14);                                              \
        t = (x ^ (x >> 28)) & 0x00000000F0F0F0F0LL;                         \
        x = x ^ t ^ (t << 28);                                              \
    }

/* Transpose 8x8 bit array along the diagonal from upper right
   to lower left */
#define TRANS_BIT_8X8_BE(x, t) {                                            \
        t = (x ^ (x >> 9)) & 0x0055005500550055LL;                          \
        x = x ^ t ^ (t << 9);                                               \
        t = (x ^ (x >> 18)) & 0x0000333300003333LL;                         \
        x = x ^ t ^ (t << 18);                                              \
        t = (x ^ (x >> 36)) & 0x000000000F0F0F0FLL;                         \
        x = x ^ t ^ (t << 36);                                              \
    }

/* Transpose of an array of arbitrarily typed elements. */
#define TRANS_ELEM_TYPE(in, out, lda, ldb, type_t)                          \
    do {                                                                    \
        size_t ii, jj, kk;                                                  \
        const char* in_type = (const char*) in;                             \
        char* out_type = (char*) out;                                       \
        for(ii = 0; ii + 7 < lda; ii += 8) {                                \
            for(jj = 0; jj < ldb; jj++) {                                   \
                for(kk = 0; kk < 8; kk++) {                                 \
                    memcpy(out_type + (jj*lda + ii + kk) * sizeof(type_t),  \
                           in_type + (ii*ldb + kk * ldb + jj) * sizeof(type_t), \
                           sizeof(type_t));                                 \
                }                                                           \
            }                                                               \
        }                                                                   \
        for(ii = lda - lda % 8; ii < lda; ii ++) {                          \
            for(jj = 0; jj < ldb; jj++) {                                   \
                memcpy(out_type + (jj*lda + ii) * sizeof(type_t),           \
                       in_type + (ii*ldb + jj) * sizeof(type_t),            \
                       sizeof(type_t));                                     \
            }                                                               \
        }                                                                   \
    } while (0)


/* Memory copy with bshuf call signature. For testing and profiling. */
int64_t bshuf_copy(const void* in, void* out, const size_t size,
         const size_t elem_size) {

    const char* in_b = (const char*) in;
    char* out_b = (char*) out;

    memcpy(out_b, in_b, size * elem_size);
    return size * elem_size;
}


/* Transpose bytes within elements, starting partway through input. */
int64_t bshuf_trans_byte_elem_remainder(const void* in, void* out, const size_t size,
         const size_t elem_size, const size_t start) {

    size_t ii, jj, kk;
    const char* in_b = (const char*) in;
    char* out_b = (char*) out;

    CHECK_MULT_EIGHT(start);

    if (size > start) {
        // ii loop separated into 2 loops so the compiler can unroll
        // the inner one.
        for (ii = start; ii + 7 < size; ii += 8) {
            for (jj = 0; jj < elem_size; jj++) {
                for (kk = 0; kk < 8; kk++) {
                    out_b[jj * size + ii + kk]
                        = in_b[ii * elem_size + kk * elem_size + jj];
                }
            }
        }
        for (ii = size - size % 8; ii < size; ii ++) {
            for (jj = 0; jj < elem_size; jj++) {
                out_b[jj * size + ii] = in_b[ii * elem_size + jj];
            }
        }
    }
    return size * elem_size;
}


/* Transpose bytes within elements. */
int64_t bshuf_trans_byte_elem_scal(const void* in, void* out, const size_t size,
         const size_t elem_size) {

    return bshuf_trans_byte_elem_remainder(in, out, size, elem_size, 0);
}


/* Transpose bits within bytes. */
int64_t bshuf_trans_bit_byte_remainder(const void* in, void* out, const size_t size,
         const size_t elem_size, const size_t start_byte) {

    const char* in_b = (const char*) in;
    uint8_t* out_b = (uint8_t*) out;

    uint64_t x, t;

    size_t ii, kk;
    size_t nbyte = elem_size * size;
    size_t nbyte_bitrow = nbyte / 8;

    uint64_t e=1;
    const int little_endian = *(uint8_t *) &e == 1;
    const size_t bit_row_skip = little_endian ? nbyte_bitrow : (size_t)0 - nbyte_bitrow;
    const size_t bit_row_offset = little_endian ? 0 : 7 * nbyte_bitrow;

    CHECK_MULT_EIGHT(nbyte);
    CHECK_MULT_EIGHT(start_byte);

    for (ii = start_byte / 8; ii < nbyte_bitrow; ii ++) {
        memcpy(&x, in_b + ii * sizeof(uint64_t), sizeof(uint64_t));
        if (little_endian) {
            TRANS_BIT_8X8(x, t);
        } else {
            TRANS_BIT_8X8_BE(x, t);
        }
        for (kk = 0; kk < 8; kk ++) {
            out_b[bit_row_offset + kk * bit_row_skip + ii] = (uint8_t) x;
            x = x >> 8;
        }
    }
    return (int64_t)(size * elem_size);
}


/* Transpose bits within bytes. */
int64_t bshuf_trans_bit_byte_scal(const void* in, void* out, const size_t size,
         const size_t elem_size) {

    return bshuf_trans_bit_byte_remainder(in, out, size, elem_size, 0);
}


/* General transpose of an array, optimized for large element sizes. */
int64_t bshuf_trans_elem(const void* in, void* out, const size_t lda,
        const size_t ldb, const size_t elem_size) {

    size_t ii, jj;
    const char* in_b = (const char*) in;
    char* out_b = (char*) out;
    for(ii = 0; ii < lda; ii++) {
        for(jj = 0; jj < ldb; jj++) {
            memcpy(&out_b[(jj*lda + ii) * elem_size],
                   &in_b[(ii*ldb + jj) * elem_size], elem_size);
        }
    }
    return lda * ldb * elem_size;
}


/* Transpose rows of shuffled bits (size / 8 bytes) within groups of 8.
 * Retained for the Python/Cython test and benchmark API
 * (bitshuffle.ext.trans_bitrow_eight); no longer called by
 * bshuf_trans_bit_elem_*. */
int64_t bshuf_trans_bitrow_eight(const void* in, void* out, const size_t size,
         const size_t elem_size) {

    size_t nbyte_bitrow = size / 8;

    CHECK_MULT_EIGHT(size);

    return bshuf_trans_elem(in, out, 8, elem_size, nbyte_bitrow);
}


/* Execute a scratch-buffer-taking transform using an 8 KB stack buffer when
 * size * elem_size <= BSHUF_TARGET_BLOCK_SIZE_B, or heap allocation otherwise. */
static int64_t bshuf_run_with_scratch(
        int64_t (*fn)(const void*, void*, const size_t, const size_t, void*),
        const void* in, void* out, const size_t size, const size_t elem_size) {

    uint64_t stack_buf[BSHUF_TARGET_BLOCK_SIZE_B / sizeof(uint64_t)];
    if (elem_size != 0 && size > SIZE_MAX / elem_size) return -1;
    size_t nbytes = size * elem_size;
    if (nbytes <= BSHUF_TARGET_BLOCK_SIZE_B) {
        return fn(in, out, size, elem_size, stack_buf);
    }
    void *tmp_buf = malloc(nbytes);
    if (tmp_buf == NULL) return -1;
    int64_t count = fn(in, out, size, elem_size, tmp_buf);
    free(tmp_buf);
    return count;
}


/* Transpose bits within elements using caller-provided scratch buffer. */
int64_t bshuf_trans_bit_elem_scal_with_buf(const void* in, void* out,
         const size_t size, const size_t elem_size, void* tmp_buf) {

    int64_t count;

    CHECK_MULT_EIGHT(size);

    if (size == 0) return 0;
    if (elem_size == 1) {
        return bshuf_trans_bit_byte_scal(in, out, size, 1);
    }
    if (tmp_buf == NULL) return -1;
    count = bshuf_trans_byte_elem_scal(in, tmp_buf, size, elem_size);
    if (count < 0) return count;
    for (size_t ee = 0; ee < elem_size; ee++) {
        count = bshuf_trans_bit_byte_scal(
                (const char*) tmp_buf + ee * size,
                (char*) out + ee * size, size, 1);
        if (count < 0) return count;
    }
    return (int64_t)(size * elem_size);
}


/* Transpose bits within elements. */
int64_t bshuf_trans_bit_elem_scal(const void* in, void* out, const size_t size,
         const size_t elem_size) {

    CHECK_MULT_EIGHT(size);
    return bshuf_run_with_scratch(&bshuf_trans_bit_elem_scal_with_buf,
            in, out, size, elem_size);
}


/* For data organized into a row for each bit (8 * elem_size rows), transpose
 * the bytes. */
int64_t bshuf_trans_byte_bitrow_scal(const void* in, void* out, const size_t size,
         const size_t elem_size) {
    size_t ii, jj, kk, nbyte_row;
    const char *in_b;
    char *out_b;


    in_b = (const char*) in;
    out_b = (char*) out;

    nbyte_row = size / 8;

    CHECK_MULT_EIGHT(size);

    for (jj = 0; jj < elem_size; jj++) {
        for (ii = 0; ii < nbyte_row; ii++) {
            for (kk = 0; kk < 8; kk++) {
                out_b[ii * 8 * elem_size + jj * 8 + kk] =
                        in_b[(jj * 8 + kk) * nbyte_row + ii];
            }
        }
    }
    return size * elem_size;
}


/* Shuffle bits within the bytes of eight element blocks. */
int64_t bshuf_shuffle_bit_eightelem_scal(const void* in, void* out,
        const size_t size, const size_t elem_size) {

    const char *in_b;
    char *out_b;
    uint64_t x, t;
    size_t ii, jj, kk;
    size_t nbyte, out_index;

    uint64_t e=1;
    const int little_endian = *(uint8_t *) &e == 1;
    const size_t elem_skip = little_endian ? elem_size : -elem_size;
    const uint64_t elem_offset = little_endian ? 0 : 7 * elem_size;

    CHECK_MULT_EIGHT(size);

    in_b = (const char*) in;
    out_b = (char*) out;

    nbyte = elem_size * size;

    for (jj = 0; jj < 8 * elem_size; jj += 8) {
        for (ii = 0; ii + 8 * elem_size - 1 < nbyte; ii += 8 * elem_size) {
            memcpy(&x, &in_b[ii + jj], sizeof(uint64_t));
            if (little_endian) {
                TRANS_BIT_8X8(x, t);
            } else {
                TRANS_BIT_8X8_BE(x, t);
            }
            for (kk = 0; kk < 8; kk++) {
                out_index = ii + jj / 8 + elem_offset + kk * elem_skip;
                *((uint8_t*) &out_b[out_index]) = (uint8_t) x;
                x = x >> 8;
            }
        }
    }
    return size * elem_size;
}


/* Untranspose bits within elements with user-provided buffer. */
int64_t bshuf_untrans_bit_elem_scal_with_buf(const void* in, void* out, const size_t size,
         const size_t elem_size, void* tmp_buf) {

    int64_t count;

    CHECK_MULT_EIGHT(size);
    if (tmp_buf == NULL) return -1;

    count = bshuf_trans_byte_bitrow_scal(in, tmp_buf, size, elem_size);
    if (count < 0) return count;
    count = bshuf_shuffle_bit_eightelem_scal(tmp_buf, out, size, elem_size);

    return count;
}


typedef int64_t (*bshuf_untrans_with_buf_fn)(const void *, void *,
        const size_t, const size_t, void *);

/* Run an untranspose *_with_buf helper with an 8 KB stack buffer fast path,
 * falling back to a single heap allocation for larger blocks. */
static int64_t bshuf_untrans_with_stack_or_heap(bshuf_untrans_with_buf_fn fn,
        const void *in, void *out, const size_t size, const size_t elem_size) {

    int64_t count;
    size_t total_bytes;
    uint64_t stack_buf[BSHUF_TARGET_BLOCK_SIZE_B / sizeof(uint64_t)];
    void *tmp_buf;
    int is_heap = 0;

    CHECK_MULT_EIGHT(size);
    if (elem_size != 0 && size > SIZE_MAX / elem_size) return -1;

    total_bytes = size * elem_size;
    if (total_bytes <= BSHUF_TARGET_BLOCK_SIZE_B) {
        tmp_buf = stack_buf;
    } else {
        tmp_buf = malloc(total_bytes);
        if (tmp_buf == NULL) return -1;
        is_heap = 1;
    }

    count = fn(in, out, size, elem_size, tmp_buf);

    if (is_heap) {
        free(tmp_buf);
    }

    return count;
}


/* Untranspose bits within elements. */
int64_t bshuf_untrans_bit_elem_scal(const void* in, void* out, const size_t size,
         const size_t elem_size) {

    return bshuf_untrans_with_stack_or_heap(&bshuf_untrans_bit_elem_scal_with_buf,
            in, out, size, elem_size);
}


/* ---- Worker code that uses Arm NEON ----
 *
 * The following code makes use of the Arm NEON instruction set.
 * NEON technology is the implementation of the ARM Advanced Single
 * Instruction Multiple Data (SIMD) extension.
 * The NEON unit is the component of the processor that executes SIMD instructions.
 * It is also called the NEON Media Processing Engine (MPE).
 *
 */

#ifdef USEARMNEON

/* Transpose bytes within elements for 16 bit elements. */
int64_t bshuf_trans_byte_elem_NEON_16(const void* in, void* out, const size_t size) {

    size_t ii;
    const char *in_b = (const char*) in;
    char *out_b = (char*) out;
    int8x16_t a0, b0, a1, b1;

    for (ii=0; ii + 15 < size; ii += 16) {
        a0 = vld1q_s8(in_b + 2*ii + 0*16);
        b0 = vld1q_s8(in_b + 2*ii + 1*16);

        a1 = vzip1q_s8(a0, b0);
        b1 = vzip2q_s8(a0, b0);

        a0 = vzip1q_s8(a1, b1);
        b0 = vzip2q_s8(a1, b1);

        a1 = vzip1q_s8(a0, b0);
        b1 = vzip2q_s8(a0, b0);

        a0 = vzip1q_s8(a1, b1);
        b0 = vzip2q_s8(a1, b1);

        vst1q_s8(out_b + 0*size + ii, a0);
        vst1q_s8(out_b + 1*size + ii, b0);
    }

    return bshuf_trans_byte_elem_remainder(in, out, size, 2,
            size - size % 16);
}


/* Transpose bytes within elements for 32 bit elements. */
int64_t bshuf_trans_byte_elem_NEON_32(const void* in, void* out, const size_t size) {

    size_t ii;
    const char *in_b;
    char *out_b;
    in_b = (const char*) in;
    out_b = (char*) out;
    int8x16_t a0, b0, c0, d0, a1, b1, c1, d1;
    int64x2_t a2, b2, c2, d2;

    for (ii=0; ii + 15 < size; ii += 16) {
        a0 = vld1q_s8(in_b + 4*ii + 0*16);
        b0 = vld1q_s8(in_b + 4*ii + 1*16);
        c0 = vld1q_s8(in_b + 4*ii + 2*16);
        d0 = vld1q_s8(in_b + 4*ii + 3*16);

        a1 = vzip1q_s8(a0, b0);
        b1 = vzip2q_s8(a0, b0);
        c1 = vzip1q_s8(c0, d0);
        d1 = vzip2q_s8(c0, d0);

        a0 = vzip1q_s8(a1, b1);
        b0 = vzip2q_s8(a1, b1);
        c0 = vzip1q_s8(c1, d1);
        d0 = vzip2q_s8(c1, d1);

        a1 = vzip1q_s8(a0, b0);
        b1 = vzip2q_s8(a0, b0);
        c1 = vzip1q_s8(c0, d0);
        d1 = vzip2q_s8(c0, d0);

        a2 = vzip1q_s64(vreinterpretq_s64_s8(a1), vreinterpretq_s64_s8(c1));
        b2 = vzip2q_s64(vreinterpretq_s64_s8(a1), vreinterpretq_s64_s8(c1));
        c2 = vzip1q_s64(vreinterpretq_s64_s8(b1), vreinterpretq_s64_s8(d1));
        d2 = vzip2q_s64(vreinterpretq_s64_s8(b1), vreinterpretq_s64_s8(d1));

        vst1q_s8((int8_t *) (out_b + 0*size + ii), vreinterpretq_s8_s64(a2));
        vst1q_s8((int8_t *) (out_b + 1*size + ii), vreinterpretq_s8_s64(b2));
        vst1q_s8((int8_t *) (out_b + 2*size + ii), vreinterpretq_s8_s64(c2));
        vst1q_s8((int8_t *) (out_b + 3*size + ii), vreinterpretq_s8_s64(d2));
    }

    return bshuf_trans_byte_elem_remainder(in, out, size, 4,
            size - size % 16);
}


/* Transpose bytes within elements for 64 bit elements. */
int64_t bshuf_trans_byte_elem_NEON_64(const void* in, void* out, const size_t size) {

    size_t ii;
    const char* in_b = (const char*) in;
    char* out_b = (char*) out;
    int8x16_t a0, b0, c0, d0, e0, f0, g0, h0;
    int8x16_t a1, b1, c1, d1, e1, f1, g1, h1;

    for (ii=0; ii + 15 < size; ii += 16) {
        a0 = vld1q_s8(in_b + 8*ii + 0*16);
        b0 = vld1q_s8(in_b + 8*ii + 1*16);
        c0 = vld1q_s8(in_b + 8*ii + 2*16);
        d0 = vld1q_s8(in_b + 8*ii + 3*16);
        e0 = vld1q_s8(in_b + 8*ii + 4*16);
        f0 = vld1q_s8(in_b + 8*ii + 5*16);
        g0 = vld1q_s8(in_b + 8*ii + 6*16);
        h0 = vld1q_s8(in_b + 8*ii + 7*16);

        a1 = vzip1q_s8 (a0, b0);
        b1 = vzip2q_s8 (a0, b0);
        c1 = vzip1q_s8 (c0, d0);
        d1 = vzip2q_s8 (c0, d0);
        e1 = vzip1q_s8 (e0, f0);
        f1 = vzip2q_s8 (e0, f0);
        g1 = vzip1q_s8 (g0, h0);
        h1 = vzip2q_s8 (g0, h0);

        a0 = vzip1q_s8 (a1, b1);
        b0 = vzip2q_s8 (a1, b1);
        c0 = vzip1q_s8 (c1, d1);
        d0 = vzip2q_s8 (c1, d1);
        e0 = vzip1q_s8 (e1, f1);
        f0 = vzip2q_s8 (e1, f1);
        g0 = vzip1q_s8 (g1, h1);
        h0 = vzip2q_s8 (g1, h1);

        a1 = (int8x16_t) vzip1q_s32 (vreinterpretq_s32_s8 (a0), vreinterpretq_s32_s8 (c0));
        b1 = (int8x16_t) vzip2q_s32 (vreinterpretq_s32_s8 (a0), vreinterpretq_s32_s8 (c0));
        c1 = (int8x16_t) vzip1q_s32 (vreinterpretq_s32_s8 (b0), vreinterpretq_s32_s8 (d0));
        d1 = (int8x16_t) vzip2q_s32 (vreinterpretq_s32_s8 (b0), vreinterpretq_s32_s8 (d0));
        e1 = (int8x16_t) vzip1q_s32 (vreinterpretq_s32_s8 (e0), vreinterpretq_s32_s8 (g0));
        f1 = (int8x16_t) vzip2q_s32 (vreinterpretq_s32_s8 (e0), vreinterpretq_s32_s8 (g0));
        g1 = (int8x16_t) vzip1q_s32 (vreinterpretq_s32_s8 (f0), vreinterpretq_s32_s8 (h0));
        h1 = (int8x16_t) vzip2q_s32 (vreinterpretq_s32_s8 (f0), vreinterpretq_s32_s8 (h0));

        a0 = (int8x16_t) vzip1q_s64 (vreinterpretq_s64_s8 (a1), vreinterpretq_s64_s8 (e1));
        b0 = (int8x16_t) vzip2q_s64 (vreinterpretq_s64_s8 (a1), vreinterpretq_s64_s8 (e1));
        c0 = (int8x16_t) vzip1q_s64 (vreinterpretq_s64_s8 (b1), vreinterpretq_s64_s8 (f1));
        d0 = (int8x16_t) vzip2q_s64 (vreinterpretq_s64_s8 (b1), vreinterpretq_s64_s8 (f1));
        e0 = (int8x16_t) vzip1q_s64 (vreinterpretq_s64_s8 (c1), vreinterpretq_s64_s8 (g1));
        f0 = (int8x16_t) vzip2q_s64 (vreinterpretq_s64_s8 (c1), vreinterpretq_s64_s8 (g1));
        g0 = (int8x16_t) vzip1q_s64 (vreinterpretq_s64_s8 (d1), vreinterpretq_s64_s8 (h1));
        h0 = (int8x16_t) vzip2q_s64 (vreinterpretq_s64_s8 (d1), vreinterpretq_s64_s8 (h1));

        vst1q_s8(out_b + 0*size + ii, a0);
        vst1q_s8(out_b + 1*size + ii, b0);
        vst1q_s8(out_b + 2*size + ii, c0);
        vst1q_s8(out_b + 3*size + ii, d0);
        vst1q_s8(out_b + 4*size + ii, e0);
        vst1q_s8(out_b + 5*size + ii, f0);
        vst1q_s8(out_b + 6*size + ii, g0);
        vst1q_s8(out_b + 7*size + ii, h0);
    }

    return bshuf_trans_byte_elem_remainder(in, out, size, 8,
            size - size % 16);
}


/* Transpose bytes within elements using best NEON algorithm available. */
static int64_t bshuf_trans_byte_elem_NEON_hier_with_buf(const void* in, void* out,
         const size_t size, const size_t elem_size, void* tmp_buf) {

    size_t nchunk_elem;
    int64_t count;

    if ((elem_size % 8) == 0) {
        nchunk_elem = elem_size / 8;
        TRANS_ELEM_TYPE(in, out, size, nchunk_elem, int64_t);
        count = bshuf_trans_byte_elem_NEON_64(out, tmp_buf,
                size * nchunk_elem);
        bshuf_trans_elem(tmp_buf, out, 8, nchunk_elem, size);
    } else if ((elem_size % 4) == 0) {
        nchunk_elem = elem_size / 4;
        TRANS_ELEM_TYPE(in, out, size, nchunk_elem, int32_t);
        count = bshuf_trans_byte_elem_NEON_32(out, tmp_buf,
                size * nchunk_elem);
        bshuf_trans_elem(tmp_buf, out, 4, nchunk_elem, size);
    } else {
        // Not used since scalar algorithm is faster.
        nchunk_elem = elem_size / 2;
        TRANS_ELEM_TYPE(in, out, size, nchunk_elem, int16_t);
        count = bshuf_trans_byte_elem_NEON_16(out, tmp_buf,
                size * nchunk_elem);
        bshuf_trans_elem(tmp_buf, out, 2, nchunk_elem, size);
    }
    return count;
}


static int64_t bshuf_trans_byte_elem_NEON_with_buf(const void* in, void* out,
         const size_t size, const size_t elem_size, void* tmp_buf) {

    // Trivial cases: power of 2 bytes.
    switch (elem_size) {
        case 1:
            return bshuf_copy(in, out, size, elem_size);
        case 2:
            return bshuf_trans_byte_elem_NEON_16(in, out, size);
        case 4:
            return bshuf_trans_byte_elem_NEON_32(in, out, size);
        case 8:
            return bshuf_trans_byte_elem_NEON_64(in, out, size);
    }

    // Worst case: odd number of bytes. Turns out that this is faster for
    // (odd * 2) byte elements as well (hence % 4).
    if (elem_size % 4) {
        return bshuf_trans_byte_elem_scal(in, out, size, elem_size);
    }

    // Multiple of power of 2: transpose hierarchically using caller scratch.
    return bshuf_trans_byte_elem_NEON_hier_with_buf(in, out, size, elem_size,
            tmp_buf);
}


int64_t bshuf_trans_byte_elem_NEON(const void* in, void* out, const size_t size,
         const size_t elem_size) {

    // Trivial cases: power of 2 bytes.
    switch (elem_size) {
        case 1:
            return bshuf_copy(in, out, size, elem_size);
        case 2:
            return bshuf_trans_byte_elem_NEON_16(in, out, size);
        case 4:
            return bshuf_trans_byte_elem_NEON_32(in, out, size);
        case 8:
            return bshuf_trans_byte_elem_NEON_64(in, out, size);
    }

    // Worst case: odd number of bytes. Turns out that this is faster for
    // (odd * 2) byte elements as well (hence % 4).
    if (elem_size % 4) {
        return bshuf_trans_byte_elem_scal(in, out, size, elem_size);
    }

    // Multiple of power of 2: transpose hierarchically.
    return bshuf_run_with_scratch(&bshuf_trans_byte_elem_NEON_hier_with_buf,
            in, out, size, elem_size);
}

uint64_t neonmovemask_bulk(uint8x16_t p0, uint8x16_t p1, uint8x16_t p2, uint8x16_t p3) {
  const uint8x16_t bitmask = { 0x01, 0x02, 0x4, 0x8, 0x10, 0x20, 0x40, 0x80,
                               0x01, 0x02, 0x4, 0x8, 0x10, 0x20, 0x40, 0x80};
  uint8x16_t t0 = vandq_u8(p0, bitmask);
  uint8x16_t t1 = vandq_u8(p1, bitmask);
  uint8x16_t t2 = vandq_u8(p2, bitmask);
  uint8x16_t t3 = vandq_u8(p3, bitmask);
  uint8x16_t sum0 = vpaddq_u8(t0, t1);
  uint8x16_t sum1 = vpaddq_u8(t2, t3);
  sum0 = vpaddq_u8(sum0, sum1);
  sum0 = vpaddq_u8(sum0, sum0);
  return vgetq_lane_u64(vreinterpretq_u64_u8(sum0), 0);
}

#if !defined(__AARCH64EB__) && (!defined(__BYTE_ORDER__) || (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__))
#define BSHUF_NEON_LE 1
#endif

#ifdef BSHUF_NEON_LE

/* Transpose two 8x8 bit-matrices in parallel across the two 64-bit lanes. */
static inline uint64x2_t bshuf_neon_trans_bit_8x8(uint64x2_t x) {
    const uint64x2_t m0 = vdupq_n_u64(0x00AA00AA00AA00AAULL);
    const uint64x2_t m1 = vdupq_n_u64(0x0000CCCC0000CCCCULL);
    const uint64x2_t m2 = vdupq_n_u64(0x00000000F0F0F0F0ULL);
    uint64x2_t t;
    t = vandq_u64(veorq_u64(x, vshrq_n_u64(x, 7)), m0);
    x = veorq_u64(x, veorq_u64(t, vshlq_n_u64(t, 7)));
    t = vandq_u64(veorq_u64(x, vshrq_n_u64(x, 14)), m1);
    x = veorq_u64(x, veorq_u64(t, vshlq_n_u64(t, 14)));
    t = vandq_u64(veorq_u64(x, vshrq_n_u64(x, 28)), m2);
    x = veorq_u64(x, veorq_u64(t, vshlq_n_u64(t, 28)));
    return x;
}

/* Zip two 8-byte halves of a bit-transposed vector into 8 uint16_t lanes. */
static inline uint8x16_t bshuf_neon_zip_bitrows_16(uint8x16_t v) {
    return vzip1q_u8(v, vextq_u8(v, v, 8));
}

/* Regroup 4 already-bit-transposed 16B vectors into 8 contiguous 8B rows
 * across r[0..3]: lane l of r[m] holds row kk = 2*m + l. */
static inline void bshuf_neon_transpose_bytes_64(uint8x16_t v0, uint8x16_t v1,
        uint8x16_t v2, uint8x16_t v3, uint64x2_t r[4]) {
    uint16x8_t t0 = vreinterpretq_u16_u8(bshuf_neon_zip_bitrows_16(v0));
    uint16x8_t t1 = vreinterpretq_u16_u8(bshuf_neon_zip_bitrows_16(v1));
    uint16x8_t t2 = vreinterpretq_u16_u8(bshuf_neon_zip_bitrows_16(v2));
    uint16x8_t t3 = vreinterpretq_u16_u8(bshuf_neon_zip_bitrows_16(v3));
    uint32x4_t u0 = vreinterpretq_u32_u16(vzip1q_u16(t0, t1));
    uint32x4_t u1 = vreinterpretq_u32_u16(vzip2q_u16(t0, t1));
    uint32x4_t u2 = vreinterpretq_u32_u16(vzip1q_u16(t2, t3));
    uint32x4_t u3 = vreinterpretq_u32_u16(vzip2q_u16(t2, t3));
    r[0] = vreinterpretq_u64_u32(vzip1q_u32(u0, u2));
    r[1] = vreinterpretq_u64_u32(vzip2q_u32(u0, u2));
    r[2] = vreinterpretq_u64_u32(vzip1q_u32(u1, u3));
    r[3] = vreinterpretq_u64_u32(vzip2q_u32(u1, u3));
}

/* Store a 64-bit lane to an unaligned byte destination without UB. */
static inline void bshuf_neon_store_u64(void *dst, uint64_t val) {
    memcpy(dst, &val, sizeof(val));
}

/* Store a 32-bit lane to an unaligned byte destination without UB. */
static inline void bshuf_neon_store_u32(void *dst, uint32_t val) {
    memcpy(dst, &val, sizeof(val));
}

/* Store a 16-bit lane to an unaligned byte destination without UB. */
static inline void bshuf_neon_store_u16(void *dst, uint16_t val) {
    memcpy(dst, &val, sizeof(val));
}

/* Load 64 bytes, bit-transpose each 8x8 block, and regroup into 8 rows in r[0..3]. */
static inline void bshuf_neon_trans_bit_64(const uint8_t *in_b, uint64x2_t r[4]) {
    uint8x16_t v0 = vreinterpretq_u8_u64(bshuf_neon_trans_bit_8x8(
            vreinterpretq_u64_u8(vld1q_u8(in_b))));
    uint8x16_t v1 = vreinterpretq_u8_u64(bshuf_neon_trans_bit_8x8(
            vreinterpretq_u64_u8(vld1q_u8(in_b + 16))));
    uint8x16_t v2 = vreinterpretq_u8_u64(bshuf_neon_trans_bit_8x8(
            vreinterpretq_u64_u8(vld1q_u8(in_b + 32))));
    uint8x16_t v3 = vreinterpretq_u8_u64(bshuf_neon_trans_bit_8x8(
            vreinterpretq_u64_u8(vld1q_u8(in_b + 48))));
    bshuf_neon_transpose_bytes_64(v0, v1, v2, v3, r);
}

#endif

/* Transpose bits within bytes. */
int64_t bshuf_trans_bit_byte_NEON(const void* in, void* out, const size_t size,
         const size_t elem_size) {
#ifdef BSHUF_NEON_LE
    size_t ii;
    const uint8_t* in_b = (const uint8_t*) in;
    uint8_t* out_b = (uint8_t*) out;
    size_t nbyte = elem_size * size;
    size_t nbyte_bitrow = nbyte / 8;

    CHECK_MULT_EIGHT(nbyte);

    for (ii = 0; ii + 63 < nbyte; ii += 64) {
        uint64x2_t r[4];
        bshuf_neon_trans_bit_64(in_b + ii, r);
        bshuf_neon_store_u64(&out_b[0 * nbyte_bitrow + ii / 8], vgetq_lane_u64(r[0], 0));
        bshuf_neon_store_u64(&out_b[1 * nbyte_bitrow + ii / 8], vgetq_lane_u64(r[0], 1));
        bshuf_neon_store_u64(&out_b[2 * nbyte_bitrow + ii / 8], vgetq_lane_u64(r[1], 0));
        bshuf_neon_store_u64(&out_b[3 * nbyte_bitrow + ii / 8], vgetq_lane_u64(r[1], 1));
        bshuf_neon_store_u64(&out_b[4 * nbyte_bitrow + ii / 8], vgetq_lane_u64(r[2], 0));
        bshuf_neon_store_u64(&out_b[5 * nbyte_bitrow + ii / 8], vgetq_lane_u64(r[2], 1));
        bshuf_neon_store_u64(&out_b[6 * nbyte_bitrow + ii / 8], vgetq_lane_u64(r[3], 0));
        bshuf_neon_store_u64(&out_b[7 * nbyte_bitrow + ii / 8], vgetq_lane_u64(r[3], 1));
    }
    for (; ii + 15 < nbyte; ii += 16) {
        uint16x8_t t = vreinterpretq_u16_u8(bshuf_neon_zip_bitrows_16(
                vreinterpretq_u8_u64(bshuf_neon_trans_bit_8x8(
                        vreinterpretq_u64_u8(vld1q_u8(in_b + ii))))));
        bshuf_neon_store_u16(&out_b[0 * nbyte_bitrow + ii / 8], vgetq_lane_u16(t, 0));
        bshuf_neon_store_u16(&out_b[1 * nbyte_bitrow + ii / 8], vgetq_lane_u16(t, 1));
        bshuf_neon_store_u16(&out_b[2 * nbyte_bitrow + ii / 8], vgetq_lane_u16(t, 2));
        bshuf_neon_store_u16(&out_b[3 * nbyte_bitrow + ii / 8], vgetq_lane_u16(t, 3));
        bshuf_neon_store_u16(&out_b[4 * nbyte_bitrow + ii / 8], vgetq_lane_u16(t, 4));
        bshuf_neon_store_u16(&out_b[5 * nbyte_bitrow + ii / 8], vgetq_lane_u16(t, 5));
        bshuf_neon_store_u16(&out_b[6 * nbyte_bitrow + ii / 8], vgetq_lane_u16(t, 6));
        bshuf_neon_store_u16(&out_b[7 * nbyte_bitrow + ii / 8], vgetq_lane_u16(t, 7));
    }
    if (ii < nbyte) {
        return bshuf_trans_bit_byte_remainder(in, out, size, elem_size, ii);
    }
    return (int64_t) nbyte;
#else
    size_t ii;
    const char* in_b = (const char*) in;
    char* out_b = (char*) out;
    int64_t count;
    size_t nbyte = elem_size * size;

    CHECK_MULT_EIGHT(nbyte);

    const uint8x16_t a0 = vdupq_n_u8(0x80);
    const uint8x16_t a1 = vdupq_n_u8(0x40);
    const uint8x16_t a2 = vdupq_n_u8(0x20);
    const uint8x16_t a3 = vdupq_n_u8(0x10);
    const uint8x16_t a4 = vdupq_n_u8(0x8);
    const uint8x16_t a5 = vdupq_n_u8(0x4);
    const uint8x16_t a6 = vdupq_n_u8(0x2);
    const uint8x16_t a7 = vdupq_n_u8(0x1);

    for (ii = 0; ii + 15 < nbyte; ii += 16) {
        uint8x16_t x = vld1q_u8((const uint8_t *)(in_b + ii));
        uint8x16_t x0 = vceqq_u8(a0, vandq_u8(x, a0));
        uint8x16_t x1 = vceqq_u8(a1, vandq_u8(x, a1));
        uint8x16_t x2 = vceqq_u8(a2, vandq_u8(x, a2));
        uint8x16_t x3 = vceqq_u8(a3, vandq_u8(x, a3));
        uint8x16_t x4 = vceqq_u8(a4, vandq_u8(x, a4));
        uint8x16_t x5 = vceqq_u8(a5, vandq_u8(x, a5));
        uint8x16_t x6 = vceqq_u8(a6, vandq_u8(x, a6));
        uint8x16_t x7 = vceqq_u8(a7, vandq_u8(x, a7));

        uint64_t out_lanes[2];
        out_lanes[0] = neonmovemask_bulk(x0, x1, x2, x3);
        out_lanes[1] = neonmovemask_bulk(x4, x5, x6, x7);
        int kk;
        for (kk = 0; kk < 8; kk++) {
            memcpy(&out_b[((7 - kk) * nbyte + ii) / 8],
                   (const char *)out_lanes + (size_t)kk * sizeof(uint16_t),
                   sizeof(uint16_t));
        }
    }
    count = bshuf_trans_bit_byte_remainder(in, out, size, elem_size,
            nbyte - nbyte % 16);
    return count;
#endif
}


/* Transpose bits within elements. */
int64_t bshuf_trans_bit_elem_NEON_with_buf(const void* in, void* out,
         const size_t size, const size_t elem_size, void* tmp_buf) {

    int64_t count;

    CHECK_MULT_EIGHT(size);
    if (size == 0) return 0;
    if (elem_size == 1) {
        return bshuf_trans_bit_byte_NEON(in, out, size, 1);
    }
    if (tmp_buf == NULL) return -1;
    count = bshuf_trans_byte_elem_NEON_with_buf(in, tmp_buf, size, elem_size, out);
    if (count < 0) return count;
    for (size_t ee = 0; ee < elem_size; ee++) {
        count = bshuf_trans_bit_byte_NEON(
                (const char*) tmp_buf + ee * size,
                (char*) out + ee * size, size, 1);
        if (count < 0) return count;
    }
    return (int64_t)(size * elem_size);
}


int64_t bshuf_trans_bit_elem_NEON(const void* in, void* out, const size_t size,
         const size_t elem_size) {

    CHECK_MULT_EIGHT(size);
    return bshuf_run_with_scratch(&bshuf_trans_bit_elem_NEON_with_buf,
            in, out, size, elem_size);
}


/* For data organized into a row for each bit (8 * elem_size rows), transpose
 * the bytes. */
int64_t bshuf_trans_byte_bitrow_NEON(const void* in, void* out, const size_t size,
         const size_t elem_size) {

    size_t ii, jj;
    const char* in_b = (const char*) in;
    char* out_b = (char*) out;

    CHECK_MULT_EIGHT(size);

    size_t nrows = 8 * elem_size;
    size_t nbyte_row = size / 8;

    int8x16_t a0, b0, c0, d0, e0, f0, g0, h0;
    int8x16_t a1, b1, c1, d1, e1, f1, g1, h1;

    for (ii = 0; ii + 7 < nrows; ii += 8) {
        for (jj = 0; jj + 15 < nbyte_row; jj += 16) {
            a0 = vld1q_s8(in_b + (ii + 0)*nbyte_row + jj);
            b0 = vld1q_s8(in_b + (ii + 1)*nbyte_row + jj);
            c0 = vld1q_s8(in_b + (ii + 2)*nbyte_row + jj);
            d0 = vld1q_s8(in_b + (ii + 3)*nbyte_row + jj);
            e0 = vld1q_s8(in_b + (ii + 4)*nbyte_row + jj);
            f0 = vld1q_s8(in_b + (ii + 5)*nbyte_row + jj);
            g0 = vld1q_s8(in_b + (ii + 6)*nbyte_row + jj);
            h0 = vld1q_s8(in_b + (ii + 7)*nbyte_row + jj);

            a1 = vzip1q_s8(a0, b0);
            b1 = vzip1q_s8(c0, d0);
            c1 = vzip1q_s8(e0, f0);
            d1 = vzip1q_s8(g0, h0);
            e1 = vzip2q_s8(a0, b0);
            f1 = vzip2q_s8(c0, d0);
            g1 = vzip2q_s8(e0, f0);
            h1 = vzip2q_s8(g0, h0);

            a0 = (int8x16_t) vzip1q_s16 (vreinterpretq_s16_s8 (a1), vreinterpretq_s16_s8 (b1));
            b0=  (int8x16_t) vzip1q_s16 (vreinterpretq_s16_s8 (c1), vreinterpretq_s16_s8 (d1));
            c0 = (int8x16_t) vzip2q_s16 (vreinterpretq_s16_s8 (a1), vreinterpretq_s16_s8 (b1));
            d0 = (int8x16_t) vzip2q_s16 (vreinterpretq_s16_s8 (c1), vreinterpretq_s16_s8 (d1));
            e0 = (int8x16_t) vzip1q_s16 (vreinterpretq_s16_s8 (e1), vreinterpretq_s16_s8 (f1));
            f0 = (int8x16_t) vzip1q_s16 (vreinterpretq_s16_s8 (g1), vreinterpretq_s16_s8 (h1));
            g0 = (int8x16_t) vzip2q_s16 (vreinterpretq_s16_s8 (e1), vreinterpretq_s16_s8 (f1));
            h0 = (int8x16_t) vzip2q_s16 (vreinterpretq_s16_s8 (g1), vreinterpretq_s16_s8 (h1));

            a1 = (int8x16_t) vzip1q_s32 (vreinterpretq_s32_s8 (a0), vreinterpretq_s32_s8 (b0));
            b1 = (int8x16_t) vzip2q_s32 (vreinterpretq_s32_s8 (a0), vreinterpretq_s32_s8 (b0));
            c1 = (int8x16_t) vzip1q_s32 (vreinterpretq_s32_s8 (c0), vreinterpretq_s32_s8 (d0));
            d1 = (int8x16_t) vzip2q_s32 (vreinterpretq_s32_s8 (c0), vreinterpretq_s32_s8 (d0));
            e1 = (int8x16_t) vzip1q_s32 (vreinterpretq_s32_s8 (e0), vreinterpretq_s32_s8 (f0));
            f1 = (int8x16_t) vzip2q_s32 (vreinterpretq_s32_s8 (e0), vreinterpretq_s32_s8 (f0));
            g1 = (int8x16_t) vzip1q_s32 (vreinterpretq_s32_s8 (g0), vreinterpretq_s32_s8 (h0));
            h1 = (int8x16_t) vzip2q_s32 (vreinterpretq_s32_s8 (g0), vreinterpretq_s32_s8 (h0));

            vst1_s8((int8_t *)(out_b + (jj + 0) * nrows + ii), vget_low_s8(a1));
            vst1_s8((int8_t *)(out_b + (jj + 1) * nrows + ii), vget_high_s8(a1));
            vst1_s8((int8_t *)(out_b + (jj + 2) * nrows + ii), vget_low_s8(b1));
            vst1_s8((int8_t *)(out_b + (jj + 3) * nrows + ii), vget_high_s8(b1));
            vst1_s8((int8_t *)(out_b + (jj + 4) * nrows + ii), vget_low_s8(c1));
            vst1_s8((int8_t *)(out_b + (jj + 5) * nrows + ii), vget_high_s8(c1));
            vst1_s8((int8_t *)(out_b + (jj + 6) * nrows + ii), vget_low_s8(d1));
            vst1_s8((int8_t *)(out_b + (jj + 7) * nrows + ii), vget_high_s8(d1));
            vst1_s8((int8_t *)(out_b + (jj + 8) * nrows + ii), vget_low_s8(e1));
            vst1_s8((int8_t *)(out_b + (jj + 9) * nrows + ii), vget_high_s8(e1));
            vst1_s8((int8_t *)(out_b + (jj + 10) * nrows + ii), vget_low_s8(f1));
            vst1_s8((int8_t *)(out_b + (jj + 11) * nrows + ii), vget_high_s8(f1));
            vst1_s8((int8_t *)(out_b + (jj + 12) * nrows + ii), vget_low_s8(g1));
            vst1_s8((int8_t *)(out_b + (jj + 13) * nrows + ii), vget_high_s8(g1));
            vst1_s8((int8_t *)(out_b + (jj + 14) * nrows + ii), vget_low_s8(h1));
            vst1_s8((int8_t *)(out_b + (jj + 15) * nrows + ii), vget_high_s8(h1));
        }
        for (jj = nbyte_row - nbyte_row % 16; jj < nbyte_row; jj ++) {
            out_b[jj * nrows + ii + 0] = in_b[(ii + 0)*nbyte_row + jj];
            out_b[jj * nrows + ii + 1] = in_b[(ii + 1)*nbyte_row + jj];
            out_b[jj * nrows + ii + 2] = in_b[(ii + 2)*nbyte_row + jj];
            out_b[jj * nrows + ii + 3] = in_b[(ii + 3)*nbyte_row + jj];
            out_b[jj * nrows + ii + 4] = in_b[(ii + 4)*nbyte_row + jj];
            out_b[jj * nrows + ii + 5] = in_b[(ii + 5)*nbyte_row + jj];
            out_b[jj * nrows + ii + 6] = in_b[(ii + 6)*nbyte_row + jj];
            out_b[jj * nrows + ii + 7] = in_b[(ii + 7)*nbyte_row + jj];
        }
    }
    return size * elem_size;
}


/* Shuffle bits within the bytes of eight element blocks. */
int64_t bshuf_shuffle_bit_eightelem_NEON(const void* in, void* out, const size_t size,
         const size_t elem_size) {
#ifdef BSHUF_NEON_LE
    CHECK_MULT_EIGHT(size);

    const uint8_t* in_b = (const uint8_t*) in;
    uint8_t* out_b = (uint8_t*) out;
    size_t ii, jj;
    size_t nbyte = elem_size * size;

    if (elem_size == 1) {
        for (ii = 0; ii + 15 < nbyte; ii += 16) {
            uint64x2_t v = bshuf_neon_trans_bit_8x8(
                    vreinterpretq_u64_u8(vld1q_u8(in_b + ii)));
            vst1q_u8(out_b + ii, vreinterpretq_u8_u64(v));
        }
        if (ii < nbyte) {
            bshuf_shuffle_bit_eightelem_scal(in_b + ii, out_b + ii, 8, 1);
        }
    } else if (elem_size == 2) {
        for (ii = 0; ii + 15 < nbyte; ii += 16) {
            uint8x16_t v = vreinterpretq_u8_u64(bshuf_neon_trans_bit_8x8(
                    vreinterpretq_u64_u8(vld1q_u8(in_b + ii))));
            vst1q_u8(out_b + ii, bshuf_neon_zip_bitrows_16(v));
        }
    } else if (elem_size == 4) {
        for (ii = 0; ii + 31 < nbyte; ii += 32) {
            uint16x8_t t0 = vreinterpretq_u16_u8(bshuf_neon_zip_bitrows_16(
                    vreinterpretq_u8_u64(bshuf_neon_trans_bit_8x8(
                            vreinterpretq_u64_u8(vld1q_u8(in_b + ii))))));
            uint16x8_t t1 = vreinterpretq_u16_u8(bshuf_neon_zip_bitrows_16(
                    vreinterpretq_u8_u64(bshuf_neon_trans_bit_8x8(
                            vreinterpretq_u64_u8(vld1q_u8(in_b + ii + 16))))));
            vst1q_u8(out_b + ii, vreinterpretq_u8_u16(vzip1q_u16(t0, t1)));
            vst1q_u8(out_b + ii + 16, vreinterpretq_u8_u16(vzip2q_u16(t0, t1)));
        }
    } else if (elem_size == 8) {
        for (ii = 0; ii + 63 < nbyte; ii += 64) {
            uint64x2_t r[4];
            bshuf_neon_trans_bit_64(in_b + ii, r);
            vst1q_u8(out_b + ii, vreinterpretq_u8_u64(r[0]));
            vst1q_u8(out_b + ii + 16, vreinterpretq_u8_u64(r[1]));
            vst1q_u8(out_b + ii + 32, vreinterpretq_u8_u64(r[2]));
            vst1q_u8(out_b + ii + 48, vreinterpretq_u8_u64(r[3]));
        }
    } else {
        size_t block_bytes = 8 * elem_size;
        for (ii = 0; ii + block_bytes - 1 < nbyte; ii += block_bytes) {
            jj = 0;
            for (; jj + 63 < block_bytes; jj += 64) {
                uint64x2_t r[4];
                bshuf_neon_trans_bit_64(in_b + ii + jj, r);
                uint8_t* p = out_b + ii + jj / 8;
                bshuf_neon_store_u64(p + 0 * elem_size, vgetq_lane_u64(r[0], 0));
                bshuf_neon_store_u64(p + 1 * elem_size, vgetq_lane_u64(r[0], 1));
                bshuf_neon_store_u64(p + 2 * elem_size, vgetq_lane_u64(r[1], 0));
                bshuf_neon_store_u64(p + 3 * elem_size, vgetq_lane_u64(r[1], 1));
                bshuf_neon_store_u64(p + 4 * elem_size, vgetq_lane_u64(r[2], 0));
                bshuf_neon_store_u64(p + 5 * elem_size, vgetq_lane_u64(r[2], 1));
                bshuf_neon_store_u64(p + 6 * elem_size, vgetq_lane_u64(r[3], 0));
                bshuf_neon_store_u64(p + 7 * elem_size, vgetq_lane_u64(r[3], 1));
            }
            if (jj + 31 < block_bytes) {
                uint16x8_t t0 = vreinterpretq_u16_u8(bshuf_neon_zip_bitrows_16(
                        vreinterpretq_u8_u64(bshuf_neon_trans_bit_8x8(
                                vreinterpretq_u64_u8(vld1q_u8(in_b + ii + jj))))));
                uint16x8_t t1 = vreinterpretq_u16_u8(bshuf_neon_zip_bitrows_16(
                        vreinterpretq_u8_u64(bshuf_neon_trans_bit_8x8(
                                vreinterpretq_u64_u8(vld1q_u8(in_b + ii + jj + 16))))));
                uint32x4_t u0 = vreinterpretq_u32_u16(vzip1q_u16(t0, t1));
                uint32x4_t u1 = vreinterpretq_u32_u16(vzip2q_u16(t0, t1));
                uint8_t* p = out_b + ii + jj / 8;
                bshuf_neon_store_u32(p + 0 * elem_size, vgetq_lane_u32(u0, 0));
                bshuf_neon_store_u32(p + 1 * elem_size, vgetq_lane_u32(u0, 1));
                bshuf_neon_store_u32(p + 2 * elem_size, vgetq_lane_u32(u0, 2));
                bshuf_neon_store_u32(p + 3 * elem_size, vgetq_lane_u32(u0, 3));
                bshuf_neon_store_u32(p + 4 * elem_size, vgetq_lane_u32(u1, 0));
                bshuf_neon_store_u32(p + 5 * elem_size, vgetq_lane_u32(u1, 1));
                bshuf_neon_store_u32(p + 6 * elem_size, vgetq_lane_u32(u1, 2));
                bshuf_neon_store_u32(p + 7 * elem_size, vgetq_lane_u32(u1, 3));
                jj += 32;
            }
            if (jj + 15 < block_bytes) {
                uint16x8_t t = vreinterpretq_u16_u8(bshuf_neon_zip_bitrows_16(
                        vreinterpretq_u8_u64(bshuf_neon_trans_bit_8x8(
                                vreinterpretq_u64_u8(vld1q_u8(in_b + ii + jj))))));
                uint8_t* p = out_b + ii + jj / 8;
                bshuf_neon_store_u16(p + 0 * elem_size, vgetq_lane_u16(t, 0));
                bshuf_neon_store_u16(p + 1 * elem_size, vgetq_lane_u16(t, 1));
                bshuf_neon_store_u16(p + 2 * elem_size, vgetq_lane_u16(t, 2));
                bshuf_neon_store_u16(p + 3 * elem_size, vgetq_lane_u16(t, 3));
                bshuf_neon_store_u16(p + 4 * elem_size, vgetq_lane_u16(t, 4));
                bshuf_neon_store_u16(p + 5 * elem_size, vgetq_lane_u16(t, 5));
                bshuf_neon_store_u16(p + 6 * elem_size, vgetq_lane_u16(t, 6));
                bshuf_neon_store_u16(p + 7 * elem_size, vgetq_lane_u16(t, 7));
                jj += 16;
            }
            if (jj < block_bytes) {
                uint64_t x, tmp;
                memcpy(&x, in_b + ii + jj, sizeof(x));
                TRANS_BIT_8X8(x, tmp);
                uint8_t* p = out_b + ii + jj / 8;
                p[0 * elem_size] = (uint8_t)(x);
                p[1 * elem_size] = (uint8_t)(x >> 8);
                p[2 * elem_size] = (uint8_t)(x >> 16);
                p[3 * elem_size] = (uint8_t)(x >> 24);
                p[4 * elem_size] = (uint8_t)(x >> 32);
                p[5 * elem_size] = (uint8_t)(x >> 40);
                p[6 * elem_size] = (uint8_t)(x >> 48);
                p[7 * elem_size] = (uint8_t)(x >> 56);
            }
        }
    }
    return (int64_t) nbyte;
#else
    CHECK_MULT_EIGHT(size);

    // With a bit of care, this could be written such that such that it is
    // in_buf = out_buf safe.
    const char* in_b = (const char*) in;
    char* out_b = (char*) out;

    size_t ii, jj, kk;
    size_t nbyte = elem_size * size;

    if (elem_size % 2) {
        return bshuf_shuffle_bit_eightelem_scal(in, out, size, elem_size);
    } else {
        const uint8x16_t a0 = vdupq_n_u8(0x80);
        const uint8x16_t a1 = vdupq_n_u8(0x40);
        const uint8x16_t a2 = vdupq_n_u8(0x20);
        const uint8x16_t a3 = vdupq_n_u8(0x10);
        const uint8x16_t a4 = vdupq_n_u8(0x8);
        const uint8x16_t a5 = vdupq_n_u8(0x4);
        const uint8x16_t a6 = vdupq_n_u8(0x2);
        const uint8x16_t a7 = vdupq_n_u8(0x1);
        for (ii = 0; ii + 8 * elem_size - 1 < nbyte;
                ii += 8 * elem_size) {
            for (jj = 0; jj + 15 < 8 * elem_size; jj += 16) {
                uint8x16_t x = vld1q_u8((const uint8_t *)&in_b[ii + jj]);
                uint8x16_t x0 = vceqq_u8(a0, vandq_u8(x, a0));
                uint8x16_t x1 = vceqq_u8(a1, vandq_u8(x, a1));
                uint8x16_t x2 = vceqq_u8(a2, vandq_u8(x, a2));
                uint8x16_t x3 = vceqq_u8(a3, vandq_u8(x, a3));
                uint8x16_t x4 = vceqq_u8(a4, vandq_u8(x, a4));
                uint8x16_t x5 = vceqq_u8(a5, vandq_u8(x, a5));
                uint8x16_t x6 = vceqq_u8(a6, vandq_u8(x, a6));
                uint8x16_t x7 = vceqq_u8(a7, vandq_u8(x, a7));

                uint64_t out_lanes[2];
                out_lanes[0] = neonmovemask_bulk(x0, x1, x2, x3);
                out_lanes[1] = neonmovemask_bulk(x4, x5, x6, x7);

                for (kk = 0; kk < 8; kk++) {
                    size_t ind = (ii + jj / 8 + (7 - kk) * elem_size);
                    memcpy(&out_b[ind],
                           (const char *)out_lanes + kk * sizeof(uint16_t),
                           sizeof(uint16_t));
                }
            }
        }
    }
    return size * elem_size;
#endif
}


#ifdef BSHUF_NEON_LE

static inline int bshuf_neon_ptrs_overlap(const void *a, const void *b,
        size_t nbytes) {
    if (nbytes == 0) return 0;
    uintptr_t ua = (uintptr_t)a;
    uintptr_t ub = (uintptr_t)b;
    if (ua <= ub) {
        return (ub - ua) < nbytes;
    }
    return (ua - ub) < nbytes;
}

/* Decode 8 bit-rows of 16 bytes each (128 elements of a single byte-lane)
 * into 8 contiguous 16-byte vectors out[0..7] in element order. */
static inline void bshuf_neon_decode_lane_128(
        const uint8_t *in_b, size_t nbyte_row, size_t jj, uint8x16_t out[8]) {
    uint8x16_t r0 = vld1q_u8(in_b + 0 * nbyte_row + jj);
    uint8x16_t r1 = vld1q_u8(in_b + 1 * nbyte_row + jj);
    uint8x16_t r2 = vld1q_u8(in_b + 2 * nbyte_row + jj);
    uint8x16_t r3 = vld1q_u8(in_b + 3 * nbyte_row + jj);
    uint8x16_t r4 = vld1q_u8(in_b + 4 * nbyte_row + jj);
    uint8x16_t r5 = vld1q_u8(in_b + 5 * nbyte_row + jj);
    uint8x16_t r6 = vld1q_u8(in_b + 6 * nbyte_row + jj);
    uint8x16_t r7 = vld1q_u8(in_b + 7 * nbyte_row + jj);

    const uint8x16_t m55 = vdupq_n_u8(0x55);
    const uint8x16_t mAA = vdupq_n_u8(0xAA);
    const uint8x16_t m33 = vdupq_n_u8(0x33);
    const uint8x16_t mCC = vdupq_n_u8(0xCC);

    /* Stage 1: 1-bit interleave across adjacent bit-planes. */
    uint8x16_t u0 = vbslq_u8(m55, r0, vshlq_n_u8(r1, 1));
    uint8x16_t u1 = vbslq_u8(mAA, r1, vshrq_n_u8(r0, 1));
    uint8x16_t u2 = vbslq_u8(m55, r2, vshlq_n_u8(r3, 1));
    uint8x16_t u3 = vbslq_u8(mAA, r3, vshrq_n_u8(r2, 1));
    uint8x16_t u4 = vbslq_u8(m55, r4, vshlq_n_u8(r5, 1));
    uint8x16_t u5 = vbslq_u8(mAA, r5, vshrq_n_u8(r4, 1));
    uint8x16_t u6 = vbslq_u8(m55, r6, vshlq_n_u8(r7, 1));
    uint8x16_t u7 = vbslq_u8(mAA, r7, vshrq_n_u8(r6, 1));

    /* Stage 2: 2-bit interleave. */
    uint8x16_t v0 = vbslq_u8(m33, u0, vshlq_n_u8(u2, 2));
    uint8x16_t v2 = vbslq_u8(mCC, u2, vshrq_n_u8(u0, 2));
    uint8x16_t v1 = vbslq_u8(m33, u1, vshlq_n_u8(u3, 2));
    uint8x16_t v3 = vbslq_u8(mCC, u3, vshrq_n_u8(u1, 2));
    uint8x16_t v4 = vbslq_u8(m33, u4, vshlq_n_u8(u6, 2));
    uint8x16_t v6 = vbslq_u8(mCC, u6, vshrq_n_u8(u4, 2));
    uint8x16_t v5 = vbslq_u8(m33, u5, vshlq_n_u8(u7, 2));
    uint8x16_t v7 = vbslq_u8(mCC, u7, vshrq_n_u8(u5, 2));

    /* Stage 3: 4-bit interleave using single-instruction shift-insert. */
    uint8x16_t w0 = vsliq_n_u8(v0, v4, 4);
    uint8x16_t w4 = vsriq_n_u8(v4, v0, 4);
    uint8x16_t w1 = vsliq_n_u8(v1, v5, 4);
    uint8x16_t w5 = vsriq_n_u8(v5, v1, 4);
    uint8x16_t w2 = vsliq_n_u8(v2, v6, 4);
    uint8x16_t w6 = vsriq_n_u8(v6, v2, 4);
    uint8x16_t w3 = vsliq_n_u8(v3, v7, 4);
    uint8x16_t w7 = vsriq_n_u8(v7, v3, 4);

    /* Stage 4: 8x16 byte transpose into 128 contiguous element bytes. */
    uint16x8_t p0 = vreinterpretq_u16_u8(vzip1q_u8(w0, w1));
    uint16x8_t p1 = vreinterpretq_u16_u8(vzip2q_u8(w0, w1));
    uint16x8_t p2 = vreinterpretq_u16_u8(vzip1q_u8(w2, w3));
    uint16x8_t p3 = vreinterpretq_u16_u8(vzip2q_u8(w2, w3));
    uint16x8_t p4 = vreinterpretq_u16_u8(vzip1q_u8(w4, w5));
    uint16x8_t p5 = vreinterpretq_u16_u8(vzip2q_u8(w4, w5));
    uint16x8_t p6 = vreinterpretq_u16_u8(vzip1q_u8(w6, w7));
    uint16x8_t p7 = vreinterpretq_u16_u8(vzip2q_u8(w6, w7));

    uint32x4_t q0 = vreinterpretq_u32_u16(vzip1q_u16(p0, p2));
    uint32x4_t q1 = vreinterpretq_u32_u16(vzip2q_u16(p0, p2));
    uint32x4_t q2 = vreinterpretq_u32_u16(vzip1q_u16(p4, p6));
    uint32x4_t q3 = vreinterpretq_u32_u16(vzip2q_u16(p4, p6));
    uint32x4_t q4 = vreinterpretq_u32_u16(vzip1q_u16(p1, p3));
    uint32x4_t q5 = vreinterpretq_u32_u16(vzip2q_u16(p1, p3));
    uint32x4_t q6 = vreinterpretq_u32_u16(vzip1q_u16(p5, p7));
    uint32x4_t q7 = vreinterpretq_u32_u16(vzip2q_u16(p5, p7));

    out[0] = vreinterpretq_u8_u32(vzip1q_u32(q0, q2));
    out[1] = vreinterpretq_u8_u32(vzip2q_u32(q0, q2));
    out[2] = vreinterpretq_u8_u32(vzip1q_u32(q1, q3));
    out[3] = vreinterpretq_u8_u32(vzip2q_u32(q1, q3));
    out[4] = vreinterpretq_u8_u32(vzip1q_u32(q4, q6));
    out[5] = vreinterpretq_u8_u32(vzip2q_u32(q4, q6));
    out[6] = vreinterpretq_u8_u32(vzip1q_u32(q5, q7));
    out[7] = vreinterpretq_u8_u32(vzip2q_u32(q5, q7));
}

/* Transpose 8 byte-lanes of 16 elements (8x16 -> 16x8) in registers. */
static inline void bshuf_neon_interleave_8x16(
        const uint8_t tile[8][128], size_t k, uint8x16_t z[8]) {
    uint8x16_t a0 = vld1q_u8(tile[0] + k * 16);
    uint8x16_t a1 = vld1q_u8(tile[1] + k * 16);
    uint8x16_t a2 = vld1q_u8(tile[2] + k * 16);
    uint8x16_t a3 = vld1q_u8(tile[3] + k * 16);
    uint8x16_t a4 = vld1q_u8(tile[4] + k * 16);
    uint8x16_t a5 = vld1q_u8(tile[5] + k * 16);
    uint8x16_t a6 = vld1q_u8(tile[6] + k * 16);
    uint8x16_t a7 = vld1q_u8(tile[7] + k * 16);

    uint16x8_t p0 = vreinterpretq_u16_u8(vzip1q_u8(a0, a1));
    uint16x8_t p1 = vreinterpretq_u16_u8(vzip2q_u8(a0, a1));
    uint16x8_t p2 = vreinterpretq_u16_u8(vzip1q_u8(a2, a3));
    uint16x8_t p3 = vreinterpretq_u16_u8(vzip2q_u8(a2, a3));
    uint16x8_t p4 = vreinterpretq_u16_u8(vzip1q_u8(a4, a5));
    uint16x8_t p5 = vreinterpretq_u16_u8(vzip2q_u8(a4, a5));
    uint16x8_t p6 = vreinterpretq_u16_u8(vzip1q_u8(a6, a7));
    uint16x8_t p7 = vreinterpretq_u16_u8(vzip2q_u8(a6, a7));

    uint32x4_t q0 = vreinterpretq_u32_u16(vzip1q_u16(p0, p2));
    uint32x4_t q1 = vreinterpretq_u32_u16(vzip2q_u16(p0, p2));
    uint32x4_t q2 = vreinterpretq_u32_u16(vzip1q_u16(p4, p6));
    uint32x4_t q3 = vreinterpretq_u32_u16(vzip2q_u16(p4, p6));
    uint32x4_t q4 = vreinterpretq_u32_u16(vzip1q_u16(p1, p3));
    uint32x4_t q5 = vreinterpretq_u32_u16(vzip2q_u16(p1, p3));
    uint32x4_t q6 = vreinterpretq_u32_u16(vzip1q_u16(p5, p7));
    uint32x4_t q7 = vreinterpretq_u32_u16(vzip2q_u16(p5, p7));

    z[0] = vreinterpretq_u8_u32(vzip1q_u32(q0, q2));
    z[1] = vreinterpretq_u8_u32(vzip2q_u32(q0, q2));
    z[2] = vreinterpretq_u8_u32(vzip1q_u32(q1, q3));
    z[3] = vreinterpretq_u8_u32(vzip2q_u32(q1, q3));
    z[4] = vreinterpretq_u8_u32(vzip1q_u32(q4, q6));
    z[5] = vreinterpretq_u8_u32(vzip2q_u32(q4, q6));
    z[6] = vreinterpretq_u8_u32(vzip1q_u32(q5, q7));
    z[7] = vreinterpretq_u8_u32(vzip2q_u32(q5, q7));
}

/* Tail decoder for remaining 8-element groups (< 128 elements). */
static inline void bshuf_neon_untrans_tail_8(const uint8_t *in_b,
        uint8_t *out_b, size_t nbyte_row, size_t elem_size, size_t jj_start) {
    for (size_t jj = jj_start; jj < nbyte_row; jj++) {
        uint8_t *dst = out_b + jj * 8 * elem_size;
        for (size_t ee = 0; ee < elem_size; ee++) {
            const uint8_t *row_base = in_b + (ee * 8) * nbyte_row + jj;
            uint64_t x =
                ((uint64_t)row_base[0 * nbyte_row] << 0)  |
                ((uint64_t)row_base[1 * nbyte_row] << 8)  |
                ((uint64_t)row_base[2 * nbyte_row] << 16) |
                ((uint64_t)row_base[3 * nbyte_row] << 24) |
                ((uint64_t)row_base[4 * nbyte_row] << 32) |
                ((uint64_t)row_base[5 * nbyte_row] << 40) |
                ((uint64_t)row_base[6 * nbyte_row] << 48) |
                ((uint64_t)row_base[7 * nbyte_row] << 56);
            uint64_t tmp;
            TRANS_BIT_8X8(x, tmp);
            for (size_t k = 0; k < 8; k++) {
                dst[k * elem_size + ee] = (uint8_t)(x >> (k * 8));
            }
        }
    }
}

/* Fused single-pass NEON decode (requires non-overlapping in and out). */
static int64_t bshuf_untrans_bit_elem_NEON_fused(const void* in, void* out,
        const size_t size, const size_t elem_size) {
    const uint8_t *in_b = (const uint8_t *)in;
    uint8_t *out_b = (uint8_t *)out;
    size_t nbyte_row = size / 8;
    size_t jj = 0;

    if (size == 0 || elem_size == 0) {
        return 0;
    }

    if (elem_size == 1) {
        for (; jj + 15 < nbyte_row; jj += 16) {
            uint8x16_t b0[8];
            bshuf_neon_decode_lane_128(in_b, nbyte_row, jj, b0);
            uint8_t *dst = out_b + jj * 8;
            for (size_t k = 0; k < 8; k++) {
                vst1q_u8(dst + k * 16, b0[k]);
            }
        }
    } else if (elem_size == 2) {
        for (; jj + 15 < nbyte_row; jj += 16) {
            uint8x16_t b0[8], b1[8];
            bshuf_neon_decode_lane_128(in_b + 0 * 8 * nbyte_row, nbyte_row, jj, b0);
            bshuf_neon_decode_lane_128(in_b + 1 * 8 * nbyte_row, nbyte_row, jj, b1);
            uint8_t *dst = out_b + jj * 16;
            for (size_t k = 0; k < 8; k++) {
                uint8x16x2_t pair = {{b0[k], b1[k]}};
                vst2q_u8(dst + k * 32, pair);
            }
        }
    } else if (elem_size == 3) {
        for (; jj + 15 < nbyte_row; jj += 16) {
            uint8_t tile[3][128];
            for (size_t ee = 0; ee < 3; ee++) {
                uint8x16_t b[8];
                bshuf_neon_decode_lane_128(in_b + ee * 8 * nbyte_row, nbyte_row, jj, b);
                for (size_t k = 0; k < 8; k++) {
                    vst1q_u8(tile[ee] + k * 16, b[k]);
                }
            }
            uint8_t *dst = out_b + jj * 24;
            for (size_t k = 0; k < 8; k++) {
                uint8x16x3_t tri = {{
                    vld1q_u8(tile[0] + k * 16),
                    vld1q_u8(tile[1] + k * 16),
                    vld1q_u8(tile[2] + k * 16)
                }};
                vst3q_u8(dst + k * 48, tri);
            }
        }
    } else if (elem_size == 4) {
        for (; jj + 15 < nbyte_row; jj += 16) {
            uint8_t tile[4][128];
            for (size_t ee = 0; ee < 4; ee++) {
                uint8x16_t b[8];
                bshuf_neon_decode_lane_128(in_b + ee * 8 * nbyte_row, nbyte_row, jj, b);
                for (size_t k = 0; k < 8; k++) {
                    vst1q_u8(tile[ee] + k * 16, b[k]);
                }
            }
            uint8_t *dst = out_b + jj * 32;
            for (size_t k = 0; k < 8; k++) {
                uint8x16x4_t quad = {{
                    vld1q_u8(tile[0] + k * 16),
                    vld1q_u8(tile[1] + k * 16),
                    vld1q_u8(tile[2] + k * 16),
                    vld1q_u8(tile[3] + k * 16)
                }};
                vst4q_u8(dst + k * 64, quad);
            }
        }
    } else if (elem_size == 8) {
        for (; jj + 15 < nbyte_row; jj += 16) {
            uint8_t tile[8][128];
            for (size_t ee = 0; ee < 8; ee++) {
                uint8x16_t b[8];
                bshuf_neon_decode_lane_128(in_b + ee * 8 * nbyte_row, nbyte_row, jj, b);
                for (size_t k = 0; k < 8; k++) {
                    vst1q_u8(tile[ee] + k * 16, b[k]);
                }
            }
            uint8_t *dst = out_b + jj * 64;
            for (size_t k = 0; k < 8; k++) {
                uint8x16_t z[8];
                bshuf_neon_interleave_8x16(tile, k, z);
                uint8_t *d = dst + k * 128;
                for (size_t m = 0; m < 8; m++) {
                    vst1q_u8(d + m * 16, z[m]);
                }
            }
        }
    } else {
        for (; jj + 15 < nbyte_row; jj += 16) {
            uint8_t *dst_tile = out_b + jj * 8 * elem_size;
            size_t ee = 0;
            for (; ee + 7 < elem_size; ee += 8) {
                uint8_t tile[8][128];
                for (size_t c = 0; c < 8; c++) {
                    uint8x16_t b[8];
                    bshuf_neon_decode_lane_128(
                            in_b + (ee + c) * 8 * nbyte_row, nbyte_row, jj, b);
                    for (size_t k = 0; k < 8; k++) {
                        vst1q_u8(tile[c] + k * 16, b[k]);
                    }
                }
                for (size_t k = 0; k < 8; k++) {
                    uint8x16_t z[8];
                    bshuf_neon_interleave_8x16(tile, k, z);
                    uint8_t *d = dst_tile + (k * 16) * elem_size + ee;
                    for (size_t m = 0; m < 8; m++) {
                        vst1_u8(d + (2 * m + 0) * elem_size, vget_low_u8(z[m]));
                        vst1_u8(d + (2 * m + 1) * elem_size, vget_high_u8(z[m]));
                    }
                }
            }
            if (ee + 3 < elem_size) {
                uint8_t tile[4][128];
                for (size_t c = 0; c < 4; c++) {
                    uint8x16_t b[8];
                    bshuf_neon_decode_lane_128(
                            in_b + (ee + c) * 8 * nbyte_row, nbyte_row, jj, b);
                    for (size_t k = 0; k < 8; k++) {
                        vst1q_u8(tile[c] + k * 16, b[k]);
                    }
                }
                for (size_t k = 0; k < 8; k++) {
                    uint8x16_t a0 = vld1q_u8(tile[0] + k * 16);
                    uint8x16_t a1 = vld1q_u8(tile[1] + k * 16);
                    uint8x16_t a2 = vld1q_u8(tile[2] + k * 16);
                    uint8x16_t a3 = vld1q_u8(tile[3] + k * 16);
                    uint16x8_t p0 = vreinterpretq_u16_u8(vzip1q_u8(a0, a1));
                    uint16x8_t p1 = vreinterpretq_u16_u8(vzip2q_u8(a0, a1));
                    uint16x8_t p2 = vreinterpretq_u16_u8(vzip1q_u8(a2, a3));
                    uint16x8_t p3 = vreinterpretq_u16_u8(vzip2q_u8(a2, a3));
                    uint32x4_t z[4];
                    z[0] = vreinterpretq_u32_u16(vzip1q_u16(p0, p2));
                    z[1] = vreinterpretq_u32_u16(vzip2q_u16(p0, p2));
                    z[2] = vreinterpretq_u32_u16(vzip1q_u16(p1, p3));
                    z[3] = vreinterpretq_u32_u16(vzip2q_u16(p1, p3));
                    uint8_t *d = dst_tile + (k * 16) * elem_size + ee;
                    for (size_t m = 0; m < 4; m++) {
                        bshuf_neon_store_u32(d + (4 * m + 0) * elem_size,
                                vgetq_lane_u32(z[m], 0));
                        bshuf_neon_store_u32(d + (4 * m + 1) * elem_size,
                                vgetq_lane_u32(z[m], 1));
                        bshuf_neon_store_u32(d + (4 * m + 2) * elem_size,
                                vgetq_lane_u32(z[m], 2));
                        bshuf_neon_store_u32(d + (4 * m + 3) * elem_size,
                                vgetq_lane_u32(z[m], 3));
                    }
                }
                ee += 4;
            }
            if (ee + 1 < elem_size) {
                uint8x16_t b0[8], b1[8];
                bshuf_neon_decode_lane_128(
                        in_b + (ee + 0) * 8 * nbyte_row, nbyte_row, jj, b0);
                bshuf_neon_decode_lane_128(
                        in_b + (ee + 1) * 8 * nbyte_row, nbyte_row, jj, b1);
                for (size_t k = 0; k < 8; k++) {
                    uint16x8_t z0 = vreinterpretq_u16_u8(vzip1q_u8(b0[k], b1[k]));
                    uint16x8_t z1 = vreinterpretq_u16_u8(vzip2q_u8(b0[k], b1[k]));
                    uint8_t *d = dst_tile + (k * 16) * elem_size + ee;
                    uint16_t tmp[16];
                    vst1q_u16(tmp, z0);
                    vst1q_u16(tmp + 8, z1);
                    for (size_t m = 0; m < 16; m++) {
                        bshuf_neon_store_u16(d + m * elem_size, tmp[m]);
                    }
                }
                ee += 2;
            }
            if (ee < elem_size) {
                uint8x16_t b0[8];
                bshuf_neon_decode_lane_128(
                        in_b + ee * 8 * nbyte_row, nbyte_row, jj, b0);
                uint8_t tmp[128];
                for (size_t k = 0; k < 8; k++) {
                    vst1q_u8(tmp + k * 16, b0[k]);
                }
                uint8_t *d = dst_tile + ee;
                for (size_t m = 0; m < 128; m++) {
                    d[m * elem_size] = tmp[m];
                }
            }
        }
    }

    if (jj < nbyte_row) {
        bshuf_neon_untrans_tail_8(in_b, out_b, nbyte_row, elem_size, jj);
    }

    return (int64_t)(size * elem_size);
}

#endif


/* Untranspose bits within elements with user-provided buffer. */
int64_t bshuf_untrans_bit_elem_NEON_with_buf(const void* in, void* out, const size_t size,
         const size_t elem_size, void* tmp_buf) {

    int64_t count;

    CHECK_MULT_EIGHT(size);
    if (elem_size != 0 && size > SIZE_MAX / elem_size) return -1;
    if (tmp_buf == NULL) return -1;

#ifdef BSHUF_NEON_LE
    size_t total_bytes = size * elem_size;
    if (total_bytes == 0) return 0;
    if (!bshuf_neon_ptrs_overlap(in, out, total_bytes)) {
        return bshuf_untrans_bit_elem_NEON_fused(in, out, size, elem_size);
    }
    count = bshuf_untrans_bit_elem_NEON_fused(in, tmp_buf, size, elem_size);
    if (count < 0) return count;
    memcpy(out, tmp_buf, total_bytes);
    return count;
#else
    count = bshuf_trans_byte_bitrow_NEON(in, tmp_buf, size, elem_size);
    if (count < 0) return count;
    count = bshuf_shuffle_bit_eightelem_NEON(tmp_buf, out, size, elem_size);

    return count;
#endif
}


/* Untranspose bits within elements. */
int64_t bshuf_untrans_bit_elem_NEON(const void* in, void* out, const size_t size,
         const size_t elem_size) {

#ifdef BSHUF_NEON_LE
    CHECK_MULT_EIGHT(size);
    if (elem_size != 0 && size > SIZE_MAX / elem_size) return -1;
    size_t total_bytes = size * elem_size;
    if (total_bytes == 0) return 0;
    if (!bshuf_neon_ptrs_overlap(in, out, total_bytes)) {
        return bshuf_untrans_bit_elem_NEON_fused(in, out, size, elem_size);
    }
#endif
    return bshuf_untrans_with_stack_or_heap(&bshuf_untrans_bit_elem_NEON_with_buf,
            in, out, size, elem_size);
}

#else // #ifdef USEARMNEON

int64_t bshuf_untrans_bit_elem_NEON_with_buf(const void* in, void* out, const size_t size,
         const size_t elem_size, void* tmp_buf) {
    (void)in;
    (void)out;
    (void)size;
    (void)elem_size;
    (void)tmp_buf;
    return -13;
}


int64_t bshuf_untrans_bit_elem_NEON(const void* in, void* out, const size_t size,
         const size_t elem_size) {
    return -13;
}


int64_t bshuf_trans_bit_elem_NEON_with_buf(const void* in, void* out,
         const size_t size, const size_t elem_size, void* tmp_buf) {
    (void)in; (void)out; (void)size; (void)elem_size; (void)tmp_buf;
    return -13;
}


int64_t bshuf_trans_bit_elem_NEON(const void* in, void* out, const size_t size,
         const size_t elem_size) {
    return -13;
}


int64_t bshuf_trans_byte_bitrow_NEON(const void* in, void* out, const size_t size,
         const size_t elem_size) {
    return -13;
}


int64_t bshuf_trans_bit_byte_NEON(const void* in, void* out, const size_t size,
         const size_t elem_size) {
    return -13;
}


int64_t bshuf_trans_byte_elem_NEON(const void* in, void* out, const size_t size,
         const size_t elem_size) {
    return -13;
}


int64_t bshuf_trans_byte_elem_NEON_64(const void* in, void* out, const size_t size) {
    return -13;
}


int64_t bshuf_trans_byte_elem_NEON_32(const void* in, void* out, const size_t size) {
    return -13;
}


int64_t bshuf_trans_byte_elem_NEON_16(const void* in, void* out, const size_t size) {
    return -13;
}


int64_t bshuf_shuffle_bit_eightelem_NEON(const void* in, void* out, const size_t size,
         const size_t elem_size) {
    return -13;
}


#endif





/* ---- Worker code that uses SSE2 ----
 *
 * The following code makes use of the SSE2 instruction set and specialized
 * 16 byte registers. The SSE2 instructions are present on modern x86
 * processors. The first Intel processor microarchitecture supporting SSE2 was
 * Pentium 4 (2000).
 *
 */

#ifdef USESSE2

/* Transpose bytes within elements for 16 bit elements. */
int64_t bshuf_trans_byte_elem_SSE_16(const void* in, void* out, const size_t size) {

    size_t ii;
    const char *in_b = (const char*) in;
    char *out_b = (char*) out;
    __m128i a0, b0, a1, b1;

    for (ii=0; ii + 15 < size; ii += 16) {
        a0 = _mm_loadu_si128((__m128i *) &in_b[2*ii + 0*16]);
        b0 = _mm_loadu_si128((__m128i *) &in_b[2*ii + 1*16]);

        a1 = _mm_unpacklo_epi8(a0, b0);
        b1 = _mm_unpackhi_epi8(a0, b0);

        a0 = _mm_unpacklo_epi8(a1, b1);
        b0 = _mm_unpackhi_epi8(a1, b1);

        a1 = _mm_unpacklo_epi8(a0, b0);
        b1 = _mm_unpackhi_epi8(a0, b0);

        a0 = _mm_unpacklo_epi8(a1, b1);
        b0 = _mm_unpackhi_epi8(a1, b1);

        _mm_storeu_si128((__m128i *) &out_b[0*size + ii], a0);
        _mm_storeu_si128((__m128i *) &out_b[1*size + ii], b0);
    }
    return bshuf_trans_byte_elem_remainder(in, out, size, 2,
            size - size % 16);
}


/* Transpose bytes within elements for 32 bit elements. */
int64_t bshuf_trans_byte_elem_SSE_32(const void* in, void* out, const size_t size) {

    size_t ii;
    const char *in_b;
    char *out_b;
    in_b = (const char*) in;
    out_b = (char*) out;
    __m128i a0, b0, c0, d0, a1, b1, c1, d1;

    for (ii=0; ii + 15 < size; ii += 16) {
        a0 = _mm_loadu_si128((__m128i *) &in_b[4*ii + 0*16]);
        b0 = _mm_loadu_si128((__m128i *) &in_b[4*ii + 1*16]);
        c0 = _mm_loadu_si128((__m128i *) &in_b[4*ii + 2*16]);
        d0 = _mm_loadu_si128((__m128i *) &in_b[4*ii + 3*16]);

        a1 = _mm_unpacklo_epi8(a0, b0);
        b1 = _mm_unpackhi_epi8(a0, b0);
        c1 = _mm_unpacklo_epi8(c0, d0);
        d1 = _mm_unpackhi_epi8(c0, d0);

        a0 = _mm_unpacklo_epi8(a1, b1);
        b0 = _mm_unpackhi_epi8(a1, b1);
        c0 = _mm_unpacklo_epi8(c1, d1);
        d0 = _mm_unpackhi_epi8(c1, d1);

        a1 = _mm_unpacklo_epi8(a0, b0);
        b1 = _mm_unpackhi_epi8(a0, b0);
        c1 = _mm_unpacklo_epi8(c0, d0);
        d1 = _mm_unpackhi_epi8(c0, d0);

        a0 = _mm_unpacklo_epi64(a1, c1);
        b0 = _mm_unpackhi_epi64(a1, c1);
        c0 = _mm_unpacklo_epi64(b1, d1);
        d0 = _mm_unpackhi_epi64(b1, d1);

        _mm_storeu_si128((__m128i *) &out_b[0*size + ii], a0);
        _mm_storeu_si128((__m128i *) &out_b[1*size + ii], b0);
        _mm_storeu_si128((__m128i *) &out_b[2*size + ii], c0);
        _mm_storeu_si128((__m128i *) &out_b[3*size + ii], d0);
    }
    return bshuf_trans_byte_elem_remainder(in, out, size, 4,
            size - size % 16);
}


/* Transpose bytes within elements for 64 bit elements. */
int64_t bshuf_trans_byte_elem_SSE_64(const void* in, void* out, const size_t size) {

    size_t ii;
    const char* in_b = (const char*) in;
    char* out_b = (char*) out;
    __m128i a0, b0, c0, d0, e0, f0, g0, h0;
    __m128i a1, b1, c1, d1, e1, f1, g1, h1;

    for (ii=0; ii + 15 < size; ii += 16) {
        a0 = _mm_loadu_si128((__m128i *) &in_b[8*ii + 0*16]);
        b0 = _mm_loadu_si128((__m128i *) &in_b[8*ii + 1*16]);
        c0 = _mm_loadu_si128((__m128i *) &in_b[8*ii + 2*16]);
        d0 = _mm_loadu_si128((__m128i *) &in_b[8*ii + 3*16]);
        e0 = _mm_loadu_si128((__m128i *) &in_b[8*ii + 4*16]);
        f0 = _mm_loadu_si128((__m128i *) &in_b[8*ii + 5*16]);
        g0 = _mm_loadu_si128((__m128i *) &in_b[8*ii + 6*16]);
        h0 = _mm_loadu_si128((__m128i *) &in_b[8*ii + 7*16]);

        a1 = _mm_unpacklo_epi8(a0, b0);
        b1 = _mm_unpackhi_epi8(a0, b0);
        c1 = _mm_unpacklo_epi8(c0, d0);
        d1 = _mm_unpackhi_epi8(c0, d0);
        e1 = _mm_unpacklo_epi8(e0, f0);
        f1 = _mm_unpackhi_epi8(e0, f0);
        g1 = _mm_unpacklo_epi8(g0, h0);
        h1 = _mm_unpackhi_epi8(g0, h0);

        a0 = _mm_unpacklo_epi8(a1, b1);
        b0 = _mm_unpackhi_epi8(a1, b1);
        c0 = _mm_unpacklo_epi8(c1, d1);
        d0 = _mm_unpackhi_epi8(c1, d1);
        e0 = _mm_unpacklo_epi8(e1, f1);
        f0 = _mm_unpackhi_epi8(e1, f1);
        g0 = _mm_unpacklo_epi8(g1, h1);
        h0 = _mm_unpackhi_epi8(g1, h1);

        a1 = _mm_unpacklo_epi32(a0, c0);
        b1 = _mm_unpackhi_epi32(a0, c0);
        c1 = _mm_unpacklo_epi32(b0, d0);
        d1 = _mm_unpackhi_epi32(b0, d0);
        e1 = _mm_unpacklo_epi32(e0, g0);
        f1 = _mm_unpackhi_epi32(e0, g0);
        g1 = _mm_unpacklo_epi32(f0, h0);
        h1 = _mm_unpackhi_epi32(f0, h0);

        a0 = _mm_unpacklo_epi64(a1, e1);
        b0 = _mm_unpackhi_epi64(a1, e1);
        c0 = _mm_unpacklo_epi64(b1, f1);
        d0 = _mm_unpackhi_epi64(b1, f1);
        e0 = _mm_unpacklo_epi64(c1, g1);
        f0 = _mm_unpackhi_epi64(c1, g1);
        g0 = _mm_unpacklo_epi64(d1, h1);
        h0 = _mm_unpackhi_epi64(d1, h1);

        _mm_storeu_si128((__m128i *) &out_b[0*size + ii], a0);
        _mm_storeu_si128((__m128i *) &out_b[1*size + ii], b0);
        _mm_storeu_si128((__m128i *) &out_b[2*size + ii], c0);
        _mm_storeu_si128((__m128i *) &out_b[3*size + ii], d0);
        _mm_storeu_si128((__m128i *) &out_b[4*size + ii], e0);
        _mm_storeu_si128((__m128i *) &out_b[5*size + ii], f0);
        _mm_storeu_si128((__m128i *) &out_b[6*size + ii], g0);
        _mm_storeu_si128((__m128i *) &out_b[7*size + ii], h0);
    }
    return bshuf_trans_byte_elem_remainder(in, out, size, 8,
            size - size % 16);
}


/* Transpose bytes within elements using best SSE algorithm available. */
static int64_t bshuf_trans_byte_elem_SSE_hier_with_buf(const void* in, void* out,
         const size_t size, const size_t elem_size, void* tmp_buf) {

    size_t nchunk_elem;
    int64_t count;

    if ((elem_size % 8) == 0) {
        nchunk_elem = elem_size / 8;
        TRANS_ELEM_TYPE(in, out, size, nchunk_elem, int64_t);
        count = bshuf_trans_byte_elem_SSE_64(out, tmp_buf,
                size * nchunk_elem);
        bshuf_trans_elem(tmp_buf, out, 8, nchunk_elem, size);
    } else if ((elem_size % 4) == 0) {
        nchunk_elem = elem_size / 4;
        TRANS_ELEM_TYPE(in, out, size, nchunk_elem, int32_t);
        count = bshuf_trans_byte_elem_SSE_32(out, tmp_buf,
                size * nchunk_elem);
        bshuf_trans_elem(tmp_buf, out, 4, nchunk_elem, size);
    } else {
        // Not used since scalar algorithm is faster.
        nchunk_elem = elem_size / 2;
        TRANS_ELEM_TYPE(in, out, size, nchunk_elem, int16_t);
        count = bshuf_trans_byte_elem_SSE_16(out, tmp_buf,
                size * nchunk_elem);
        bshuf_trans_elem(tmp_buf, out, 2, nchunk_elem, size);
    }
    return count;
}


static int64_t bshuf_trans_byte_elem_SSE_with_buf(const void* in, void* out,
         const size_t size, const size_t elem_size, void* tmp_buf) {

    // Trivial cases: power of 2 bytes.
    switch (elem_size) {
        case 1:
            return bshuf_copy(in, out, size, elem_size);
        case 2:
            return bshuf_trans_byte_elem_SSE_16(in, out, size);
        case 4:
            return bshuf_trans_byte_elem_SSE_32(in, out, size);
        case 8:
            return bshuf_trans_byte_elem_SSE_64(in, out, size);
    }

    // Worst case: odd number of bytes. Turns out that this is faster for
    // (odd * 2) byte elements as well (hence % 4).
    if (elem_size % 4) {
        return bshuf_trans_byte_elem_scal(in, out, size, elem_size);
    }

    // Multiple of power of 2: transpose hierarchically using caller scratch.
    return bshuf_trans_byte_elem_SSE_hier_with_buf(in, out, size, elem_size,
            tmp_buf);
}


int64_t bshuf_trans_byte_elem_SSE(const void* in, void* out, const size_t size,
         const size_t elem_size) {

    // Trivial cases: power of 2 bytes.
    switch (elem_size) {
        case 1:
            return bshuf_copy(in, out, size, elem_size);
        case 2:
            return bshuf_trans_byte_elem_SSE_16(in, out, size);
        case 4:
            return bshuf_trans_byte_elem_SSE_32(in, out, size);
        case 8:
            return bshuf_trans_byte_elem_SSE_64(in, out, size);
    }

    // Worst case: odd number of bytes. Turns out that this is faster for
    // (odd * 2) byte elements as well (hence % 4).
    if (elem_size % 4) {
        return bshuf_trans_byte_elem_scal(in, out, size, elem_size);
    }

    // Multiple of power of 2: transpose hierarchically.
    return bshuf_run_with_scratch(&bshuf_trans_byte_elem_SSE_hier_with_buf,
            in, out, size, elem_size);
}


/* Transpose bits within bytes. */
int64_t bshuf_trans_bit_byte_SSE(const void* in, void* out, const size_t size,
         const size_t elem_size) {

    size_t ii, kk;
    const char* in_b = (const char*) in;
    char* out_b = (char*) out;

    int64_t count;

    size_t nbyte = elem_size * size;

    CHECK_MULT_EIGHT(nbyte);

    __m128i xmm;
    int32_t bt;

    for (ii = 0; ii + 15 < nbyte; ii += 16) {
        xmm = _mm_loadu_si128((const __m128i *) (const void *) &in_b[ii]);
        for (kk = 0; kk < 8; kk++) {
            bt = _mm_movemask_epi8(xmm);
            xmm = _mm_slli_epi16(xmm, 1);
            uint16_t bt16 = (uint16_t) bt;
            memcpy(&out_b[((7 - kk) * nbyte + ii) / 8], &bt16, sizeof(bt16));
        }
    }
    count = bshuf_trans_bit_byte_remainder(in, out, size, elem_size,
            nbyte - nbyte % 16);
    return count;
}


/* Transpose bits within elements. */
int64_t bshuf_trans_bit_elem_SSE_with_buf(const void* in, void* out,
         const size_t size, const size_t elem_size, void* tmp_buf) {

    int64_t count;

    CHECK_MULT_EIGHT(size);
    if (size == 0) return 0;
    if (elem_size == 1) {
        return bshuf_trans_bit_byte_SSE(in, out, size, 1);
    }
    if (tmp_buf == NULL) return -1;
    count = bshuf_trans_byte_elem_SSE_with_buf(in, tmp_buf, size, elem_size, out);
    if (count < 0) return count;
    for (size_t ee = 0; ee < elem_size; ee++) {
        count = bshuf_trans_bit_byte_SSE(
                (const char*) tmp_buf + ee * size,
                (char*) out + ee * size, size, 1);
        if (count < 0) return count;
    }
    return (int64_t)(size * elem_size);
}


int64_t bshuf_trans_bit_elem_SSE(const void* in, void* out, const size_t size,
         const size_t elem_size) {

    CHECK_MULT_EIGHT(size);
    return bshuf_run_with_scratch(&bshuf_trans_bit_elem_SSE_with_buf,
            in, out, size, elem_size);
}


/* For data organized into a row for each bit (8 * elem_size rows), transpose
 * the bytes. */
int64_t bshuf_trans_byte_bitrow_SSE(const void* in, void* out, const size_t size,
         const size_t elem_size) {

    size_t ii, jj;
    const char* in_b = (const char*) in;
    char* out_b = (char*) out;

    CHECK_MULT_EIGHT(size);

    size_t nrows = 8 * elem_size;
    size_t nbyte_row = size / 8;

    __m128i a0, b0, c0, d0, e0, f0, g0, h0;
    __m128i a1, b1, c1, d1, e1, f1, g1, h1;

    for (ii = 0; ii + 7 < nrows; ii += 8) {
        for (jj = 0; jj + 15 < nbyte_row; jj += 16) {
            a0 = _mm_loadu_si128((__m128i *) &in_b[(ii + 0)*nbyte_row + jj]);
            b0 = _mm_loadu_si128((__m128i *) &in_b[(ii + 1)*nbyte_row + jj]);
            c0 = _mm_loadu_si128((__m128i *) &in_b[(ii + 2)*nbyte_row + jj]);
            d0 = _mm_loadu_si128((__m128i *) &in_b[(ii + 3)*nbyte_row + jj]);
            e0 = _mm_loadu_si128((__m128i *) &in_b[(ii + 4)*nbyte_row + jj]);
            f0 = _mm_loadu_si128((__m128i *) &in_b[(ii + 5)*nbyte_row + jj]);
            g0 = _mm_loadu_si128((__m128i *) &in_b[(ii + 6)*nbyte_row + jj]);
            h0 = _mm_loadu_si128((__m128i *) &in_b[(ii + 7)*nbyte_row + jj]);


            a1 = _mm_unpacklo_epi8(a0, b0);
            b1 = _mm_unpacklo_epi8(c0, d0);
            c1 = _mm_unpacklo_epi8(e0, f0);
            d1 = _mm_unpacklo_epi8(g0, h0);
            e1 = _mm_unpackhi_epi8(a0, b0);
            f1 = _mm_unpackhi_epi8(c0, d0);
            g1 = _mm_unpackhi_epi8(e0, f0);
            h1 = _mm_unpackhi_epi8(g0, h0);


            a0 = _mm_unpacklo_epi16(a1, b1);
            b0 = _mm_unpacklo_epi16(c1, d1);
            c0 = _mm_unpackhi_epi16(a1, b1);
            d0 = _mm_unpackhi_epi16(c1, d1);

            e0 = _mm_unpacklo_epi16(e1, f1);
            f0 = _mm_unpacklo_epi16(g1, h1);
            g0 = _mm_unpackhi_epi16(e1, f1);
            h0 = _mm_unpackhi_epi16(g1, h1);


            a1 = _mm_unpacklo_epi32(a0, b0);
            b1 = _mm_unpackhi_epi32(a0, b0);

            c1 = _mm_unpacklo_epi32(c0, d0);
            d1 = _mm_unpackhi_epi32(c0, d0);

            e1 = _mm_unpacklo_epi32(e0, f0);
            f1 = _mm_unpackhi_epi32(e0, f0);

            g1 = _mm_unpacklo_epi32(g0, h0);
            h1 = _mm_unpackhi_epi32(g0, h0);

            memcpy(&out_b[(jj + 0) * nrows + ii], &a1, 8);
            memcpy(&out_b[(jj + 2) * nrows + ii], &b1, 8);
            memcpy(&out_b[(jj + 4) * nrows + ii], &c1, 8);
            memcpy(&out_b[(jj + 6) * nrows + ii], &d1, 8);
            memcpy(&out_b[(jj + 8) * nrows + ii], &e1, 8);
            memcpy(&out_b[(jj + 10) * nrows + ii], &f1, 8);
            memcpy(&out_b[(jj + 12) * nrows + ii], &g1, 8);
            memcpy(&out_b[(jj + 14) * nrows + ii], &h1, 8);

            memcpy(&out_b[(jj + 1) * nrows + ii], (const char *)&a1 + 8, 8);
            memcpy(&out_b[(jj + 3) * nrows + ii], (const char *)&b1 + 8, 8);
            memcpy(&out_b[(jj + 5) * nrows + ii], (const char *)&c1 + 8, 8);
            memcpy(&out_b[(jj + 7) * nrows + ii], (const char *)&d1 + 8, 8);
            memcpy(&out_b[(jj + 9) * nrows + ii], (const char *)&e1 + 8, 8);
            memcpy(&out_b[(jj + 11) * nrows + ii], (const char *)&f1 + 8, 8);
            memcpy(&out_b[(jj + 13) * nrows + ii], (const char *)&g1 + 8, 8);
            memcpy(&out_b[(jj + 15) * nrows + ii], (const char *)&h1 + 8, 8);
        }
        for (jj = nbyte_row - nbyte_row % 16; jj < nbyte_row; jj ++) {
            out_b[jj * nrows + ii + 0] = in_b[(ii + 0)*nbyte_row + jj];
            out_b[jj * nrows + ii + 1] = in_b[(ii + 1)*nbyte_row + jj];
            out_b[jj * nrows + ii + 2] = in_b[(ii + 2)*nbyte_row + jj];
            out_b[jj * nrows + ii + 3] = in_b[(ii + 3)*nbyte_row + jj];
            out_b[jj * nrows + ii + 4] = in_b[(ii + 4)*nbyte_row + jj];
            out_b[jj * nrows + ii + 5] = in_b[(ii + 5)*nbyte_row + jj];
            out_b[jj * nrows + ii + 6] = in_b[(ii + 6)*nbyte_row + jj];
            out_b[jj * nrows + ii + 7] = in_b[(ii + 7)*nbyte_row + jj];
        }
    }
    return size * elem_size;
}


/* Shuffle bits within the bytes of eight element blocks. */
int64_t bshuf_shuffle_bit_eightelem_SSE(const void* in, void* out, const size_t size,
         const size_t elem_size) {

    CHECK_MULT_EIGHT(size);

    // With a bit of care, this could be written such that such that it is
    // in_buf = out_buf safe.
    const char* in_b = (const char*) in;
    char* out_b = (char*) out;

    size_t ii, jj, kk;
    size_t nbyte = elem_size * size;

    __m128i xmm;
    int32_t bt;

    if (elem_size % 2) {
        return bshuf_shuffle_bit_eightelem_scal(in, out, size, elem_size);
    } else {
        for (ii = 0; ii + 8 * elem_size - 1 < nbyte;
                ii += 8 * elem_size) {
            for (jj = 0; jj + 15 < 8 * elem_size; jj += 16) {
                xmm = _mm_loadu_si128((__m128i *) &in_b[ii + jj]);
                for (kk = 0; kk < 8; kk++) {
                    bt = _mm_movemask_epi8(xmm);
                    xmm = _mm_slli_epi16(xmm, 1);
                    size_t ind = (ii + jj / 8 + (7 - kk) * elem_size);
                    uint16_t bt16 = (uint16_t) bt;
                    memcpy(&out_b[ind], &bt16, sizeof(bt16));
                }
            }
        }
    }
    return size * elem_size;
}


/* Untranspose bits within elements with user-provided buffer. */
int64_t bshuf_untrans_bit_elem_SSE_with_buf(const void* in, void* out, const size_t size,
         const size_t elem_size, void* tmp_buf) {

    int64_t count;

    CHECK_MULT_EIGHT(size);
    if (tmp_buf == NULL) return -1;

    count = bshuf_trans_byte_bitrow_SSE(in, tmp_buf, size, elem_size);
    if (count < 0) return count;
    count = bshuf_shuffle_bit_eightelem_SSE(tmp_buf, out, size, elem_size);

    return count;
}


/* Untranspose bits within elements. */
int64_t bshuf_untrans_bit_elem_SSE(const void* in, void* out, const size_t size,
         const size_t elem_size) {

    return bshuf_untrans_with_stack_or_heap(&bshuf_untrans_bit_elem_SSE_with_buf,
            in, out, size, elem_size);
}

#else // #ifdef USESSE2


int64_t bshuf_untrans_bit_elem_SSE_with_buf(const void* in, void* out, const size_t size,
         const size_t elem_size, void* tmp_buf) {
    (void)in;
    (void)out;
    (void)size;
    (void)elem_size;
    (void)tmp_buf;
    return -11;
}


int64_t bshuf_untrans_bit_elem_SSE(const void* in, void* out, const size_t size,
         const size_t elem_size) {
    return -11;
}


int64_t bshuf_trans_bit_elem_SSE_with_buf(const void* in, void* out,
         const size_t size, const size_t elem_size, void* tmp_buf) {
    (void)in; (void)out; (void)size; (void)elem_size; (void)tmp_buf;
    return -11;
}


int64_t bshuf_trans_bit_elem_SSE(const void* in, void* out, const size_t size,
         const size_t elem_size) {
    return -11;
}


int64_t bshuf_trans_byte_bitrow_SSE(const void* in, void* out, const size_t size,
         const size_t elem_size) {
    return -11;
}


int64_t bshuf_trans_bit_byte_SSE(const void* in, void* out, const size_t size,
         const size_t elem_size) {
    return -11;
}


int64_t bshuf_trans_byte_elem_SSE(const void* in, void* out, const size_t size,
         const size_t elem_size) {
    return -11;
}


int64_t bshuf_trans_byte_elem_SSE_64(const void* in, void* out, const size_t size) {
    return -11;
}


int64_t bshuf_trans_byte_elem_SSE_32(const void* in, void* out, const size_t size) {
    return -11;
}


int64_t bshuf_trans_byte_elem_SSE_16(const void* in, void* out, const size_t size) {
    return -11;
}


int64_t bshuf_shuffle_bit_eightelem_SSE(const void* in, void* out, const size_t size,
         const size_t elem_size) {
    return -11;
}


#endif // #ifdef USESSE2


/* ---- Code that requires AVX2. Intel Haswell (2013) and later. ---- */

/* ---- Worker code that uses AVX2 ----
 *
 * The following code makes use of the AVX2 instruction set and specialized
 * 32 byte registers. The AVX2 instructions are present on newer x86
 * processors. The first Intel processor microarchitecture supporting AVX2 was
 * Haswell (2013).
 *
 */

#ifdef USEAVX2
/* Transpose bits within bytes. */
int64_t bshuf_trans_bit_byte_AVX(const void* in, void* out, const size_t size,
         const size_t elem_size) {

    size_t ii, kk;
    const char* in_b = (const char*) in;
    char* out_b = (char*) out;

    size_t nbyte = elem_size * size;

    int64_t count;

    __m256i ymm;
    int32_t bt;

    for (ii = 0; ii + 31 < nbyte; ii += 32) {
        ymm = _mm256_loadu_si256((const __m256i *) (const void *) &in_b[ii]);
        for (kk = 0; kk < 8; kk++) {
            bt = _mm256_movemask_epi8(ymm);
            ymm = _mm256_slli_epi16(ymm, 1);
            memcpy(&out_b[((7 - kk) * nbyte + ii) / 8], &bt, sizeof(bt));
        }
    }
    count = bshuf_trans_bit_byte_remainder(in, out, size, elem_size,
            nbyte - nbyte % 32);
    return count;
}


/* Transpose bits within elements. */
int64_t bshuf_trans_bit_elem_AVX_with_buf(const void* in, void* out,
         const size_t size, const size_t elem_size, void* tmp_buf) {

    int64_t count;

    CHECK_MULT_EIGHT(size);
    if (size == 0) return 0;
    if (elem_size == 1) {
        return bshuf_trans_bit_byte_AVX(in, out, size, 1);
    }
    if (tmp_buf == NULL) return -1;
    count = bshuf_trans_byte_elem_SSE_with_buf(in, tmp_buf, size, elem_size, out);
    if (count < 0) return count;
    for (size_t ee = 0; ee < elem_size; ee++) {
        count = bshuf_trans_bit_byte_AVX(
                (const char*) tmp_buf + ee * size,
                (char*) out + ee * size, size, 1);
        if (count < 0) return count;
    }
    return (int64_t)(size * elem_size);
}


int64_t bshuf_trans_bit_elem_AVX(const void* in, void* out, const size_t size,
         const size_t elem_size) {

    CHECK_MULT_EIGHT(size);
    return bshuf_run_with_scratch(&bshuf_trans_bit_elem_AVX_with_buf,
            in, out, size, elem_size);
}


/* For data organized into a row for each bit (8 * elem_size rows), transpose
 * the bytes. */
int64_t bshuf_trans_byte_bitrow_AVX(const void* in, void* out, const size_t size,
         const size_t elem_size) {

    size_t hh, ii, jj, kk, mm;
    const char* in_b = (const char*) in;
    char* out_b = (char*) out;

    CHECK_MULT_EIGHT(size);

    size_t nrows = 8 * elem_size;
    size_t nbyte_row = size / 8;

    if (elem_size % 4) return bshuf_trans_byte_bitrow_SSE(in, out, size,
            elem_size);

    __m256i ymm_0[8];
    __m256i ymm_1[8];
    __m256i ymm_storeage[8][4];

    for (jj = 0; jj + 31 < nbyte_row; jj += 32) {
        for (ii = 0; ii + 3 < elem_size; ii += 4) {
            for (hh = 0; hh < 4; hh ++) {

                for (kk = 0; kk < 8; kk ++){
                    ymm_0[kk] = _mm256_loadu_si256((__m256i *) &in_b[
                            (ii * 8 + hh * 8 + kk) * nbyte_row + jj]);
                }

                for (kk = 0; kk < 4; kk ++){
                    ymm_1[kk] = _mm256_unpacklo_epi8(ymm_0[kk * 2],
                            ymm_0[kk * 2 + 1]);
                    ymm_1[kk + 4] = _mm256_unpackhi_epi8(ymm_0[kk * 2],
                            ymm_0[kk * 2 + 1]);
                }

                for (kk = 0; kk < 2; kk ++){
                    for (mm = 0; mm < 2; mm ++){
                        ymm_0[kk * 4 + mm] = _mm256_unpacklo_epi16(
                                ymm_1[kk * 4 + mm * 2],
                                ymm_1[kk * 4 + mm * 2 + 1]);
                        ymm_0[kk * 4 + mm + 2] = _mm256_unpackhi_epi16(
                                ymm_1[kk * 4 + mm * 2],
                                ymm_1[kk * 4 + mm * 2 + 1]);
                    }
                }

                for (kk = 0; kk < 4; kk ++){
                    ymm_1[kk * 2] = _mm256_unpacklo_epi32(ymm_0[kk * 2],
                            ymm_0[kk * 2 + 1]);
                    ymm_1[kk * 2 + 1] = _mm256_unpackhi_epi32(ymm_0[kk * 2],
                            ymm_0[kk * 2 + 1]);
                }

                for (kk = 0; kk < 8; kk ++){
                    ymm_storeage[kk][hh] = ymm_1[kk];
                }
            }

            for (mm = 0; mm < 8; mm ++) {

                for (kk = 0; kk < 4; kk ++){
                    ymm_0[kk] = ymm_storeage[mm][kk];
                }

                ymm_1[0] = _mm256_unpacklo_epi64(ymm_0[0], ymm_0[1]);
                ymm_1[1] = _mm256_unpacklo_epi64(ymm_0[2], ymm_0[3]);
                ymm_1[2] = _mm256_unpackhi_epi64(ymm_0[0], ymm_0[1]);
                ymm_1[3] = _mm256_unpackhi_epi64(ymm_0[2], ymm_0[3]);

                ymm_0[0] = _mm256_permute2x128_si256(ymm_1[0], ymm_1[1], 32);
                ymm_0[1] = _mm256_permute2x128_si256(ymm_1[2], ymm_1[3], 32);
                ymm_0[2] = _mm256_permute2x128_si256(ymm_1[0], ymm_1[1], 49);
                ymm_0[3] = _mm256_permute2x128_si256(ymm_1[2], ymm_1[3], 49);

                _mm256_storeu_si256((__m256i *) &out_b[
                        (jj + mm * 2 + 0 * 16) * nrows + ii * 8], ymm_0[0]);
                _mm256_storeu_si256((__m256i *) &out_b[
                        (jj + mm * 2 + 0 * 16 + 1) * nrows + ii * 8], ymm_0[1]);
                _mm256_storeu_si256((__m256i *) &out_b[
                        (jj + mm * 2 + 1 * 16) * nrows + ii * 8], ymm_0[2]);
                _mm256_storeu_si256((__m256i *) &out_b[
                        (jj + mm * 2 + 1 * 16 + 1) * nrows + ii * 8], ymm_0[3]);
            }
        }
    }
    for (ii = 0; ii < nrows; ii ++ ) {
        for (jj = nbyte_row - nbyte_row % 32; jj < nbyte_row; jj ++) {
            out_b[jj * nrows + ii] = in_b[ii * nbyte_row + jj];
        }
    }
    return size * elem_size;
}


/* Shuffle bits within the bytes of eight element blocks. */
int64_t bshuf_shuffle_bit_eightelem_AVX(const void* in, void* out, const size_t size,
         const size_t elem_size) {

    CHECK_MULT_EIGHT(size);

    // With a bit of care, this could be written such that such that it is
    // in_buf = out_buf safe.
    const char* in_b = (const char*) in;
    char* out_b = (char*) out;

    size_t ii, jj, kk;
    size_t nbyte = elem_size * size;

    __m256i ymm;
    int32_t bt;

    if (elem_size % 4) {
        return bshuf_shuffle_bit_eightelem_SSE(in, out, size, elem_size);
    } else {
        for (jj = 0; jj + 31 < 8 * elem_size; jj += 32) {
            for (ii = 0; ii + 8 * elem_size - 1 < nbyte;
                    ii += 8 * elem_size) {
                ymm = _mm256_loadu_si256((__m256i *) &in_b[ii + jj]);
                for (kk = 0; kk < 8; kk++) {
                    bt = _mm256_movemask_epi8(ymm);
                    ymm = _mm256_slli_epi16(ymm, 1);
                    size_t ind = (ii + jj / 8 + (7 - kk) * elem_size);
                    memcpy(&out_b[ind], &bt, sizeof(bt));
                }
            }
        }
    }
    return size * elem_size;
}


/* Untranspose bits within elements with user-provided buffer. */
int64_t bshuf_untrans_bit_elem_AVX_with_buf(const void* in, void* out, const size_t size,
         const size_t elem_size, void* tmp_buf) {

    int64_t count;

    CHECK_MULT_EIGHT(size);
    if (tmp_buf == NULL) return -1;

    count = bshuf_trans_byte_bitrow_AVX(in, tmp_buf, size, elem_size);
    if (count < 0) return count;
    count = bshuf_shuffle_bit_eightelem_AVX(tmp_buf, out, size, elem_size);

    return count;
}


/* Untranspose bits within elements. */
int64_t bshuf_untrans_bit_elem_AVX(const void* in, void* out, const size_t size,
         const size_t elem_size) {

    return bshuf_untrans_with_stack_or_heap(&bshuf_untrans_bit_elem_AVX_with_buf,
            in, out, size, elem_size);
}


#else // #ifdef USEAVX2

int64_t bshuf_trans_bit_byte_AVX(const void* in, void* out, const size_t size,
         const size_t elem_size) {
    return -12;
}


int64_t bshuf_trans_bit_elem_AVX_with_buf(const void* in, void* out,
         const size_t size, const size_t elem_size, void* tmp_buf) {
    (void)in; (void)out; (void)size; (void)elem_size; (void)tmp_buf;
    return -12;
}


int64_t bshuf_trans_bit_elem_AVX(const void* in, void* out, const size_t size,
         const size_t elem_size) {
    return -12;
}


int64_t bshuf_trans_byte_bitrow_AVX(const void* in, void* out, const size_t size,
         const size_t elem_size) {
    return -12;
}


int64_t bshuf_shuffle_bit_eightelem_AVX(const void* in, void* out, const size_t size,
         const size_t elem_size) {
    return -12;
}


int64_t bshuf_untrans_bit_elem_AVX_with_buf(const void* in, void* out, const size_t size,
         const size_t elem_size, void* tmp_buf) {
    (void)in;
    (void)out;
    (void)size;
    (void)elem_size;
    (void)tmp_buf;
    return -12;
}


int64_t bshuf_untrans_bit_elem_AVX(const void* in, void* out, const size_t size,
         const size_t elem_size) {
    return -12;
}

#endif // #ifdef USEAVX2

#ifdef USEAVX512

/* Transpose bits within bytes. */
int64_t bshuf_trans_bit_byte_AVX512(const void* in, void* out, const size_t size,
         const size_t elem_size) {

    size_t ii, kk;
    const char* in_b = (const char*) in;
    char* out_b = (char*) out;
    size_t nbyte = elem_size * size;
    int64_t count;

    __m512i zmm;
    __mmask64 bt;
    if (nbyte >= 64) {
        const __m512i mask = _mm512_set1_epi8(0);

        for (ii = 0; ii + 63 < nbyte; ii += 64) {
            zmm = _mm512_loadu_si512((const __m512i *) (const void *) &in_b[ii]);
            for (kk = 0; kk < 8; kk++) {
                bt = _mm512_cmp_epi8_mask(zmm, mask, 1);
                zmm = _mm512_slli_epi16(zmm, 1);
                int64_t bt64 = (int64_t) bt;
                memcpy(&out_b[((7 - kk) * nbyte + ii) / 8], &bt64, sizeof(bt64));
            }
        }
    }

    __m256i ymm;
    int32_t bt32;
    size_t start = nbyte - nbyte % 64;
    for (ii = start; ii + 31 < nbyte; ii += 32) {
        ymm = _mm256_loadu_si256((const __m256i *) (const void *) &in_b[ii]);
        for (kk = 0; kk < 8; kk++) {
            bt32 = _mm256_movemask_epi8(ymm);
            ymm = _mm256_slli_epi16(ymm, 1);
            memcpy(&out_b[((7 - kk) * nbyte + ii) / 8], &bt32, sizeof(bt32));
        }
    }


    count = bshuf_trans_bit_byte_remainder(in, out, size, elem_size,
            nbyte - nbyte % 64 % 32);

    return count;
}


/* Transpose bits within elements. */
int64_t bshuf_trans_bit_elem_AVX512_with_buf(const void* in, void* out,
         const size_t size, const size_t elem_size, void* tmp_buf) {

    int64_t count;

    CHECK_MULT_EIGHT(size);
    if (size == 0) return 0;
    if (elem_size == 1) {
        return bshuf_trans_bit_byte_AVX512(in, out, size, 1);
    }
    if (tmp_buf == NULL) return -1;
    count = bshuf_trans_byte_elem_SSE_with_buf(in, tmp_buf, size, elem_size, out);
    if (count < 0) return count;
    for (size_t ee = 0; ee < elem_size; ee++) {
        count = bshuf_trans_bit_byte_AVX512(
                (const char*) tmp_buf + ee * size,
                (char*) out + ee * size, size, 1);
        if (count < 0) return count;
    }
    return (int64_t)(size * elem_size);
}


int64_t bshuf_trans_bit_elem_AVX512(const void* in, void* out, const size_t size,
         const size_t elem_size) {

    CHECK_MULT_EIGHT(size);
    return bshuf_run_with_scratch(&bshuf_trans_bit_elem_AVX512_with_buf,
            in, out, size, elem_size);
}

/* Shuffle bits within the bytes of eight element blocks. */
int64_t bshuf_shuffle_bit_eightelem_AVX512(const void* in, void* out, const size_t size,
         const size_t elem_size) {

    CHECK_MULT_EIGHT(size);

    // With a bit of care, this could be written such that such that it is
    // in_buf = out_buf safe.
    const char* in_b = (const char*) in;
    char* out_b = (char*) out;

    size_t ii, jj, kk;
    size_t nbyte = elem_size * size;

    __m512i zmm;
    __mmask64 bt;

    if (elem_size % 8) {
        return bshuf_shuffle_bit_eightelem_AVX(in, out, size, elem_size);
    } else {
        const __m512i mask = _mm512_set1_epi8(0);
        for (jj = 0; jj + 63 < 8 * elem_size; jj += 64) {
            for (ii = 0; ii + 8 * elem_size - 1 < nbyte;
                    ii += 8 * elem_size) {
                zmm = _mm512_loadu_si512((__m512i *) &in_b[ii + jj]);
                for (kk = 0; kk < 8; kk++) {
                    bt = _mm512_cmp_epi8_mask(zmm, mask, 1);
                    zmm = _mm512_slli_epi16(zmm, 1);
                    size_t ind = (ii + jj / 8 + (7 - kk) * elem_size);
                    int64_t bt64 = (int64_t) bt;
                    memcpy(&out_b[ind], &bt64, sizeof(bt64));
                }
            }
        }

    }
    return size * elem_size;
}

/* Untranspose bits within elements with user-provided buffer. */
int64_t bshuf_untrans_bit_elem_AVX512_with_buf(const void* in, void* out, const size_t size,
         const size_t elem_size, void* tmp_buf) {

    int64_t count;

    CHECK_MULT_EIGHT(size);
    if (tmp_buf == NULL) return -1;

    count = bshuf_trans_byte_bitrow_AVX(in, tmp_buf, size, elem_size);
    if (count < 0) return count;
    count = bshuf_shuffle_bit_eightelem_AVX512(tmp_buf, out, size, elem_size);

    return count;
}


/* Untranspose bits within elements. */
int64_t bshuf_untrans_bit_elem_AVX512(const void* in, void* out, const size_t size,
         const size_t elem_size) {

    return bshuf_untrans_with_stack_or_heap(&bshuf_untrans_bit_elem_AVX512_with_buf,
            in, out, size, elem_size);
}

#else // #ifdef USEAVX512

int64_t bshuf_trans_bit_byte_AVX512(const void* in, void* out, const size_t size,
         const size_t elem_size) {

    return -14;
}

int64_t bshuf_trans_bit_elem_AVX512_with_buf(const void* in, void* out,
         const size_t size, const size_t elem_size, void* tmp_buf) {
    (void)in; (void)out; (void)size; (void)elem_size; (void)tmp_buf;
    return -14;
}

int64_t bshuf_trans_bit_elem_AVX512(const void* in, void* out, const size_t size,
         const size_t elem_size) {
    return -14;

}

int64_t bshuf_shuffle_bit_eightelem_AVX512(const void* in, void* out, const size_t size,
         const size_t elem_size) {
    return -14;
}

int64_t bshuf_untrans_bit_elem_AVX512_with_buf(const void* in, void* out, const size_t size,
         const size_t elem_size, void* tmp_buf) {
    (void)in;
    (void)out;
    (void)size;
    (void)elem_size;
    (void)tmp_buf;
    return -14;
}

int64_t bshuf_untrans_bit_elem_AVX512(const void* in, void* out, const size_t size,
         const size_t elem_size) {
    return -14;
}

#endif

/* ---- Drivers selecting best instruction set at compile time. ---- */

int64_t bshuf_trans_bit_elem_with_buf(const void* in, void* out,
        const size_t size, const size_t elem_size, void* tmp_buf) {

    int64_t count;
#ifdef USEAVX512
    count = bshuf_trans_bit_elem_AVX512_with_buf(in, out, size, elem_size,
            tmp_buf);
#elif defined USEAVX2
    count = bshuf_trans_bit_elem_AVX_with_buf(in, out, size, elem_size,
            tmp_buf);
#elif defined(USESSE2)
    count = bshuf_trans_bit_elem_SSE_with_buf(in, out, size, elem_size,
            tmp_buf);
#elif defined(USEARMNEON)
    count = bshuf_trans_bit_elem_NEON_with_buf(in, out, size, elem_size,
            tmp_buf);
#else
    count = bshuf_trans_bit_elem_scal_with_buf(in, out, size, elem_size,
            tmp_buf);
#endif
    return count;
}


int64_t bshuf_trans_bit_elem(const void* in, void* out, const size_t size,
        const size_t elem_size) {

    CHECK_MULT_EIGHT(size);
    return bshuf_run_with_scratch(&bshuf_trans_bit_elem_with_buf,
            in, out, size, elem_size);
}


int64_t bshuf_untrans_bit_elem_with_buf(const void* in, void* out, const size_t size,
        const size_t elem_size, void* tmp_buf) {

    int64_t count;
#ifdef USEAVX512
    count = bshuf_untrans_bit_elem_AVX512_with_buf(in, out, size, elem_size, tmp_buf);
#elif defined USEAVX2
    count = bshuf_untrans_bit_elem_AVX_with_buf(in, out, size, elem_size, tmp_buf);
#elif defined(USESSE2)
    count = bshuf_untrans_bit_elem_SSE_with_buf(in, out, size, elem_size, tmp_buf);
#elif defined(USEARMNEON)
    count = bshuf_untrans_bit_elem_NEON_with_buf(in, out, size, elem_size, tmp_buf);
#else
    count = bshuf_untrans_bit_elem_scal_with_buf(in, out, size, elem_size, tmp_buf);
#endif
    return count;
}


int64_t bshuf_untrans_bit_elem(const void* in, void* out, const size_t size,
        const size_t elem_size) {

    return bshuf_untrans_with_stack_or_heap(&bshuf_untrans_bit_elem_with_buf,
            in, out, size, elem_size);
}


/* ---- Wrappers for implementing blocking ---- */

/* Wrap a function for processing a single block to process an entire buffer in
 * parallel. */
int64_t bshuf_blocked_wrap_fun(bshufBlockFunDef fun, const void* in, void* out,
        const size_t size, const size_t elem_size, size_t block_size, const int option) {

    omp_size_t ii = 0;
    int64_t err = 0;
    int64_t count, cum_count=0;
    size_t last_block_size;
    size_t leftover_bytes;
    size_t this_iter;
    char *last_in;
    char *last_out;


    if (block_size == 0) {
        block_size = bshuf_default_block_size(elem_size);
    }
    if (block_size % BSHUF_BLOCKED_MULT) return -81;

    ioc_chain C;
    ioc_init(&C, in, out);

#if defined(_OPENMP)
    #pragma omp parallel for schedule(dynamic, 1) \
            private(count) reduction(+ : cum_count)
#endif
    for (ii = 0; ii < (omp_size_t)( size / block_size ); ii ++) {
        count = fun(&C, block_size, elem_size, option);
        if (count < 0) {
#if defined(_OPENMP)
            #pragma omp critical(bshuf_blocked_err)
#endif
            err = count;
        }
        cum_count += count;
    }

    last_block_size = size % block_size;
    last_block_size = last_block_size - last_block_size % BSHUF_BLOCKED_MULT;
    if (last_block_size) {
        count = fun(&C, last_block_size, elem_size, option);
        if (count < 0) err = count;
        cum_count += count;
    }

    if (err < 0) {
        ioc_destroy(&C);
        return err;
    }

    leftover_bytes = size % BSHUF_BLOCKED_MULT * elem_size;
    //this_iter;
    last_in = (char *) ioc_get_in(&C, &this_iter);
    ioc_set_next_in(&C, &this_iter, (void *) (last_in + leftover_bytes));
    last_out = (char *) ioc_get_out(&C, &this_iter);
    ioc_set_next_out(&C, &this_iter, (void *) (last_out + leftover_bytes));

    memcpy(last_out, last_in, leftover_bytes);

    ioc_destroy(&C);

    return cum_count + leftover_bytes;
}


/* Wrap a function for processing a single block with a reusable per-thread
 * context to process an entire buffer in parallel. */
int64_t bshuf_blocked_wrap_fun_ctx(bshufBlockCtxFunDef fun,
        bshufCtxCreateFunDef create_ctx, bshufCtxDestroyFunDef destroy_ctx,
        const void* in, void* out, const size_t size, const size_t elem_size,
        size_t block_size, const int option) {

    omp_size_t ii = 0;
    int64_t err = 0;
    int64_t cum_count = 0;
    size_t nblocks;
    size_t last_block_size;
    size_t leftover_bytes;
    size_t this_iter;

    if (block_size == 0) {
        block_size = bshuf_default_block_size(elem_size);
    }
    if (block_size % BSHUF_BLOCKED_MULT) return -81;

    ioc_chain C;
    ioc_init(&C, in, out);

    nblocks = size / block_size;
    last_block_size = size % block_size;
    last_block_size = last_block_size - last_block_size % BSHUF_BLOCKED_MULT;

    if (nblocks > 0) {
#if defined(_OPENMP)
        #pragma omp parallel reduction(+ : cum_count)
#endif
        {
            void *ctx = NULL;
            int ctx_initialized = 0;
            int64_t local_err = 0;

#if defined(_OPENMP)
            #pragma omp for schedule(dynamic, 1)
#endif
            for (ii = 0; ii < (omp_size_t)nblocks; ii++) {
                if (local_err < 0) continue;
                if (create_ctx != NULL && !ctx_initialized) {
                    ctx = create_ctx();
                    ctx_initialized = 1;
                    if (ctx == NULL) {
                        local_err = -1;
                        continue;
                    }
                }
                int64_t count = fun(&C, block_size, elem_size, option, ctx);
                if (count < 0) {
                    local_err = count;
                } else {
                    cum_count += count;
                }
            }

            if (local_err < 0) {
#if defined(_OPENMP)
                #pragma omp critical
#endif
                {
                    err = local_err;
                }
            }

#if defined(_OPENMP)
            #pragma omp barrier
            #pragma omp single
#endif
            {
                if (err == 0 && last_block_size > 0) {
                    if (create_ctx != NULL && !ctx_initialized) {
                        ctx = create_ctx();
                        ctx_initialized = 1;
                        if (ctx == NULL) {
                            err = -1;
                        }
                    }
                    if (err == 0) {
                        int64_t count = fun(&C, last_block_size, elem_size, option, ctx);
                        if (count < 0) {
                            err = count;
                        } else {
                            cum_count += count;
                        }
                    }
                }
            }

            if (destroy_ctx != NULL && ctx != NULL) {
                destroy_ctx(ctx);
            }
        }
    } else if (last_block_size > 0) {
        void *ctx = (create_ctx != NULL) ? create_ctx() : NULL;
        if (create_ctx != NULL && ctx == NULL) {
            err = -1;
        } else {
            int64_t count = fun(&C, last_block_size, elem_size, option, ctx);
            if (count < 0) {
                err = count;
            } else {
                cum_count += count;
            }
        }
        if (destroy_ctx != NULL && ctx != NULL) {
            destroy_ctx(ctx);
        }
    }

    if (err < 0) {
        ioc_destroy(&C);
        return err;
    }

    leftover_bytes = (size % BSHUF_BLOCKED_MULT) * elem_size;
    if (leftover_bytes > 0) {
        const char *last_in = (const char *)ioc_get_in(&C, &this_iter);
        ioc_set_next_in(&C, &this_iter, (void *)(uintptr_t)(last_in + leftover_bytes));
        char *last_out = (char *)ioc_get_out(&C, &this_iter);
        ioc_set_next_out(&C, &this_iter, (void *)(last_out + leftover_bytes));
        memcpy(last_out, last_in, leftover_bytes);
    }

    ioc_destroy(&C);

    return cum_count + (int64_t)leftover_bytes;
}


/* Bitshuffle a single block. */
int64_t bshuf_bitshuffle_block(ioc_chain *C_ptr,
        const size_t size, const size_t elem_size, const int option) {

    size_t this_iter;
    const void *in;
    void *out;
    int64_t count;



    in = ioc_get_in(C_ptr, &this_iter);
    ioc_set_next_in(C_ptr, &this_iter,
            (void*) ((char*) in + size * elem_size));
    out = ioc_get_out(C_ptr, &this_iter);
    ioc_set_next_out(C_ptr, &this_iter,
            (void *) ((char *) out + size * elem_size));

    count = bshuf_trans_bit_elem(in, out, size, elem_size);
    return count;
}


/* Bitunshuffle a single block. */
int64_t bshuf_bitunshuffle_block(ioc_chain* C_ptr,
        const size_t size, const size_t elem_size, const int option) {


    size_t this_iter;
    const void *in;
    void *out;
    int64_t count;




    in = ioc_get_in(C_ptr, &this_iter);
    ioc_set_next_in(C_ptr, &this_iter,
            (void*) ((char*) in + size * elem_size));
    out = ioc_get_out(C_ptr, &this_iter);
    ioc_set_next_out(C_ptr, &this_iter,
            (void *) ((char *) out + size * elem_size));

    count = bshuf_untrans_bit_elem(in, out, size, elem_size);
    return count;
}


/* Write a 64 bit unsigned integer to a buffer in big endian order. */
void bshuf_write_uint64_BE(void* buf, uint64_t num) {
    int ii;
    uint8_t* b = (uint8_t*) buf;
    uint64_t pow28 = 1 << 8;
    for (ii = 7; ii >= 0; ii--) {
        b[ii] = num % pow28;
        num = num / pow28;
    }
}


/* Read a 64 bit unsigned integer from a buffer big endian order. */
uint64_t bshuf_read_uint64_BE(void* buf) {
    int ii;
    uint8_t* b = (uint8_t*) buf;
    uint64_t num = 0, pow28 = 1 << 8, cp = 1;
    for (ii = 7; ii >= 0; ii--) {
        num += b[ii] * cp;
        cp *= pow28;
    }
    return num;
}


/* Write a 32 bit unsigned integer to a buffer in big endian order. */
void bshuf_write_uint32_BE(void* buf, uint32_t num) {
    int ii;
    uint8_t* b = (uint8_t*) buf;
    uint32_t pow28 = 1 << 8;
    for (ii = 3; ii >= 0; ii--) {
        b[ii] = num % pow28;
        num = num / pow28;
    }
}


/* Read a 32 bit unsigned integer from a buffer big endian order. */
uint32_t bshuf_read_uint32_BE(const void* buf) {
    int ii;
    uint8_t* b = (uint8_t*) buf;
    uint32_t num = 0, pow28 = 1 << 8, cp = 1;
    for (ii = 3; ii >= 0; ii--) {
        num += b[ii] * cp;
        cp *= pow28;
    }
    return num;
}


/* ---- Public functions ----
 *
 * See header file for description and usage.
 *
 */

size_t bshuf_default_block_size(const size_t elem_size) {
    // This function needs to be absolutely stable between versions.
    // Otherwise encoded data will not be decodable.

    size_t block_size = BSHUF_TARGET_BLOCK_SIZE_B / elem_size;
    // Ensure it is a required multiple.
    block_size = (block_size / BSHUF_BLOCKED_MULT) * BSHUF_BLOCKED_MULT;
    return MAX(block_size, BSHUF_MIN_RECOMMEND_BLOCK);
}


int64_t bshuf_bitshuffle(const void* in, void* out, const size_t size,
        const size_t elem_size, size_t block_size) {

    return bshuf_blocked_wrap_fun(&bshuf_bitshuffle_block, in, out, size,
            elem_size, block_size, 0/*option*/);
}


int64_t bshuf_bitunshuffle(const void* in, void* out, const size_t size,
        const size_t elem_size, size_t block_size) {

    return bshuf_blocked_wrap_fun(&bshuf_bitunshuffle_block, in, out, size,
            elem_size, block_size, 0/*option*/);
}


#undef TRANS_BIT_8X8
#undef TRANS_ELEM_TYPE
#undef MAX
#undef CHECK_MULT_EIGHT
#undef CHECK_ERR_FREE

#undef USESSE2
#undef USEAVX2
#undef BSHUF_NEON_LE
