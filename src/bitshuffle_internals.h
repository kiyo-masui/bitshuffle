/*
 * Bitshuffle - Filter for improving compression of typed binary data.
 *
 * This file is part of Bitshuffle
 * Author: Kiyoshi Masui <kiyo@physics.ubc.ca>
 * Website: https://www.github.com/kiyo-masui/bitshuffle
 * Created: 2014
 *
 * See LICENSE file for details about copyright and rights to use.
 */


#ifndef BITSHUFFLE_INTERNALS_H
#define BITSHUFFLE_INTERNALS_H

// We assume GNU g++ defining `__cplusplus` has stdint.h
#if (defined (__STDC_VERSION__) && __STDC_VERSION__ >= 199900L) || defined(__cplusplus)
#include <stdint.h>
#else
  typedef unsigned char       uint8_t;
  typedef unsigned short      uint16_t;
  typedef unsigned int        uint32_t;
  typedef   signed int        int32_t;
  typedef unsigned long long  uint64_t;
  typedef long long           int64_t;
#endif

#include <stdlib.h>
#include "iochain.h"


// Constants.
#ifndef BSHUF_MIN_RECOMMEND_BLOCK
#define BSHUF_MIN_RECOMMEND_BLOCK 128
#define BSHUF_BLOCKED_MULT 8    // Block sizes must be multiple of this.
#define BSHUF_TARGET_BLOCK_SIZE_B 8192
#endif

/* Little-endian AArch64 NEON fast-path guard shared by core and block wrappers. */
#if (defined(__ARM_NEON__) || defined(__ARM_NEON)) && defined(__aarch64__) && \
    !defined(__AARCH64EB__) && \
    (!defined(__BYTE_ORDER__) || (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__))
#define BSHUF_NEON_LE_AARCH64 1
#endif


// Macros.
#define CHECK_ERR_FREE(count, buf) \
        do {                       \
            if ((count) < 0) {     \
                free(buf);         \
                return (count);    \
            }                      \
        } while (0)


#ifdef __cplusplus
extern "C" {
#endif

/* ---- Utility functions for internal use only ---- */

int64_t bshuf_trans_bit_elem(const void* in, void* out, const size_t size,
        const size_t elem_size);

/* Transpose bits within elements using a caller-supplied scratch buffer.
 * tmp_buf must be non-NULL (for size > 0 && elem_size > 1), hold at least
 * size * elem_size bytes, and must not overlap in or out.
 * The same contract applies to the per-ISA *_with_buf helpers below. */
int64_t bshuf_trans_bit_elem_with_buf(const void* in, void* out,
        const size_t size, const size_t elem_size, void* tmp_buf);
int64_t bshuf_trans_bit_elem_scal_with_buf(const void* in, void* out,
        const size_t size, const size_t elem_size, void* tmp_buf);
int64_t bshuf_trans_bit_elem_NEON_with_buf(const void* in, void* out,
        const size_t size, const size_t elem_size, void* tmp_buf);
int64_t bshuf_trans_bit_elem_SSE_with_buf(const void* in, void* out,
        const size_t size, const size_t elem_size, void* tmp_buf);
int64_t bshuf_trans_bit_elem_AVX_with_buf(const void* in, void* out,
        const size_t size, const size_t elem_size, void* tmp_buf);
int64_t bshuf_trans_bit_elem_AVX512_with_buf(const void* in, void* out,
        const size_t size, const size_t elem_size, void* tmp_buf);

/* Read a 32 bit unsigned integer from a buffer big endian order. */
uint32_t bshuf_read_uint32_BE(const void* buf);

/* Write a 32 bit unsigned integer to a buffer in big endian order. */
void bshuf_write_uint32_BE(void* buf, uint32_t num);

/* Untranspose bits within elements. in may equal out (in-place).
 * No alignment requirement. */
int64_t bshuf_untrans_bit_elem(const void* in, void* out, const size_t size,
        const size_t elem_size);

int64_t bshuf_trans_bit_byte_scal(const void* in, void* out, const size_t size,
        const size_t elem_size);

int64_t bshuf_trans_bit_byte_NEON(const void* in, void* out, const size_t size,
        const size_t elem_size);

int64_t bshuf_shuffle_bit_eightelem_scal(const void* in, void* out,
        const size_t size, const size_t elem_size);

int64_t bshuf_shuffle_bit_eightelem_NEON(const void* in, void* out,
        const size_t size, const size_t elem_size);

int64_t bshuf_trans_bit_elem_scal(const void* in, void* out, const size_t size,
        const size_t elem_size);

int64_t bshuf_trans_bit_elem_NEON(const void* in, void* out, const size_t size,
        const size_t elem_size);

int64_t bshuf_untrans_bit_elem_scal(const void* in, void* out,
        const size_t size, const size_t elem_size);

int64_t bshuf_untrans_bit_elem_NEON(const void* in, void* out,
        const size_t size, const size_t elem_size);

/* Untranspose bits within elements using a caller-supplied scratch buffer.
 * in may equal out (in-place). tmp_buf must hold at least size * elem_size
 * bytes and must not overlap in or out. No alignment requirement.
 * The same contract applies to the per-ISA *_with_buf helpers below. */
int64_t bshuf_untrans_bit_elem_with_buf(const void* in, void* out, const size_t size,
        const size_t elem_size, void* tmp_buf);

int64_t bshuf_untrans_bit_elem_scal_with_buf(const void *in, void *out,
                                             const size_t size,
                                             const size_t elem_size,
                                             void *tmp_buf);
int64_t bshuf_untrans_bit_elem_NEON_with_buf(const void *in, void *out,
                                             const size_t size,
                                             const size_t elem_size,
                                             void *tmp_buf);
int64_t bshuf_untrans_bit_elem_SSE_with_buf(const void *in, void *out,
                                            const size_t size,
                                            const size_t elem_size,
                                            void *tmp_buf);
int64_t bshuf_untrans_bit_elem_AVX_with_buf(const void *in, void *out,
                                            const size_t size,
                                            const size_t elem_size,
                                            void *tmp_buf);
int64_t bshuf_untrans_bit_elem_AVX512_with_buf(const void *in, void *out,
                                               const size_t size,
                                               const size_t elem_size,
                                               void *tmp_buf);

/* Function definition for worker functions that process a single block. */
typedef int64_t (*bshufBlockFunDef)(ioc_chain* C_ptr,
        const size_t size, const size_t elem_size, const int option);

/* Context lifecycle callbacks for bshuf_blocked_wrap_fun_ctx. */
typedef void* (*bshufCtxCreateFunDef)(void);
typedef void  (*bshufCtxDestroyFunDef)(void* ctx);

/* Function definition for worker functions that process a single block with
 * a reusable per-thread context. */
typedef int64_t (*bshufBlockCtxFunDef)(ioc_chain* C_ptr,
        const size_t size, const size_t elem_size, const int option, void* ctx);

/* Wrap a function for processing a single block to process an entire buffer in
 * parallel. */
int64_t bshuf_blocked_wrap_fun(bshufBlockFunDef fun, const void* in, void* out,
        const size_t size, const size_t elem_size, size_t block_size, const int option);

/* Wrap a function for processing a single block with a reusable per-thread
 * context to process an entire buffer in parallel. */
int64_t bshuf_blocked_wrap_fun_ctx(bshufBlockCtxFunDef fun,
        bshufCtxCreateFunDef create_ctx, bshufCtxDestroyFunDef destroy_ctx,
        const void* in, void* out, const size_t size, const size_t elem_size,
        size_t block_size, const int option);

#ifdef __cplusplus
} // extern "C"
#endif

#endif  // BITSHUFFLE_INTERNALS_H
