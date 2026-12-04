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

#include "bitshuffle.h"
#include "bitshuffle_core.h"
#include "bitshuffle_internals.h"
#include "lz4.h"

#ifdef ZSTD_SUPPORT
#include "zstd.h"
#endif

#include <stdio.h>
#include <string.h>


#if (defined(__ARM_NEON__) || defined(__ARM_NEON)) && defined(__aarch64__) && \
    !defined(__AARCH64EB__) && \
    (!defined(__BYTE_ORDER__) || (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__))
#define BSHUF_NEON_FUSED_DECODE 1
#endif

// Macros.
#define CHECK_ERR_FREE_LZ(count, buf)   \
        do {                            \
            if ((count) < 0) {          \
                free(buf);              \
                return (count) - 1000;  \
            }                           \
        } while (0)


/* Bitshuffle and compress a single block. */
int64_t bshuf_compress_lz4_block(ioc_chain *C_ptr,
        const size_t size, const size_t elem_size, const int option) {

    int64_t nbytes, count;
    void *tmp_buf_bshuf;
    void *tmp_buf_lz4;
    size_t this_iter;
    const void *in;
    void *out;
    size_t nbytes_uncomp = size * elem_size;
    int dst_capacity = LZ4_compressBound((int)nbytes_uncomp);
    uint64_t stack_bshuf[BSHUF_TARGET_BLOCK_SIZE_B / sizeof(uint64_t)];
    uint64_t stack_lz4[(LZ4_COMPRESSBOUND(BSHUF_TARGET_BLOCK_SIZE_B) +
                        sizeof(uint64_t) - 1) / sizeof(uint64_t)];
    int need_free = 0;

    (void)option;

    if (dst_capacity <= 0) return -1;

    if (nbytes_uncomp <= BSHUF_TARGET_BLOCK_SIZE_B) {
        tmp_buf_bshuf = stack_bshuf;
        tmp_buf_lz4 = stack_lz4;
        dst_capacity = (int)sizeof(stack_lz4);
    } else {
        tmp_buf_bshuf = malloc(nbytes_uncomp);
        if (tmp_buf_bshuf == NULL) return -1;
        tmp_buf_lz4 = malloc((size_t)dst_capacity);
        if (tmp_buf_lz4 == NULL) {
            free(tmp_buf_bshuf);
            return -1;
        }
        need_free = 1;
    }

    in = ioc_get_in(C_ptr, &this_iter);
    ioc_set_next_in(C_ptr, &this_iter, (void*) ((char*) in + nbytes_uncomp));

    count = bshuf_trans_bit_elem_with_buf(in, tmp_buf_bshuf, size, elem_size,
            tmp_buf_lz4);
    if (count < 0) {
        if (need_free) {
            free(tmp_buf_lz4);
            free(tmp_buf_bshuf);
        }
        return count;
    }
    nbytes = LZ4_compress_default((const char*) tmp_buf_bshuf,
            (char*) tmp_buf_lz4, (int)nbytes_uncomp, dst_capacity);
    if (need_free) {
        free(tmp_buf_bshuf);
    }
    if (nbytes < 0) {
        if (need_free) free(tmp_buf_lz4);
        return nbytes - 1000;
    }

    out = ioc_get_out(C_ptr, &this_iter);
    ioc_set_next_out(C_ptr, &this_iter, (void *) ((char *) out + nbytes + 4));

    bshuf_write_uint32_BE(out, (uint32_t)nbytes);
    memcpy((char *) out + 4, tmp_buf_lz4, (size_t)nbytes);

    if (need_free) {
        free(tmp_buf_lz4);
    }

    return nbytes + 4;
}


/* Decompress and bitunshuffle a single block. */
int64_t bshuf_decompress_lz4_block(ioc_chain *C_ptr,
        const size_t size, const size_t elem_size, const int option) {

    int64_t nbytes, count;
    void *out;
    const void *in;
    size_t this_iter;
    int32_t nbytes_from_header;

    in = ioc_get_in(C_ptr, &this_iter);
    nbytes_from_header = (int32_t)bshuf_read_uint32_BE(in);
    ioc_set_next_in(C_ptr, &this_iter,
                    (void *)((char *)in +
                             (nbytes_from_header > 0 ? nbytes_from_header : 0) +
                             4));

    out = ioc_get_out(C_ptr, &this_iter);
    ioc_set_next_out(C_ptr, &this_iter,
                     (void *)((char *)out + size * elem_size));

    if (nbytes_from_header < 0) return -91;

#ifdef BSHUF_NEON_FUSED_DECODE
    if (size * elem_size <= BSHUF_TARGET_BLOCK_SIZE_B) {
        uint64_t stack_buf[BSHUF_TARGET_BLOCK_SIZE_B / sizeof(uint64_t)];
        nbytes = LZ4_decompress_safe((const char*) in + 4, (char *) stack_buf,
                                     nbytes_from_header, (int)(size * elem_size));
        if (nbytes < 0) return nbytes - 1000;
        if (nbytes != (int64_t)(size * elem_size)) return -91;

        count = bshuf_untrans_bit_elem(stack_buf, out, size, elem_size);
        if (count < 0) return count;

        return (int64_t)nbytes_from_header + 4;
    }
#endif

    nbytes = LZ4_decompress_safe((const char*) in + 4, (char *) out, nbytes_from_header,
                                 size * elem_size);
    if (nbytes < 0) return nbytes - 1000;
    if (nbytes != (int64_t)(size * elem_size)) return -91;

    count = bshuf_untrans_bit_elem(out, out, size, elem_size);
    if (count < 0) return count;

    return (int64_t)nbytes_from_header + 4;
}

#ifdef ZSTD_SUPPORT
static void *bshuf_zstd_create_cctx(void) {
    return ZSTD_createCCtx();
}

static void bshuf_zstd_destroy_cctx(void *ctx) {
    ZSTD_freeCCtx((ZSTD_CCtx *)ctx);
}

static void *bshuf_zstd_create_dctx(void) {
    return ZSTD_createDCtx();
}

static void bshuf_zstd_destroy_dctx(void *ctx) {
    ZSTD_freeDCtx((ZSTD_DCtx *)ctx);
}

/* Bitshuffle and compress a single block. */
int64_t bshuf_compress_zstd_block(ioc_chain *C_ptr,
        const size_t size, const size_t elem_size, const int comp_lvl, void *ctx) {

    int64_t count;
    size_t zstd_ret;
    void *tmp_buf_bshuf;
    void *tmp_buf_zstd;
    size_t this_iter;
    const void *in;
    void *out;
    ZSTD_CCtx *cctx = (ZSTD_CCtx *)ctx;
    size_t nbytes_uncomp = size * elem_size;
    size_t tmp_buf_zstd_size = ZSTD_compressBound(nbytes_uncomp);
    uint64_t stack_bshuf[BSHUF_TARGET_BLOCK_SIZE_B / sizeof(uint64_t)];
    uint64_t stack_zstd[(ZSTD_COMPRESSBOUND(BSHUF_TARGET_BLOCK_SIZE_B) +
                         sizeof(uint64_t) - 1) / sizeof(uint64_t)];
    int need_free = 0;

    if (cctx == NULL) return -1;

    if (nbytes_uncomp <= BSHUF_TARGET_BLOCK_SIZE_B) {
        tmp_buf_bshuf = stack_bshuf;
        tmp_buf_zstd = stack_zstd;
        tmp_buf_zstd_size = sizeof(stack_zstd);
    } else {
        tmp_buf_bshuf = malloc(nbytes_uncomp);
        if (tmp_buf_bshuf == NULL) return -1;
        tmp_buf_zstd = malloc(tmp_buf_zstd_size);
        if (tmp_buf_zstd == NULL) {
            free(tmp_buf_bshuf);
            return -1;
        }
        need_free = 1;
    }

    in = ioc_get_in(C_ptr, &this_iter);
    ioc_set_next_in(C_ptr, &this_iter,
            (void *)(uintptr_t)((const char *)in + nbytes_uncomp));

    count = bshuf_trans_bit_elem_with_buf(in, tmp_buf_bshuf, size, elem_size,
            tmp_buf_zstd);
    if (count < 0) {
        if (need_free) {
            free(tmp_buf_zstd);
            free(tmp_buf_bshuf);
        }
        return count;
    }
    zstd_ret = ZSTD_compressCCtx(cctx, tmp_buf_zstd, tmp_buf_zstd_size,
            tmp_buf_bshuf, nbytes_uncomp, comp_lvl);
    if (need_free) {
        free(tmp_buf_bshuf);
    }
    if (ZSTD_isError(zstd_ret)) {
        if (need_free) free(tmp_buf_zstd);
        return -(int64_t)(0 - zstd_ret) - 1000;
    }

    out = ioc_get_out(C_ptr, &this_iter);
    ioc_set_next_out(C_ptr, &this_iter, (void *)((char *)out + zstd_ret + 4));

    bshuf_write_uint32_BE(out, (uint32_t)zstd_ret);
    memcpy((char *)out + 4, tmp_buf_zstd, zstd_ret);

    if (need_free) {
        free(tmp_buf_zstd);
    }

    return (int64_t)zstd_ret + 4;
}


/* Decompress and bitunshuffle a single block. */
int64_t bshuf_decompress_zstd_block(ioc_chain *C_ptr,
        const size_t size, const size_t elem_size, const int option, void *ctx) {

    int64_t count;
    size_t zstd_ret;
    void *out;
    const void *in;
    size_t this_iter;
    int32_t nbytes_from_header;
    ZSTD_DCtx *dctx = (ZSTD_DCtx *)ctx;
    (void)option;

    if (dctx == NULL) return -1;

    in = ioc_get_in(C_ptr, &this_iter);
    nbytes_from_header = (int32_t)bshuf_read_uint32_BE(in);
    ioc_set_next_in(C_ptr, &this_iter,
            (void *)(uintptr_t)((const char *)in +
                                (nbytes_from_header > 0 ? nbytes_from_header : 0) +
                                4));

    out = ioc_get_out(C_ptr, &this_iter);
    ioc_set_next_out(C_ptr, &this_iter,
            (void *)((char *)out + size * elem_size));

    if (nbytes_from_header < 0) return -91;

#ifdef BSHUF_NEON_FUSED_DECODE
    if (size * elem_size <= BSHUF_TARGET_BLOCK_SIZE_B) {
        uint64_t stack_buf[BSHUF_TARGET_BLOCK_SIZE_B / sizeof(uint64_t)];
        zstd_ret = ZSTD_decompressDCtx(dctx, stack_buf, size * elem_size,
                (const char *)in + 4, (size_t)nbytes_from_header);
        if (ZSTD_isError(zstd_ret)) {
            return -(int64_t)(0 - zstd_ret) - 1000;
        }
        if (zstd_ret != size * elem_size) return -91;

        count = bshuf_untrans_bit_elem(stack_buf, out, size, elem_size);
        if (count < 0) return count;

        return (int64_t)nbytes_from_header + 4;
    }
#endif

    zstd_ret = ZSTD_decompressDCtx(dctx, out, size * elem_size,
            (const char *)in + 4, (size_t)nbytes_from_header);
    if (ZSTD_isError(zstd_ret)) {
        return -(int64_t)(0 - zstd_ret) - 1000;
    }
    if (zstd_ret != size * elem_size) return -91;

    count = bshuf_untrans_bit_elem(out, out, size, elem_size);
    if (count < 0) return count;

    return (int64_t)nbytes_from_header + 4;
}
#endif // ZSTD_SUPPORT


/* ---- Public functions ----
 *
 * See header file for description and usage.
 *
 */

size_t bshuf_compress_lz4_bound(const size_t size,
        const size_t elem_size, size_t block_size) {

    size_t bound, leftover;

    if (block_size == 0) {
        block_size = bshuf_default_block_size(elem_size);
    }
    if (block_size % BSHUF_BLOCKED_MULT) return -81;

    // Note that each block gets a 4 byte header.
    // Size of full blocks.
    bound = (LZ4_compressBound(block_size * elem_size) + 4) * (size / block_size);
    // Size of partial blocks, if any.
    leftover = ((size % block_size) / BSHUF_BLOCKED_MULT) * BSHUF_BLOCKED_MULT;
    if (leftover) bound += LZ4_compressBound(leftover * elem_size) + 4;
    // Size of uncompressed data not fitting into any blocks.
    bound += (size % BSHUF_BLOCKED_MULT) * elem_size;
    return bound;
}


int64_t bshuf_compress_lz4(const void* in, void* out, const size_t size,
        const size_t elem_size, size_t block_size) {
    return bshuf_blocked_wrap_fun(&bshuf_compress_lz4_block, in, out, size,
            elem_size, block_size, 0/*option*/);
}


int64_t bshuf_decompress_lz4(const void* in, void* out, const size_t size,
        const size_t elem_size, size_t block_size) {
    return bshuf_blocked_wrap_fun(&bshuf_decompress_lz4_block, in, out, size,
            elem_size, block_size, 0/*option*/);
}

#ifdef ZSTD_SUPPORT
size_t bshuf_compress_zstd_bound(const size_t size,
        const size_t elem_size, size_t block_size) {

    size_t bound, leftover;

    if (block_size == 0) {
        block_size = bshuf_default_block_size(elem_size);
    }
    if (block_size % BSHUF_BLOCKED_MULT) return -81;

    // Note that each block gets a 4 byte header.
    // Size of full blocks.
    bound = (ZSTD_compressBound(block_size * elem_size) + 4) * (size / block_size);
    // Size of partial blocks, if any.
    leftover = ((size % block_size) / BSHUF_BLOCKED_MULT) * BSHUF_BLOCKED_MULT;
    if (leftover) bound += ZSTD_compressBound(leftover * elem_size) + 4;
    // Size of uncompressed data not fitting into any blocks.
    bound += (size % BSHUF_BLOCKED_MULT) * elem_size;
    return bound;
}


int64_t bshuf_compress_zstd(const void* in, void* out, const size_t size,
        const size_t elem_size, size_t block_size, const int comp_lvl) {
    return bshuf_blocked_wrap_fun_ctx(&bshuf_compress_zstd_block,
            &bshuf_zstd_create_cctx, &bshuf_zstd_destroy_cctx,
            in, out, size, elem_size, block_size, comp_lvl);
}


int64_t bshuf_decompress_zstd(const void* in, void* out, const size_t size,
        const size_t elem_size, size_t block_size) {
    return bshuf_blocked_wrap_fun_ctx(&bshuf_decompress_zstd_block,
            &bshuf_zstd_create_dctx, &bshuf_zstd_destroy_dctx,
            in, out, size, elem_size, block_size, 0/*option*/);
}
#endif // ZSTD_SUPPORT
