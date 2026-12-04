/*
 * Self-contained C sanitizer test driver for bitshuffle.
 *
 * Exercises public bitshuffle + LZ4 APIs under ASan, UBSan (combined and
 * standalone), and strict-aliasing optimization (-O3 -fstrict-aliasing) across
 * ARM64 (NEON) and x86_64 (scalar, SSE2, AVX2).
 *
 * Pre-existing alignment/aliasing UB audit on master:
 *   Even on aligned buffers, master's SIMD trans_bit_byte routines write 2-,
 *   4-, or 8-byte integers at byte offset ((7 - kk) * nbyte + ii) / 8, which
 *   is misaligned whenever (nbyte / 8) is not a multiple of the store width:
 *     - bshuf_trans_bit_byte_NEON   (src/bitshuffle_core.c:666, uint16_t*)
 *     - bshuf_trans_bit_byte_SSE    (src/bitshuffle_core.c:1171, uint16_t*)
 *     - bshuf_trans_bit_byte_AVX    (src/bitshuffle_core.c:1458, int32_t*)
 *     - bshuf_trans_bit_byte_AVX512 (src/bitshuffle_core.c:1699,1715, int64_t* and int32_t*)
 *   On sub-8-byte misaligned caller buffers (offset % 8 != 0), master also has
 *   alignment UB in:
 *     - TRANS_ELEM_TYPE                  (src/bitshuffle_core.c:130-147)
 *     - bshuf_trans_bit_byte_remainder   (src/bitshuffle_core.c:205,223)
 *     - bshuf_shuffle_bit_eightelem_scal (src/bitshuffle_core.c:351)
 *     - bshuf_trans_byte_elem_NEON_32    (src/bitshuffle_core.c:472-475)
 *     - bshuf_trans_byte_bitrow_NEON     (src/bitshuffle_core.c:754-778)
 *     - bshuf_shuffle_bit_eightelem_NEON (src/bitshuffle_core.c:804,839)
 *     - bshuf_shuffle_bit_eightelem_SSE  (src/bitshuffle_core.c:1319,1338)
 *     - bshuf_shuffle_bit_eightelem_AVX  (src/bitshuffle_core.c:1614)
 *     - bshuf_shuffle_bit_eightelem_AVX512 (src/bitshuffle_core.c:1779)
 *
 * By default (BSHUF_TEST_MISALIGNED=0), this harness exercises:
 *   - All aligned (size, elem_size) combinations whose block bit-row width
 *     satisfies the active SIMD store width (all combinations on scalar).
 *   - Offsets {0, 8, 16, 24, 32, 40, 48, 56} to exercise SIMD 16/32/64-byte
 *     unaligned loads/stores without tripping pre-existing scalar/tail UB.
 * Compile with -DBSHUF_TEST_MISALIGNED=1 to enable full byte offsets 0..63 and
 * all (size, elem_size) combinations (for branches that fix the UB above).
 */

#if defined(__APPLE__)
#define _DARWIN_C_SOURCE
#else
#define _DEFAULT_SOURCE
#endif

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#define BSHUF_HAVE_MMAP 1
#ifndef MAP_ANONYMOUS
#define MAP_ANONYMOUS MAP_ANON
#endif
#else
#define BSHUF_HAVE_MMAP 0
#endif

#include "bitshuffle.h"
#include "bitshuffle_core.h"

#ifndef BSHUF_TEST_MISALIGNED
#define BSHUF_TEST_MISALIGNED 0
#endif

static int g_failures = 0;

static void fail_msg(const char *test_name, size_t size, size_t elem_size,
                     size_t block_size, size_t in_off, size_t out_off,
                     const char *detail) {
    fprintf(stderr,
            "FAIL [%s] size=%zu elem_size=%zu block_size=%zu in_off=%zu "
            "out_off=%zu: %s\n",
            test_name, size, elem_size, block_size, in_off, out_off, detail);
    g_failures++;
}

static void fill_pattern(uint8_t *buf, size_t nbytes, uint32_t seed) {
    uint32_t x = seed ^ 0x9E3779B9U;
    for (size_t i = 0; i < nbytes; i++) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        buf[i] = (uint8_t)(x & 0xFFU);
    }
}

/*
 * Portable, UB-free bit-exact scalar reference matching bitshuffle's wire
 * format (little-endian or big-endian host).
 */
static int host_is_little_endian(void) {
    uint16_t v = 1U;
    uint8_t b = 0U;
    memcpy(&b, &v, 1U);
    return b == 1U;
}

static void ref_bitshuffle_block(const uint8_t *in, uint8_t *out, size_t size,
                                 size_t elem_size) {
    const size_t nbyte_bitrow = size / 8U;
    const int le = host_is_little_endian();

    memset(out, 0, size * elem_size);
    for (size_t g = 0; g < nbyte_bitrow; g++) {
        for (size_t j = 0; j < elem_size; j++) {
            for (size_t bit = 0; bit < 8U; bit++) {
                uint8_t packed = 0U;
                size_t src_bit = le ? bit : (7U - bit);
                for (size_t k = 0; k < 8U; k++) {
                    uint8_t byte_val = in[(g * 8U + k) * elem_size + j];
                    unsigned int b = ((unsigned int)byte_val >> src_bit) & 1U;
                    if (le) {
                        packed |= (uint8_t)(b << k);
                    } else {
                        packed |= (uint8_t)(b << (7U - k));
                    }
                }
                out[(j * 8U + bit) * nbyte_bitrow + g] = packed;
            }
        }
    }
}

static void ref_bitshuffle(const uint8_t *in, uint8_t *out, size_t size,
                           size_t elem_size, size_t block_size) {
    if (block_size == 0U) {
        block_size = bshuf_default_block_size(elem_size);
    }
    const size_t nblocks = size / block_size;
    size_t offset_elems = 0U;
    for (size_t b = 0; b < nblocks; b++) {
        ref_bitshuffle_block(in + offset_elems * elem_size,
                             out + offset_elems * elem_size, block_size,
                             elem_size);
        offset_elems += block_size;
    }
    size_t rem = size % block_size;
    size_t last_block = rem - (rem % 8U);
    if (last_block > 0U) {
        ref_bitshuffle_block(in + offset_elems * elem_size,
                             out + offset_elems * elem_size, last_block,
                             elem_size);
        offset_elems += last_block;
    }
    size_t leftover_bytes = (size % 8U) * elem_size;
    if (leftover_bytes > 0U) {
        memcpy(out + offset_elems * elem_size, in + offset_elems * elem_size,
               leftover_bytes);
    }
}

/*
 * Return the minimum alignment (in bytes) required for (block_nbyte / 8)
 * by master's SIMD bshuf_trans_bit_byte_* store width.
 */
static size_t master_simd_bitrow_align(void) {
#if BSHUF_TEST_MISALIGNED
    return 1U;
#else
    if (bshuf_using_AVX512()) {
        return 8U;
    }
    if (bshuf_using_AVX2()) {
        return 4U;
    }
    if (bshuf_using_SSE2() || bshuf_using_NEON()) {
        return 2U;
    }
    return 1U;
#endif
}

static int block_is_ub_clean_on_master(size_t block_elems, size_t elem_size) {
    size_t align = master_simd_bitrow_align();
    if (align <= 1U || block_elems == 0U) {
        return 1;
    }
    size_t nbyte_bitrow = (block_elems / 8U) * elem_size;
    return (nbyte_bitrow % align) == 0U;
}

static int case_is_ub_clean_on_master(size_t size, size_t elem_size,
                                      size_t block_size) {
    if (block_size == 0U) {
        block_size = bshuf_default_block_size(elem_size);
    }
    if (size >= block_size && !block_is_ub_clean_on_master(block_size, elem_size)) {
        return 0;
    }
    size_t rem = size % block_size;
    size_t last_block = rem - (rem % 8U);
    if (last_block > 0U && !block_is_ub_clean_on_master(last_block, elem_size)) {
        return 0;
    }
    return 1;
}

/*
 * Test 1: Exact-sized heap buffers (malloc(exact_size)) for ASan 1-byte
 * over-read / over-write detection, plus differential check against scalar
 * reference and LZ4 compress/decompress roundtrip.
 */
static void test_exact_heap_and_differential(void) {
    const size_t elem_sizes[] = {1U, 2U, 3U, 4U, 5U, 6U, 7U, 8U, 12U, 16U, 24U, 32U};
    const size_t sizes[] = {0U,   1U,   2U,   7U,   8U,   15U,  16U,
                            24U,  32U,  33U,  48U,  64U,  96U,  128U,
                            135U, 160U, 256U, 512U, 1024U};
    const size_t block_sizes[] = {0U, 32U, 128U};

    for (size_t ei = 0; ei < sizeof(elem_sizes) / sizeof(elem_sizes[0]); ei++) {
        size_t elem_size = elem_sizes[ei];
        for (size_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); si++) {
            size_t size = sizes[si];
            for (size_t bi = 0; bi < sizeof(block_sizes) / sizeof(block_sizes[0]);
                 bi++) {
                size_t block_size = block_sizes[bi];
                if (!case_is_ub_clean_on_master(size, elem_size, block_size)) {
                    continue;
                }

                size_t nbytes = size * elem_size;
                size_t alloc_bytes = nbytes > 0U ? nbytes : 1U;
                uint8_t *in = (uint8_t *)malloc(alloc_bytes);
                uint8_t *shuf = (uint8_t *)malloc(alloc_bytes);
                uint8_t *ref = (uint8_t *)malloc(alloc_bytes);
                uint8_t *out = (uint8_t *)malloc(alloc_bytes);
                if (!in || !shuf || !ref || !out) {
                    fprintf(stderr, "OOM in test_exact_heap_and_differential\n");
                    exit(2);
                }

                if (nbytes > 0U) {
                    fill_pattern(in, nbytes,
                                 (uint32_t)(elem_size * 1009U + size * 37U +
                                            block_size));
                }

                int64_t r1 = bshuf_bitshuffle(in, shuf, size, elem_size, block_size);
                if (r1 != (int64_t)nbytes) {
                    fail_msg("exact_heap", size, elem_size, block_size, 0U, 0U,
                             "bshuf_bitshuffle return mismatch");
                }

                ref_bitshuffle(in, ref, size, elem_size, block_size);
                if (nbytes > 0U && memcmp(shuf, ref, nbytes) != 0) {
                    fail_msg("differential", size, elem_size, block_size, 0U, 0U,
                             "bshuf_bitshuffle != scalar reference");
                }

                int64_t r2 = bshuf_bitunshuffle(shuf, out, size, elem_size, block_size);
                if (r2 != (int64_t)nbytes) {
                    fail_msg("exact_heap", size, elem_size, block_size, 0U, 0U,
                             "bshuf_bitunshuffle return mismatch");
                }
                if (nbytes > 0U && memcmp(in, out, nbytes) != 0) {
                    fail_msg("exact_heap", size, elem_size, block_size, 0U, 0U,
                             "bitunshuffle roundtrip mismatch");
                }

                /* LZ4 roundtrip with exact bound allocation */
                size_t bound = bshuf_compress_lz4_bound(size, elem_size, block_size);
                size_t cmp_alloc = bound > 0U ? bound : 1U;
                uint8_t *cmp = (uint8_t *)malloc(cmp_alloc);
                if (!cmp) {
                    fprintf(stderr, "OOM in LZ4 exact heap\n");
                    exit(2);
                }
                int64_t c1 = bshuf_compress_lz4(in, cmp, size, elem_size, block_size);
                if (c1 < 0 || (size_t)c1 > bound) {
                    fail_msg("lz4_exact", size, elem_size, block_size, 0U, 0U,
                             "bshuf_compress_lz4 failed or exceeded bound");
                } else {
                    /* Reallocate compressed buffer to exact compressed size */
                    size_t exact_cmp_sz = c1 > 0 ? (size_t)c1 : 1U;
                    uint8_t *cmp_exact = (uint8_t *)malloc(exact_cmp_sz);
                    if (!cmp_exact) {
                        fprintf(stderr, "OOM in LZ4 exact copy\n");
                        exit(2);
                    }
                    if (c1 > 0) {
                        memcpy(cmp_exact, cmp, (size_t)c1);
                    }
                    memset(out, 0xA5, alloc_bytes);
                    int64_t c2 = bshuf_decompress_lz4(cmp_exact, out, size,
                                                      elem_size, block_size);
                    if (c2 != c1) {
                        fail_msg("lz4_exact", size, elem_size, block_size, 0U, 0U,
                                 "bshuf_decompress_lz4 consumed bytes mismatch");
                    } else if (nbytes > 0U && memcmp(in, out, nbytes) != 0) {
                        fail_msg("lz4_exact", size, elem_size, block_size, 0U, 0U,
                                 "LZ4 roundtrip data mismatch");
                    }
                    free(cmp_exact);
                }

                free(cmp);
                free(out);
                free(ref);
                free(shuf);
                free(in);
            }
        }
    }
}

/*
 * Test 2: Multi-block sizes exceeding bshuf_default_block_size(elem_size) to
 * verify block chaining and partial + leftover tails.
 */
static void test_multiblock(void) {
    const size_t elem_sizes[] = {1U, 2U, 3U, 4U, 6U, 8U, 12U, 16U};
    for (size_t ei = 0; ei < sizeof(elem_sizes) / sizeof(elem_sizes[0]); ei++) {
        size_t elem_size = elem_sizes[ei];
        size_t def_bs = bshuf_default_block_size(elem_size);
        /* 2 full blocks + 32-elem partial block + 5 leftover elems */
        size_t size = 2U * def_bs + 32U + 5U;
        if (!case_is_ub_clean_on_master(size, elem_size, 0U)) {
            continue;
        }

        size_t nbytes = size * elem_size;
        uint8_t *in = (uint8_t *)malloc(nbytes);
        uint8_t *shuf = (uint8_t *)malloc(nbytes);
        uint8_t *ref = (uint8_t *)malloc(nbytes);
        uint8_t *out = (uint8_t *)malloc(nbytes);
        size_t bound = bshuf_compress_lz4_bound(size, elem_size, 0U);
        uint8_t *cmp = (uint8_t *)malloc(bound);
        if (!in || !shuf || !ref || !out || !cmp) {
            fprintf(stderr, "OOM in test_multiblock\n");
            exit(2);
        }

        fill_pattern(in, nbytes, (uint32_t)(elem_size * 7919U + 13U));
        int64_t r1 = bshuf_bitshuffle(in, shuf, size, elem_size, 0U);
        int64_t r2 = bshuf_bitunshuffle(shuf, out, size, elem_size, 0U);
        ref_bitshuffle(in, ref, size, elem_size, 0U);

        if (r1 != (int64_t)nbytes || r2 != (int64_t)nbytes ||
            memcmp(shuf, ref, nbytes) != 0 || memcmp(in, out, nbytes) != 0) {
            fail_msg("multiblock", size, elem_size, 0U, 0U, 0U,
                     "bitshuffle/unshuffle mismatch");
        }

        memset(out, 0x5A, nbytes);
        int64_t c1 = bshuf_compress_lz4(in, cmp, size, elem_size, 0U);
        int64_t c2 = bshuf_decompress_lz4(cmp, out, size, elem_size, 0U);
        if (c1 < 0 || c2 != c1 || memcmp(in, out, nbytes) != 0) {
            fail_msg("multiblock_lz4", size, elem_size, 0U, 0U, 0U,
                     "LZ4 roundtrip mismatch");
        }

        free(cmp);
        free(out);
        free(ref);
        free(shuf);
        free(in);
    }
}

/*
 * Test 3: Misaligned buffer offsets (0..63) at element counts above SIMD
 * unrolled loop thresholds (e.g., 160, 261) as well as small tails.
 */
static void test_misaligned_offsets(void) {
    const size_t elem_sizes[] = {1U, 2U, 3U, 4U, 6U, 8U, 12U, 16U};
    const size_t sizes[] = {32U, 160U, 261U};

#if BSHUF_TEST_MISALIGNED
    const size_t off_step = 1U;
#else
    /* 8-byte aligned offsets exercise 16/32/64-byte SIMD misalignment cleanly */
    const size_t off_step = 8U;
#endif

    for (size_t ei = 0; ei < sizeof(elem_sizes) / sizeof(elem_sizes[0]); ei++) {
        size_t elem_size = elem_sizes[ei];
        for (size_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); si++) {
            size_t size = sizes[si];
            if (!case_is_ub_clean_on_master(size, elem_size, 0U)) {
                continue;
            }
            size_t nbytes = size * elem_size;
            size_t bound = bshuf_compress_lz4_bound(size, elem_size, 0U);
            uint8_t *raw_in = (uint8_t *)malloc(nbytes + 128U);
            uint8_t *raw_shuf = (uint8_t *)malloc(nbytes + 128U);
            uint8_t *raw_out = (uint8_t *)malloc(nbytes + 128U);
            uint8_t *raw_cmp = (uint8_t *)malloc(bound + 128U);
            uint8_t *ref = (uint8_t *)malloc(nbytes);
            if (!raw_in || !raw_shuf || !raw_out || !raw_cmp || !ref) {
                fprintf(stderr, "OOM in test_misaligned_offsets\n");
                exit(2);
            }

            for (size_t off = 0U; off < 64U; off += off_step) {
                size_t out_off = (off + off_step) % 64U;
                uint8_t *in = raw_in + off;
                uint8_t *shuf = raw_shuf + out_off;
                uint8_t *out = raw_out + off;
                uint8_t *cmp = raw_cmp + out_off;

                fill_pattern(in, nbytes,
                             (uint32_t)(elem_size * 53U + size * 17U + off));
                ref_bitshuffle(in, ref, size, elem_size, 0U);

                int64_t r1 = bshuf_bitshuffle(in, shuf, size, elem_size, 0U);
                int64_t r2 = bshuf_bitunshuffle(shuf, out, size, elem_size, 0U);
                if (r1 != (int64_t)nbytes || r2 != (int64_t)nbytes ||
                    memcmp(shuf, ref, nbytes) != 0 ||
                    memcmp(in, out, nbytes) != 0) {
                    fail_msg("misaligned", size, elem_size, 0U, off, out_off,
                             "bitshuffle/unshuffle mismatch");
                }

                memset(out, 0xCC, nbytes);
                int64_t c1 = bshuf_compress_lz4(in, cmp, size, elem_size, 0U);
                int64_t c2 = bshuf_decompress_lz4(cmp, out, size, elem_size, 0U);
                if (c1 < 0 || c2 != c1 || memcmp(in, out, nbytes) != 0) {
                    fail_msg("misaligned_lz4", size, elem_size, 0U, off, out_off,
                             "LZ4 roundtrip mismatch");
                }
            }

            free(ref);
            free(raw_cmp);
            free(raw_out);
            free(raw_shuf);
            free(raw_in);
        }
    }
}

#if BSHUF_HAVE_MMAP
typedef struct {
    void *base;
    size_t total_len;
    uint8_t *data;
} guarded_buf;

/*
 * Allocate a buffer bordered by a PROT_NONE guard page either immediately
 * before (trailing == 0) or immediately after (trailing == 1) the exact
 * payload [data, data + nbytes).
 */
static guarded_buf alloc_guarded(size_t nbytes, int trailing) {
    long ps = sysconf(_SC_PAGESIZE);
    size_t page_size = (ps > 0) ? (size_t)ps : 4096U;
    size_t data_pages = (nbytes + page_size - 1U) / page_size;
    if (data_pages == 0U) {
        data_pages = 1U;
    }
    size_t total_len = (data_pages + 1U) * page_size;
    void *base = mmap(NULL, total_len, PROT_READ | PROT_WRITE,
                      MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (base == MAP_FAILED) {
        fprintf(stderr, "mmap failed in alloc_guarded\n");
        exit(2);
    }

    uint8_t *base_b = (uint8_t *)base;
    uint8_t *data = NULL;
    if (trailing) {
        if (mprotect(base_b + data_pages * page_size, page_size, PROT_NONE) != 0) {
            fprintf(stderr, "mprotect trailing guard failed\n");
            exit(2);
        }
        data = base_b + data_pages * page_size - nbytes;
    } else {
        if (mprotect(base_b, page_size, PROT_NONE) != 0) {
            fprintf(stderr, "mprotect leading guard failed\n");
            exit(2);
        }
        data = base_b + page_size;
    }

    guarded_buf gb;
    gb.base = base;
    gb.total_len = total_len;
    gb.data = data;
    return gb;
}

static void free_guarded(guarded_buf gb) {
    if (munmap(gb.base, gb.total_len) != 0) {
        fprintf(stderr, "munmap failed\n");
        exit(2);
    }
}

/*
 * Test 4: Hardware page-boundary guard pages (catches 1-byte over-read /
 * over-write / under-read / under-write even in standalone UBSan without ASan).
 */
static void test_guard_pages(void) {
    const size_t elem_sizes[] = {1U, 2U, 3U, 4U, 8U, 12U, 16U};
    const size_t sizes[] = {32U, 128U, 160U, 256U};

    for (size_t ei = 0; ei < sizeof(elem_sizes) / sizeof(elem_sizes[0]); ei++) {
        size_t elem_size = elem_sizes[ei];
        for (size_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); si++) {
            size_t size = sizes[si];
            if (!case_is_ub_clean_on_master(size, elem_size, 0U)) {
                continue;
            }
            size_t nbytes = size * elem_size;
            for (int trailing = 0; trailing <= 1; trailing++) {
#if !BSHUF_TEST_MISALIGNED
                /* Trailing guard places data at page_end - nbytes; keep 8-byte aligned on master */
                if (trailing && (nbytes % 8U) != 0U) {
                    continue;
                }
#endif
                guarded_buf g_in = alloc_guarded(nbytes, trailing);
                guarded_buf g_shuf = alloc_guarded(nbytes, trailing);
                guarded_buf g_out = alloc_guarded(nbytes, trailing);

                fill_pattern(g_in.data, nbytes,
                             (uint32_t)(elem_size * 313U + size * 19U +
                                        (size_t)trailing));

                int64_t r1 = bshuf_bitshuffle(g_in.data, g_shuf.data, size,
                                              elem_size, 0U);
                int64_t r2 = bshuf_bitunshuffle(g_shuf.data, g_out.data, size,
                                                elem_size, 0U);
                if (r1 != (int64_t)nbytes || r2 != (int64_t)nbytes ||
                    memcmp(g_in.data, g_out.data, nbytes) != 0) {
                    fail_msg(trailing ? "guard_trailing" : "guard_leading", size,
                             elem_size, 0U, 0U, 0U, "roundtrip mismatch");
                }

                free_guarded(g_out);
                free_guarded(g_shuf);
                free_guarded(g_in);
            }
        }
    }
}
#endif

/*
 * Test 5: Error-code contract checks (invalid block_size not multiple of 8).
 */
static void test_error_codes(void) {
    uint8_t buf[64];
    uint8_t out[64];
    memset(buf, 0, sizeof(buf));
    memset(out, 0, sizeof(out));

    int64_t r1 = bshuf_bitshuffle(buf, out, 16U, 4U, 7U);
    if (r1 != -81) {
        fail_msg("error_codes", 16U, 4U, 7U, 0U, 0U,
                 "expected -81 for non-multiple-of-8 block_size");
    }
    int64_t r2 = bshuf_bitunshuffle(buf, out, 16U, 4U, 15U);
    if (r2 != -81) {
        fail_msg("error_codes", 16U, 4U, 15U, 0U, 0U,
                 "expected -81 for non-multiple-of-8 block_size");
    }
}

int main(void) {
    printf("bitshuffle sanitizer harness: NEON=%d SSE2=%d AVX2=%d AVX512=%d "
           "BSHUF_TEST_MISALIGNED=%d\n",
           bshuf_using_NEON(), bshuf_using_SSE2(), bshuf_using_AVX2(),
           bshuf_using_AVX512(), BSHUF_TEST_MISALIGNED);

    test_exact_heap_and_differential();
    test_multiblock();
    test_misaligned_offsets();
#if BSHUF_HAVE_MMAP
    test_guard_pages();
#endif
    test_error_codes();

    if (g_failures > 0) {
        fprintf(stderr, "FAILED: %d failure(s)\n", g_failures);
        return 1;
    }
    printf("ALL SANITIZER TESTS PASSED\n");
    return 0;
}
