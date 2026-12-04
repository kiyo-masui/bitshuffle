from __future__ import absolute_import, division, print_function, unicode_literals

import unittest
import time

import numpy as np
from numpy import random

from bitshuffle import ext, __zstd__

# If we are doing timeings by what factor to increase workload.
# Remember to change `ext.REPEATC`.
TIME = 0
# TIME = 8    # 8kB blocks same as final blocking.
BLOCK = 1024


TEST_DTYPES = [
    np.uint8,
    np.uint16,
    np.int32,
    np.uint64,
    np.float32,
    np.float64,
    np.complex128,
]
TEST_DTYPES += [b"S3", b"S5", b"S6", b"S7", b"S9", b"S11", b"S12", b"S24", b"S48"]


class TestProfile(unittest.TestCase):
    def setUp(self):
        n = 1024  # bytes.
        if TIME:
            n *= TIME
        # Almost random bits, but now quite. All bits exercised (to fully test
        # transpose) but still slightly compressible.
        self.data = random.randint(0, 200, n).astype(np.uint8)
        self.fun = ext.copy
        self.check = None
        self.check_data = None
        self.case = "None"

    def tearDown(self):
        """Performs all tests and timings."""
        if TIME:
            reps = 10
        else:
            reps = 1
        delta_ts = []
        try:
            for ii in range(reps):
                t0 = time.time()
                out = self.fun(self.data)
                delta_ts.append(time.time() - t0)
        except RuntimeError as err:
            if len(err.args) > 1 and (err.args[1] == -11) and not ext.using_SSE2():
                return
            if len(err.args) > 1 and (err.args[1] == -12) and not ext.using_AVX2():
                return
            if len(err.args) > 1 and (err.args[1] == -13) and not ext.using_NEON():
                return
            if len(err.args) > 1 and (err.args[1] == -14) and not ext.using_AVX512():
                return
            else:
                raise
        delta_t = min(delta_ts)
        size_i = self.data.size * self.data.dtype.itemsize
        size_o = out.size * out.dtype.itemsize
        size = max([size_i, size_o])
        if TIME:
            delta_t = max(delta_t, 1e-9)
            speed = ext.REPEAT * size / delta_t / 1024**3  # GB/s
            print("%-20s: %5.2f s/GB,   %5.2f GB/s" % (self.case, 1.0 / speed, speed))
        if self.check is not None:
            ans = self.check(self.data).view(np.uint8)
            self.assertTrue(np.all(ans == out.view(np.uint8)))
        if self.check_data is not None:
            ans = self.check_data.view(np.uint8)
            self.assertTrue(np.all(ans == out.view(np.uint8)))

    def test_00_copy(self):
        self.case = "copy"
        self.fun = ext.copy
        self.check = lambda x: x

    def test_01a_trans_byte_elem_scal_16(self):
        self.case = "byte T elem scal 16"
        self.data = self.data.view(np.int16)
        self.fun = ext.trans_byte_elem_scal
        self.check = trans_byte_elem

    def test_01b_trans_byte_elem_scal_32(self):
        self.case = "byte T elem scal 32"
        self.data = self.data.view(np.int32)
        self.fun = ext.trans_byte_elem_scal
        self.check = trans_byte_elem

    def test_01c_trans_byte_elem_scal_64(self):
        self.case = "byte T elem scal 64"
        self.data = self.data.view(np.int64)
        self.fun = ext.trans_byte_elem_scal
        self.check = trans_byte_elem

    def test_01d_trans_byte_elem_16(self):
        self.case = "byte T elem SSE 16"
        self.data = self.data.view(np.int16)
        self.fun = ext.trans_byte_elem_SSE
        self.check = trans_byte_elem

    def test_01e_trans_byte_elem_32(self):
        self.case = "byte T elem SSE 32"
        self.data = self.data.view(np.float32)
        self.fun = ext.trans_byte_elem_SSE
        self.check = trans_byte_elem

    def test_01f_trans_byte_elem_64(self):
        self.case = "byte T elem SSE 64"
        self.data = self.data.view(np.float64)
        self.fun = ext.trans_byte_elem_SSE
        self.check = trans_byte_elem

    def test_01g_trans_byte_elem_128(self):
        self.case = "byte T elem SSE 128"
        self.data = self.data.view(np.complex128)
        self.fun = ext.trans_byte_elem_SSE
        self.check = trans_byte_elem

    def test_01h_trans_byte_elem_96(self):
        self.case = "byte T elem SSE 96"
        n = self.data.size // 128 * 96
        dt = np.dtype(
            [(str("a"), np.int32), (str("b"), np.int32), (str("c"), np.int32)]
        )
        self.data = self.data[:n].view(dt)
        self.fun = ext.trans_byte_elem_SSE
        self.check = trans_byte_elem

    def test_01i_trans_byte_elem_80(self):
        self.case = "byte T elem SSE 80"
        n = self.data.size // 128 * 80
        dt = np.dtype(
            [
                (str("a"), np.int16),
                (str("b"), np.int16),
                (str("c"), np.int16),
                (str("d"), np.int16),
                (str("e"), np.int16),
            ]
        )
        self.data = self.data[:n].view(dt)
        self.fun = ext.trans_byte_elem_SSE
        self.check = trans_byte_elem

    def test_03a_trans_bit_byte(self):
        self.case = "bit T byte scal 64"
        self.data = self.data.view(np.float64)
        self.fun = ext.trans_bit_byte_scal
        self.check = trans_bit_byte

    def test_03d_trans_bit_byte_SSE(self):
        self.case = "bit T byte SSE 64"
        self.data = self.data.view(np.float64)
        self.fun = ext.trans_bit_byte_SSE
        self.check = trans_bit_byte

    def test_03f_trans_bit_byte_AVX(self):
        self.case = "bit T byte AVX 64"
        self.data = self.data.view(np.float64)
        self.fun = ext.trans_bit_byte_AVX
        self.check = trans_bit_byte

    def test_03g_trans_bit_byte_AVX_32(self):
        self.case = "bit T byte AVX 32"
        self.data = self.data.view(np.float32)
        self.fun = ext.trans_bit_byte_AVX
        self.check = trans_bit_byte

    def test_03h_trans_bit_byte_AVX512(self):
        self.case = "bit T byte AVX512 64"
        self.data = self.data.view(np.float64)
        self.fun = ext.trans_bit_byte_AVX512
        self.check = trans_bit_byte

    def test_03g_trans_bit_byte_AVX512_32(self):
        self.case = "bit T byte AVX512 32"
        self.data = self.data.view(np.float32)
        self.fun = ext.trans_bit_byte_AVX512
        self.check = trans_bit_byte

    def test_04a_trans_bit_elem_AVX(self):
        self.case = "bit T elem AVX 64"
        self.data = self.data.view(np.float64)
        self.fun = ext.trans_bit_elem_AVX
        self.check = trans_bit_elem

    def test_04b_trans_bit_elem_AVX_128(self):
        self.case = "bit T elem AVX 128"
        self.data = self.data.view(np.complex128)
        self.fun = ext.trans_bit_elem_AVX
        self.check = trans_bit_elem

    def test_04c_trans_bit_elem_AVX_32(self):
        self.case = "bit T elem AVX 32"
        self.data = self.data.view(np.float32)
        self.fun = ext.trans_bit_elem_AVX
        self.check = trans_bit_elem

    def test_04d_trans_bit_elem_AVX_16(self):
        self.case = "bit T elem AVX 16"
        self.data = self.data.view(np.int16)
        self.fun = ext.trans_bit_elem_AVX
        self.check = trans_bit_elem

    def test_04e_trans_bit_elem_64(self):
        self.case = "bit T elem scal 64"
        self.data = self.data.view(np.float64)
        self.fun = ext.trans_bit_elem_scal
        self.check = trans_bit_elem

    def test_04f_trans_bit_elem_SSE_32(self):
        self.case = "bit T elem SSE 32"
        self.data = self.data.view(np.float32)
        self.fun = ext.trans_bit_elem_SSE
        self.check = trans_bit_elem

    def test_04g_trans_bit_elem_SSE_64(self):
        self.case = "bit T elem SSE 64"
        self.data = self.data.view(np.float64)
        self.fun = ext.trans_bit_elem_SSE
        self.check = trans_bit_elem

    def test_04h_trans_bit_elem_AVX512(self):
        self.case = "bit T elem AVX512 64"
        self.data = self.data.view(np.float64)
        self.fun = ext.trans_bit_elem_AVX512
        self.check = trans_bit_elem

    def test_04i_trans_bit_elem_AVX512(self):
        self.case = "bit T elem AVX 128"
        self.data = self.data.view(np.complex128)
        self.fun = ext.trans_bit_elem_AVX512
        self.check = trans_bit_elem

    def test_04j_trans_bit_elem_AVX512_32(self):
        self.case = "bit T elem AVX512 32"
        self.data = self.data.view(np.float32)
        self.fun = ext.trans_bit_elem_AVX512
        self.check = trans_bit_elem

    def test_04k_trans_bit_elem_AVX512_16(self):
        self.case = "bit T elem AVX512 16"
        self.data = self.data.view(np.int16)
        self.fun = ext.trans_bit_elem_AVX512
        self.check = trans_bit_elem

    def test_06a_untrans_bit_elem_16(self):
        self.case = "bit U elem SSE 16"
        pre_trans = self.data.view(np.int16)
        self.data = trans_bit_elem(pre_trans)
        self.fun = ext.untrans_bit_elem_SSE
        self.check_data = pre_trans

    def test_06b_untrans_bit_elem_128(self):
        self.case = "bit U elem SSE 128"
        pre_trans = self.data.view(np.complex128)
        self.data = trans_bit_elem(pre_trans)
        self.fun = ext.untrans_bit_elem_SSE
        self.check_data = pre_trans

    def test_06c_untrans_bit_elem_32(self):
        self.case = "bit U elem SSE 32"
        pre_trans = self.data.view(np.float32)
        self.data = trans_bit_elem(pre_trans)
        self.fun = ext.untrans_bit_elem_SSE
        self.check_data = pre_trans

    def test_06d_untrans_bit_elem_32(self):
        self.case = "bit U elem AVX 32"
        pre_trans = self.data.view(np.float32)
        self.data = trans_bit_elem(pre_trans)
        self.fun = ext.untrans_bit_elem_AVX
        self.check_data = pre_trans

    def test_06e_untrans_bit_elem_64(self):
        self.case = "bit U elem SSE 64"
        pre_trans = self.data.view(np.float64)
        self.data = trans_bit_elem(pre_trans)
        self.fun = ext.untrans_bit_elem_SSE
        self.check_data = pre_trans

    def test_06f_untrans_bit_elem_64(self):
        self.case = "bit U elem AVX 64"
        pre_trans = self.data.view(np.float64)
        self.data = trans_bit_elem(pre_trans)
        self.fun = ext.untrans_bit_elem_AVX
        self.check_data = pre_trans

    def test_06g_untrans_bit_elem_64(self):
        self.case = "bit U elem scal 64"
        pre_trans = self.data.view(np.float64)
        self.data = trans_bit_elem(pre_trans)
        self.fun = ext.untrans_bit_elem_scal
        self.check_data = pre_trans

    def test_06h_untrans_bit_elem_32(self):
        self.case = "bit U elem AVX512 32"
        pre_trans = self.data.view(np.float32)
        self.data = trans_bit_elem(pre_trans)
        self.fun = ext.untrans_bit_elem_AVX512
        self.check_data = pre_trans

    def test_06i_untrans_bit_elem_64(self):
        self.case = "bit U elem AVX512 64"
        pre_trans = self.data.view(np.float64)
        self.data = trans_bit_elem(pre_trans)
        self.fun = ext.untrans_bit_elem_AVX512
        self.check_data = pre_trans

    def test_07a_trans_byte_bitrow_64(self):
        self.case = "byte T row scal 64"
        self.data = self.data.view(np.float64)
        self.fun = ext.trans_byte_bitrow_scal

    def test_07b_trans_byte_bitrow_SSE_64(self):
        self.case = "byte T row SSE 64"
        self.data = self.data.view(np.float64)
        self.fun = ext.trans_byte_bitrow_SSE
        self.check = ext.trans_byte_bitrow_scal

    def test_07c_trans_byte_bitrow_AVX_64(self):
        self.case = "byte T row AVX 64"
        self.data = self.data.view(np.float64)
        self.fun = ext.trans_byte_bitrow_AVX
        self.check = ext.trans_byte_bitrow_scal

    def test_08a_shuffle_bit_eight_scal_64(self):
        self.case = "bit S eight scal 64"
        self.data = self.data.view(np.float64)
        self.fun = ext.shuffle_bit_eightelem_scal

    def test_08b_shuffle_bit_eight_SSE_64(self):
        self.case = "bit S eight SSE 64"
        self.data = self.data.view(np.float64)
        self.fun = ext.shuffle_bit_eightelem_SSE
        self.check = ext.shuffle_bit_eightelem_scal

    def test_08c_shuffle_bit_eight_AVX_32(self):
        self.case = "bit S eight AVX 32"
        self.data = self.data.view(np.float32)
        self.fun = ext.shuffle_bit_eightelem_AVX
        self.check = ext.shuffle_bit_eightelem_scal

    def test_08d_shuffle_bit_eight_AVX_64(self):
        self.case = "bit S eight AVX 64"
        self.data = self.data.view(np.float64)
        self.fun = ext.shuffle_bit_eightelem_AVX
        self.check = ext.shuffle_bit_eightelem_scal

    def test_08e_shuffle_bit_eight_AVX_16(self):
        self.case = "bit S eight AVX 16"
        self.data = self.data.view(np.int16)
        self.fun = ext.shuffle_bit_eightelem_AVX
        self.check = ext.shuffle_bit_eightelem_scal

    def test_08f_shuffle_bit_eight_AVX_128(self):
        self.case = "bit S eight AVX 128"
        self.data = self.data.view(np.complex128)
        self.fun = ext.shuffle_bit_eightelem_AVX
        self.check = ext.shuffle_bit_eightelem_scal

    def test_08g_shuffle_bit_eight_AVX512_32(self):
        self.case = "bit S eight AVX 32"
        self.data = self.data.view(np.float32)
        self.fun = ext.shuffle_bit_eightelem_AVX512
        self.check = ext.shuffle_bit_eightelem_scal

    def test_08h_shuffle_bit_eight_AVX512_64(self):
        self.case = "bit S eight AVX512 64"
        self.data = self.data.view(np.float64)
        self.fun = ext.shuffle_bit_eightelem_AVX512
        self.check = ext.shuffle_bit_eightelem_scal

    def test_08i_shuffle_bit_eight_AVX512_16(self):
        self.case = "bit S eight AVX512 16"
        self.data = self.data.view(np.int16)
        self.fun = ext.shuffle_bit_eightelem_AVX512
        self.check = ext.shuffle_bit_eightelem_scal

    def test_08i_shuffle_bit_eight_AVX512_128(self):
        self.case = "bit S eight AVX512 128"
        self.data = self.data.view(np.complex128)
        self.fun = ext.shuffle_bit_eightelem_AVX512
        self.check = ext.shuffle_bit_eightelem_scal

    def test_09a_trans_bit_elem_scal_64(self):
        self.case = "bit T elem scal 64"
        self.data = self.data.view(np.float64)
        self.fun = ext.trans_bit_elem_scal
        self.check = trans_bit_elem

    def test_09b_trans_bit_elem_SSE_64(self):
        self.case = "bit T elem SSE 64"
        self.data = self.data.view(np.float64)
        self.fun = ext.trans_bit_elem_SSE
        self.check = trans_bit_elem

    def test_09c_trans_bit_elem_AVX_64(self):
        self.case = "bit T elem AVX 64"
        self.data = self.data.view(np.float64)
        self.fun = ext.trans_bit_elem_AVX
        self.check = trans_bit_elem

    def test_09d_untrans_bit_elem_scal_64(self):
        self.case = "bit U elem scal 64"
        pre_trans = self.data.view(np.float64)
        self.data = trans_bit_elem(pre_trans)
        self.fun = ext.untrans_bit_elem_scal
        self.check_data = pre_trans

    def test_09e_untrans_bit_elem_SSE_64(self):
        self.case = "bit U elem SSE 64"
        pre_trans = self.data.view(np.float64)
        self.data = trans_bit_elem(pre_trans)
        self.fun = ext.untrans_bit_elem_SSE
        self.check_data = pre_trans

    def test_09f_untrans_bit_elem_AVX_64(self):
        self.case = "bit U elem AVX 64"
        pre_trans = self.data.view(np.float64)
        self.data = trans_bit_elem(pre_trans)
        self.fun = ext.untrans_bit_elem_AVX
        self.check_data = pre_trans

    def test_09g_untrans_bit_elem_AVX_64(self):
        self.case = "bit U elem AVX512 64"
        pre_trans = self.data.view(np.float64)
        self.data = trans_bit_elem(pre_trans)
        self.fun = ext.untrans_bit_elem_AVX512
        self.check_data = pre_trans

    def test_10a_bitshuffle_64(self):
        self.case = "bitshuffle 64"
        self.data = self.data.view(np.float64)
        self.fun = lambda x: ext.bitshuffle(x, BLOCK)

    def test_10b_bitunshuffle_64(self):
        self.case = "bitunshuffle 64"
        pre_trans = self.data.view(np.float64)
        self.data = ext.bitshuffle(pre_trans, BLOCK)
        self.fun = lambda x: ext.bitunshuffle(x, BLOCK)
        self.check_data = pre_trans

    def test_10c_compress_64(self):
        self.case = "compress 64"
        self.data = self.data.view(np.float64)
        self.fun = lambda x: ext.compress_lz4(x, BLOCK)

    def test_10d_decompress_64(self):
        self.case = "decompress 64"
        pre_trans = self.data.view(np.float64)
        self.data = ext.compress_lz4(pre_trans, BLOCK)
        self.fun = lambda x: ext.decompress_lz4(
            x, pre_trans.shape, pre_trans.dtype, BLOCK
        )
        self.check_data = pre_trans

    @unittest.skipUnless(__zstd__, "ZSTD support not included")
    def test_10c_compress_z64(self):
        self.case = "compress zstd  64"
        self.data = self.data.view(np.float64)
        self.fun = lambda x: ext.compress_zstd(x, BLOCK)

    @unittest.skipUnless(__zstd__, "ZSTD support not included")
    def test_10d_decompress_z64(self):
        self.case = "decompress zstd 64"
        pre_trans = self.data.view(np.float64)
        self.data = ext.compress_zstd(pre_trans, BLOCK)
        self.fun = lambda x: ext.decompress_zstd(
            x, pre_trans.shape, pre_trans.dtype, BLOCK
        )
        self.check_data = pre_trans


"""
Commented out to prevent nose from finding them.
class TestDevCases(unittest.TestCase):

    def deactivated_test_trans_byte_bitrow_AVX(self):
        d = np.arange(256, dtype=np.uint32)
        #d = ext.trans_bit_elem(d)
        t = ext.trans_byte_bitrow_AVX(d).view(np.uint8)
        t1 = ext.trans_byte_bitrow_SSE(d).view(np.uint8)
        t.shape = (32, 32)
        t1.shape = (32, 32)
        #print t[:20,:18]
        self.assertTrue(np.all(t == t1))

    def deactivated_test_untrans_bit_elem(self):
        d = np.arange(32, dtype=np.uint16)
        #d = random.randint(0, 2**7, 256).astype(np.uint16)
        d1 = ext.trans_bit_elem(d)
        #print d
        t = ext.untrans_bit_elem_AVX(d1)
        #t1 = ext.untrans_bit_byte_scal(d1)
        #print np.reshape(d1.view(np.uint8), (16, 4))
        #print np.reshape(t1.view(np.uint8), (2, 32))
        #print np.reshape(t2.view(np.uint8), (32, 2))
        #print np.reshape(t.view(np.uint8), (32, 2))

    def deactivated_test_trans_bit_byte(self):
        d = np.arange(16, dtype=np.uint16)
        t = ext.trans_bit_byte_scal(d)
        #print t
        t1 = trans_bit_byte(d)
        #print t1
        self.assertTrue(np.all(t == t1))

    def deactivated_test_trans_byte_bitrow_SSE(self):
        d = np.arange(256, dtype = np.uint8)
        t = ext.trans_byte_bitrow_scal(d)
        #print np.reshape(t, (32, 8))
        t1 = ext.trans_byte_bitrow_SSE(d)
        #print np.reshape(t1, (32, 8))
        self.assertTrue(np.all(t == t1))

    def deactivated_test_trans_byte_elem_SSE(self):
        d = np.empty(16, dtype=([('a', 'u4'), ('b', 'u4'), ('c', 'u4')]))
        d['a'] = np.arange(16) * 1
        d['b'] = np.arange(16) * 2
        d['c'] = np.arange(16) * 3
        #print d.dtype.itemsize
        #print np.reshape(d.view(np.uint8), (16, 12))
        t1 = ext.trans_byte_elem_SSE(d)
        #print np.reshape(t1.view(np.uint8), (12, 16))
        t0 = trans_byte_elem(d)
        #print np.reshape(t0.view(np.uint8), (12, 16))
        self.assertTrue(np.all(t0.view(np.uint8) == t1.view(np.uint8)))

    def deactivated_test_bitshuffle(self):
        d = np.arange(128, dtype=np.uint16)
        t1 = ext.bitshuffle(d)
        #print t1
        t2 = ext.bitunshuffle(t1)
        #print t2
        self.assertTrue(np.all(t2.view(np.uint8) == d.view(np.uint8)))
"""


class TestOddLengths(unittest.TestCase):
    def setUp(self):
        self.reps = 10
        self.nmax = 128 * 8
        # self.nmax = 4 * 8    # XXX
        self.fun = ext.copy
        self.check = lambda x: x

    def test_trans_bit_elem_NEON(self):
        self.fun = ext.trans_bit_elem_NEON
        self.check = trans_bit_elem

    def test_untrans_bit_elem_NEON(self):
        self.fun = lambda x: ext.untrans_bit_elem_NEON(ext.trans_bit_elem(x))
        self.check = lambda x: x

    def test_trans_bit_elem_SSE(self):
        self.fun = ext.trans_bit_elem_SSE
        self.check = trans_bit_elem

    def test_untrans_bit_elem_SSE(self):
        self.fun = lambda x: ext.untrans_bit_elem_SSE(ext.trans_bit_elem(x))
        self.check = lambda x: x

    def test_trans_bit_elem_AVX(self):
        self.fun = ext.trans_bit_elem_AVX
        self.check = trans_bit_elem

    def test_trans_bit_elem_AVX512(self):
        self.fun = ext.trans_bit_elem_AVX512
        self.check = trans_bit_elem

    def test_untrans_bit_elem_AVX(self):
        self.fun = lambda x: ext.untrans_bit_elem_SSE(ext.trans_bit_elem(x))
        self.check = lambda x: x

    def test_untrans_bit_elem_AVX512(self):
        self.fun = lambda x: ext.untrans_bit_elem_SSE(ext.trans_bit_elem(x))
        self.check = lambda x: x

    def test_trans_bit_elem_scal(self):
        self.fun = ext.trans_bit_elem_scal
        self.check = trans_bit_elem

    def test_untrans_bit_elem_scal(self):
        self.fun = lambda x: ext.untrans_bit_elem_scal(ext.trans_bit_elem(x))
        self.check = lambda x: x

    def test_trans_byte_elem_SSE(self):
        self.fun = ext.trans_byte_elem_SSE
        self.check = trans_byte_elem

    def tearDown(self):
        try:
            for dtype in TEST_DTYPES:
                itemsize = np.dtype(dtype).itemsize
                nbyte_max = self.nmax * itemsize
                dbuf = random.randint(0, 255, nbyte_max).astype(np.uint8)
                dbuf = dbuf.view(dtype)
                for ii in range(self.reps):
                    n = random.randint(0, self.nmax // 8, 1)[0] * 8
                    data = dbuf[:n]
                    out = self.fun(data).view(np.uint8)
                    ans = self.check(data).view(np.uint8)
                    self.assertTrue(np.all(out == ans))
        except RuntimeError as err:
            if len(err.args) > 1 and (err.args[1] == -11) and not ext.using_SSE2():
                return
            if len(err.args) > 1 and (err.args[1] == -12) and not ext.using_AVX2():
                return
            if len(err.args) > 1 and (err.args[1] == -13) and not ext.using_NEON():
                return
            if len(err.args) > 1 and (err.args[1] == -14) and not ext.using_AVX512():
                return
            else:
                raise


class TestTransBitElemEquivalence(unittest.TestCase):
    """Verify trans_bit_elem_* matches both the Python reference and the
    explicit 3-pass pipeline across element sizes and remainder lengths."""

    SIZES = [8, 16, 24, 32, 40, 48, 56, 64, 72, 120, 128, 136]
    DTYPES = [
        np.uint8,
        np.uint16,
        np.dtype(b"S3"),
        np.uint32,
        np.uint64,
        np.dtype(b"S12"),
        np.complex128,
    ]

    def _check_isa(self, trans_fn, untrans_fn, available):
        if not available:
            self.skipTest("instruction set not available on this host")
        rng = np.random.RandomState(42)
        for dtype in self.DTYPES:
            itemsize = np.dtype(dtype).itemsize
            for n in self.SIZES:
                raw = rng.randint(0, 256, n * itemsize).astype(np.uint8)
                data = raw.view(dtype)
                out = trans_fn(data).view(np.uint8)
                # Wire-format equivalence with explicit 3-pass scalar pipeline
                p1 = ext.trans_byte_elem_scal(data)
                p2 = ext.trans_bit_byte_scal(p1)
                expected_3pass = ext.trans_bitrow_eight(p2).view(np.uint8)
                self.assertTrue(
                    np.array_equal(out, expected_3pass),
                    f"3-pass mismatch for dtype={dtype}, n={n}",
                )
                # Equivalence with Python reference
                expected_py = trans_bit_elem(data).view(np.uint8)
                self.assertTrue(
                    np.array_equal(out, expected_py),
                    f"Python ref mismatch for dtype={dtype}, n={n}",
                )
                # Roundtrip with untrans_bit_elem
                restored = untrans_fn(out.view(dtype)).view(np.uint8)
                self.assertTrue(
                    np.array_equal(restored, raw),
                    f"Roundtrip mismatch for dtype={dtype}, n={n}",
                )

    def test_scal(self):
        self._check_isa(ext.trans_bit_elem_scal, ext.untrans_bit_elem_scal, True)

    def test_NEON(self):
        self._check_isa(
            ext.trans_bit_elem_NEON, ext.untrans_bit_elem_NEON, ext.using_NEON()
        )

    def test_SSE(self):
        self._check_isa(
            ext.trans_bit_elem_SSE, ext.untrans_bit_elem_SSE, ext.using_SSE2()
        )

    def test_AVX(self):
        self._check_isa(
            ext.trans_bit_elem_AVX, ext.untrans_bit_elem_AVX, ext.using_AVX2()
        )

    def test_AVX512(self):
        self._check_isa(
            ext.trans_bit_elem_AVX512,
            ext.untrans_bit_elem_AVX512,
            ext.using_AVX512(),
        )


class TestBitShuffleCircle(unittest.TestCase):
    """Ensure that final filter is circularly consistent for any data type and
    any length buffer."""

    def test_circle(self):
        nmax = 100000
        reps = 20
        for dtype in TEST_DTYPES:
            itemsize = np.dtype(dtype).itemsize
            nbyte_max = nmax * itemsize
            dbuf = random.randint(0, 255, nbyte_max).astype(np.uint8)
            dbuf = dbuf.view(dtype)
            for ii in range(reps):
                n = random.randint(0, nmax, 1)[0]
                data = dbuf[:n]
                shuff = ext.bitshuffle(data)
                out = ext.bitunshuffle(shuff)
                self.assertTrue(out.dtype is data.dtype)
                self.assertTrue(np.all(data.view(np.uint8) == out.view(np.uint8)))

    def test_circle_with_compression(self):
        nmax = 100000
        reps = 20
        for dtype in TEST_DTYPES:
            itemsize = np.dtype(dtype).itemsize
            nbyte_max = nmax * itemsize
            dbuf = random.randint(0, 255, nbyte_max).astype(np.uint8)
            dbuf = dbuf.view(dtype)
            for ii in range(reps):
                n = random.randint(0, nmax, 1)[0]
                data = dbuf[:n]
                shuff = ext.compress_lz4(data)
                out = ext.decompress_lz4(shuff, data.shape, data.dtype)
                self.assertTrue(out.dtype is data.dtype)
                self.assertTrue(np.all(data.view(np.uint8) == out.view(np.uint8)))

    @unittest.skipUnless(__zstd__, "ZSTD support not included")
    def test_circle_with_zstd_compression(self):
        nmax = 100000
        reps = 20
        for dtype in TEST_DTYPES:
            itemsize = np.dtype(dtype).itemsize
            nbyte_max = nmax * itemsize
            dbuf = random.randint(0, 255, nbyte_max).astype(np.uint8)
            dbuf = dbuf.view(dtype)
            for ii in range(reps):
                n = random.randint(0, nmax, 1)[0]
                data = dbuf[:n]
                shuff = ext.compress_zstd(data)
                out = ext.decompress_zstd(shuff, data.shape, data.dtype)
                self.assertTrue(out.dtype is data.dtype)
                self.assertTrue(np.all(data.view(np.uint8) == out.view(np.uint8)))


class TestUntransWithBuf(unittest.TestCase):
    def test_untrans_with_buf_out_of_place(self):
        for dtype in TEST_DTYPES:
            itemsize = np.dtype(dtype).itemsize
            for n in (8, 16, 24, 128, 1024):
                nbyte = n * itemsize
                raw = random.randint(0, 255, nbyte).astype(np.uint8)
                data = raw.view(dtype)
                shuff = ext.trans_bit_elem(data)
                out = np.empty_like(data)
                tmp = np.empty_like(data)
                res = ext.untrans_bit_elem_with_buf(shuff, out=out, tmp_buf=tmp)
                self.assertTrue(res is out)
                self.assertTrue(np.all(data.view(np.uint8) == out.view(np.uint8)))

    def test_untrans_with_buf_in_place(self):
        for dtype in TEST_DTYPES:
            itemsize = np.dtype(dtype).itemsize
            for n in (8, 16, 24, 128, 1024):
                nbyte = n * itemsize
                raw = random.randint(0, 255, nbyte).astype(np.uint8)
                data = raw.view(dtype)
                shuff = ext.trans_bit_elem(data)
                buf = shuff.copy()
                tmp = np.empty_like(buf)
                res = ext.untrans_bit_elem_with_buf(buf, out=buf, tmp_buf=tmp)
                self.assertTrue(res is buf)
                self.assertTrue(np.all(data.view(np.uint8) == buf.view(np.uint8)))

    def test_untrans_stack_vs_heap_block_sizes_and_errors(self):
        # nbyte == 8192 (<= BSHUF_TARGET_BLOCK_SIZE_B stack buffer fast path)
        data_8k = random.randint(0, 255, 8192).astype(np.uint8)
        shuff_8k = ext.trans_bit_elem(data_8k)
        out_8k = ext.untrans_bit_elem(shuff_8k)
        self.assertTrue(np.all(data_8k == out_8k))

        # nbyte == 16384 (> BSHUF_TARGET_BLOCK_SIZE_B heap path)
        data_16k = random.randint(0, 255, 16384).astype(np.uint8)
        shuff_16k = ext.trans_bit_elem(data_16k)
        out_16k = ext.untrans_bit_elem(shuff_16k)
        self.assertTrue(np.all(data_16k == out_16k))

        # size = 14 (not a multiple of 8) raises RuntimeError with error code -80
        bad_data = random.randint(0, 255, 14).astype(np.uint8)
        with self.assertRaises(RuntimeError) as cm:
            ext.untrans_bit_elem(bad_data)
        self.assertEqual(cm.exception.args[1], -80)

        tmp_bad = np.empty_like(bad_data)
        with self.assertRaises(RuntimeError) as cm:
            ext.untrans_bit_elem_with_buf(bad_data, tmp_buf=tmp_bad)
        self.assertEqual(cm.exception.args[1], -80)

        # Partial slice overlap and shape/dtype validation
        backing = np.zeros(24, dtype=np.uint8)
        arr_slice = backing[:16]
        overlap_slice = backing[8:24]
        valid_tmp = np.empty(16, dtype=np.uint8)
        valid_out = np.empty(16, dtype=np.uint8)

        with self.assertRaises(ValueError):
            ext.untrans_bit_elem_with_buf(
                arr_slice, out=valid_out, tmp_buf=overlap_slice
            )

        with self.assertRaises(ValueError):
            ext.untrans_bit_elem_with_buf(
                valid_out, out=arr_slice, tmp_buf=overlap_slice
            )

        with self.assertRaises(ValueError):
            ext.untrans_bit_elem_with_buf(
                arr_slice, out=overlap_slice, tmp_buf=valid_tmp
            )

        with self.assertRaises(ValueError):
            ext.untrans_bit_elem_with_buf(
                arr_slice, out=np.empty(8, dtype=np.uint16), tmp_buf=valid_tmp
            )

        with self.assertRaises(ValueError):
            ext.untrans_bit_elem_with_buf(
                arr_slice, out=np.empty((2, 8), dtype=np.uint8), tmp_buf=valid_tmp
            )

        # Read-only out and tmp_buf validation
        ro_out = np.empty(16, dtype=np.uint8)
        ro_out.setflags(write=False)
        with self.assertRaises(ValueError):
            ext.untrans_bit_elem_with_buf(arr_slice, out=ro_out, tmp_buf=valid_tmp)

        ro_tmp = np.empty(16, dtype=np.uint8)
        ro_tmp.setflags(write=False)
        with self.assertRaises(ValueError):
            ext.untrans_bit_elem_with_buf(arr_slice, out=valid_out, tmp_buf=ro_tmp)

    def test_untrans_with_buf_unaligned_buffers(self):
        for dtype in TEST_DTYPES:
            itemsize = np.dtype(dtype).itemsize
            for n in (8, 16, 24, 32, 64, 136):
                nbyte = n * itemsize
                raw = random.randint(0, 255, nbyte).astype(np.uint8)
                data = raw.view(dtype)
                shuff_bytes = ext.trans_bit_elem(data).view(np.uint8)
                for offset in range(1, 8):
                    padded_in = np.empty(nbyte + offset, dtype=np.uint8)
                    padded_in[offset : offset + nbyte] = shuff_bytes
                    unaligned_in = padded_in[offset : offset + nbyte].view(dtype)

                    padded_out = np.empty(nbyte + offset, dtype=np.uint8)
                    unaligned_out = padded_out[offset : offset + nbyte].view(dtype)

                    padded_tmp = np.empty(nbyte + offset, dtype=np.uint8)
                    unaligned_tmp = padded_tmp[offset : offset + nbyte]

                    res = ext.untrans_bit_elem_with_buf(
                        unaligned_in, out=unaligned_out, tmp_buf=unaligned_tmp
                    )
                    self.assertTrue(res is unaligned_out)
                    self.assertTrue(
                        np.all(data.view(np.uint8) == unaligned_out.view(np.uint8))
                    )

                    # Also verify in-place unshuffle on a misaligned buffer
                    padded_ip = np.empty(nbyte + offset, dtype=np.uint8)
                    padded_ip[offset : offset + nbyte] = shuff_bytes
                    unaligned_ip = padded_ip[offset : offset + nbyte].view(dtype)
                    res_ip = ext.untrans_bit_elem_with_buf(
                        unaligned_ip, out=unaligned_ip, tmp_buf=unaligned_tmp
                    )
                    self.assertTrue(res_ip is unaligned_ip)
                    self.assertTrue(
                        np.all(data.view(np.uint8) == unaligned_ip.view(np.uint8))
                    )

    def test_untrans_with_buf_empty(self):
        for dtype in TEST_DTYPES:
            empty = np.empty(0, dtype=dtype)
            res = ext.untrans_bit_elem_with_buf(empty)
            self.assertEqual(res.shape, empty.shape)
            self.assertEqual(res.dtype, empty.dtype)

            out = np.empty_like(empty)
            tmp = np.empty(0, dtype=np.uint8)
            res2 = ext.untrans_bit_elem_with_buf(empty, out=out, tmp_buf=tmp)
            self.assertTrue(res2 is out)
            self.assertEqual(res2.size, 0)

            res_ip = ext.untrans_bit_elem_with_buf(empty, out=empty, tmp_buf=tmp)
            self.assertTrue(res_ip is empty)

    def test_untrans_with_buf_docstring(self):
        doc = ext.untrans_bit_elem_with_buf.__doc__
        self.assertIsNotNone(doc)
        self.assertIn("C-contiguous", doc)
        self.assertIn("writeable", doc)
        self.assertIn("overlap", doc)


class TestDecompressBlockReuse(unittest.TestCase):
    def test_decompress_lz4_and_zstd_block_sizes(self):
        compressors = [("lz4", ext.compress_lz4, ext.decompress_lz4)]
        if __zstd__:
            compressors.append(("zstd", ext.compress_zstd, ext.decompress_zstd))

        for name, comp_fn, decomp_fn in compressors:
            for dtype in TEST_DTYPES:
                itemsize = np.dtype(dtype).itemsize
                # Test default block_size=0 (<= 8 KB stack buffer path),
                # small block_size=128 (<= 8 KB stack buffer path),
                # with non-multiple-of-8 element counts (size = 4096 + 24 + 5)
                # exercising full blocks, leftover multiple-of-8 block, and trailing bytes.
                size = 4096 + 24 + 5
                raw = random.randint(0, 255, size * itemsize).astype(np.uint8)
                data = raw.view(dtype)
                for block_size in (0, 128):
                    compressed = comp_fn(data, block_size=block_size)
                    decompressed = decomp_fn(
                        compressed, data.shape, data.dtype, block_size=block_size
                    )
                    self.assertEqual(decompressed.dtype, data.dtype)
                    self.assertTrue(
                        np.all(data.view(np.uint8) == decompressed.view(np.uint8))
                    )

            # Test large block_size = 4096 with np.uint64 (32 KB > 8 KB heap buffer path)
            size_large = 4096 + 24 + 5
            raw_large = random.randint(0, 255, size_large * 8).astype(np.uint8)
            data_large = raw_large.view(np.uint64)
            compressed_large = comp_fn(data_large, block_size=4096)
            decompressed_large = decomp_fn(
                compressed_large,
                data_large.shape,
                data_large.dtype,
                block_size=4096,
            )
            self.assertEqual(decompressed_large.dtype, data_large.dtype)
            self.assertTrue(
                np.all(data_large.view(np.uint8) == decompressed_large.view(np.uint8))
            )

    def test_decompress_lz4_corrupted_header_returns_error(self):
        compressors = [("lz4", ext.compress_lz4, ext.decompress_lz4)]
        if __zstd__:
            compressors.append(("zstd", ext.compress_zstd, ext.decompress_zstd))

        for name, comp_fn, decomp_fn in compressors:
            for n, dtype, block_size in (
                (1000, np.int32, 0),
                (4096, np.int64, 4096),
            ):
                data = np.arange(n, dtype=dtype)
                comp = comp_fn(data, block_size=block_size)

                # Corrupted payload bytes
                corrupted_payload = comp.copy()
                corrupted_payload[8:24] = 255
                with self.assertRaises(RuntimeError):
                    decomp_fn(
                        corrupted_payload,
                        data.shape,
                        data.dtype,
                        block_size=block_size,
                    )

                # Corrupted header block length (0 length)
                corrupted_hdr = comp.copy()
                corrupted_hdr[:4] = 0
                with self.assertRaises(RuntimeError):
                    decomp_fn(
                        corrupted_hdr,
                        data.shape,
                        data.dtype,
                        block_size=block_size,
                    )

                # Corrupted negative header block length (0xFFFFFFFF -> -1)
                corrupted_neg_hdr = comp.copy()
                corrupted_neg_hdr[:4] = 255
                with self.assertRaises(RuntimeError) as cm:
                    decomp_fn(
                        corrupted_neg_hdr,
                        data.shape,
                        data.dtype,
                        block_size=block_size,
                    )
                self.assertEqual(cm.exception.args[1], -91)

    def test_decompress_valid_block_wrong_size_returns_91(self):
        compressors = [("lz4", ext.compress_lz4, ext.decompress_lz4)]
        if __zstd__:
            compressors.append(("zstd", ext.compress_zstd, ext.decompress_zstd))

        for name, comp_fn, decomp_fn in compressors:
            for short_n, expected_n, dtype, block_size in (
                (512, 1024, np.int32, 0),
                (2048, 4096, np.int64, 4096),
            ):
                short_data = np.arange(short_n, dtype=dtype)
                short_comp = comp_fn(short_data, block_size=block_size)
                with self.assertRaises(RuntimeError) as cm:
                    decomp_fn(
                        short_comp,
                        (expected_n,),
                        short_data.dtype,
                        block_size=block_size,
                    )
                self.assertEqual(cm.exception.args[1], -91)

    def test_trans_bit_elem_unaligned_multiword_dtypes(self):
        # Exercises TRANS_ELEM_TYPE with int32_t (12B) and int64_t (16B) on
        # misaligned input buffers (NEON and SSE paths).
        for dtype in (np.dtype("S12"), np.dtype("S16"), np.complex128):
            itemsize = np.dtype(dtype).itemsize
            for n in (8, 24, 64):
                nbyte = n * itemsize
                raw = random.randint(0, 255, nbyte).astype(np.uint8)
                for offset in range(1, 8):
                    padded = np.empty(nbyte + offset, dtype=np.uint8)
                    padded[offset : offset + nbyte] = raw
                    unaligned = padded[offset : offset + nbyte].view(dtype)
                    shuff = ext.trans_bit_elem(unaligned)
                    unshuff = ext.untrans_bit_elem(shuff)
                    self.assertTrue(np.all(unshuff.view(np.uint8) == raw))

    def test_blocked_error_paths_invalid_block_size_and_multiblock_corrupt(self):
        data = np.arange(512, dtype=np.int32)
        with self.assertRaises(RuntimeError) as cm:
            ext.bitshuffle(data, block_size=7)
        self.assertEqual(cm.exception.args[1], -81)

        # Multi-block decompression where all blocks have negative header lengths
        # exercises concurrent error reporting and ioc_destroy cleanup under OpenMP.
        compressors = [("lz4", ext.compress_lz4, ext.decompress_lz4)]
        if __zstd__:
            compressors.append(("zstd", ext.compress_zstd, ext.decompress_zstd))

        for name, comp_fn, decomp_fn in compressors:
            multi = np.arange(1024, dtype=np.int32)
            comp = comp_fn(multi, block_size=128)
            bad = np.full_like(comp, 255)
            with self.assertRaises(RuntimeError) as cm:
                decomp_fn(bad, multi.shape, multi.dtype, block_size=128)
            self.assertEqual(cm.exception.args[1], -91)


@unittest.skipUnless(__zstd__, "ZSTD support not included")
class TestZstdCompression(unittest.TestCase):
    """Focused tests for ZSTD compression/decompression across block shapes,
    compression levels, error handling, and concurrent callers."""

    def test_single_multi_and_partial_blocks(self):
        rng = np.random.default_rng(12345)
        for dtype in [np.uint8, np.int32, np.uint64, np.float64]:
            # 0, <8 (leftover only), single partial block, exact block,
            # multi-block, multi-block + partial + leftover
            for n in [0, 1, 7, 8, 16, 23, 128, 1024, 1029, 4096, 4123]:
                data = rng.integers(
                    0, 255, size=n * np.dtype(dtype).itemsize, dtype=np.uint8
                ).view(dtype)
                comp = ext.compress_zstd(data)
                out = ext.decompress_zstd(comp, data.shape, data.dtype)
                self.assertEqual(out.dtype, data.dtype)
                self.assertTrue(np.array_equal(data.view(np.uint8), out.view(np.uint8)))

    def test_compression_levels(self):
        rng = np.random.default_rng(67890)
        data = rng.integers(0, 1000, size=10000, dtype=np.int64)
        for level in [-2, 0, 1, 3, 9]:
            comp = ext.compress_zstd(data, comp_lvl=level)
            out = ext.decompress_zstd(comp, data.shape, data.dtype)
            self.assertTrue(np.array_equal(data, out))

    def test_corrupted_zstd_payload_raises(self):
        data = np.arange(4096, dtype=np.uint64)
        comp = ext.compress_zstd(data)
        bad = comp.copy()
        # Corrupt the ZSTD frame magic inside block 0 (after 4-byte BE length header).
        bad[4] ^= 0xFF
        bad[5] ^= 0xFF
        with self.assertRaises(RuntimeError) as ctx:
            ext.decompress_zstd(bad, data.shape, data.dtype)
        self.assertLess(ctx.exception.args[1], -1000)

    def test_concurrent_threads(self):
        from concurrent.futures import ThreadPoolExecutor

        def worker(tid):
            rng = np.random.default_rng(1000 + tid)
            n = 8192 + tid * 37
            data = rng.integers(0, 10000, size=n, dtype=np.int64)
            level = [-1, 1, 2, 3, 1, 3, 5, 1][tid % 8]
            for _ in range(10):
                comp = ext.compress_zstd(data, comp_lvl=level)
                out = ext.decompress_zstd(comp, data.shape, data.dtype)
                if not np.array_equal(data, out):
                    raise AssertionError("mismatch in thread %d" % tid)

        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(worker, tid) for tid in range(8)]
            for fut in futures:
                fut.result()


# Python implementations for checking results.


def trans_byte_elem(arr):
    dtype = arr.dtype
    itemsize = dtype.itemsize
    in_buf = arr.flat[:].view(np.uint8)
    nelem = in_buf.size // itemsize
    in_buf = np.reshape(in_buf, (nelem, itemsize))

    out_buf = np.empty((itemsize, nelem), dtype=np.uint8)
    for ii in range(nelem):
        for jj in range(itemsize):
            out_buf[jj, ii] = in_buf[ii, jj]
    return out_buf.flat[:].view(dtype)


def trans_bit_byte(arr):
    n = arr.size
    dtype = arr.dtype
    itemsize = dtype.itemsize
    bits = np.unpackbits(arr.view(np.uint8))
    bits = np.reshape(bits, (n * itemsize, 8))
    # We have to reverse the order of the bits both for unpacking and packing,
    # since we want to call the least significant bit the first bit.
    bits = bits[:, ::-1]
    bits_shuff = (bits.T).copy()
    bits_shuff = np.reshape(bits_shuff, (n * itemsize, 8))
    bits_shuff = bits_shuff[:, ::-1]
    arr_bt = np.packbits(bits_shuff.flat[:])
    return arr_bt.view(dtype)


def trans_bit_elem(arr):
    n = arr.size
    dtype = arr.dtype
    itemsize = dtype.itemsize
    bits = np.unpackbits(arr.view(np.uint8))
    bits = np.reshape(bits, (n * itemsize, 8))
    # We have to reverse the order of the bits both for unpacking and packing,
    # since we want to call the least significant bit the first bit.
    bits = bits[:, ::-1].copy()
    bits = np.reshape(bits, (n, itemsize * 8))
    bits_shuff = (bits.T).copy()
    bits_shuff = np.reshape(bits_shuff, (n * itemsize, 8))
    bits_shuff = bits_shuff[:, ::-1]
    arr_bt = np.packbits(bits_shuff.flat[:])
    return arr_bt.view(dtype)


class TestMisalignedBuffers(unittest.TestCase):
    def test_misaligned_roundtrip(self):
        rng = np.random.default_rng(42)
        dtypes = [
            np.dtype("u1"),
            np.dtype("u2"),
            np.dtype("V3"),
            np.dtype("u4"),
            np.dtype("V6"),
            np.dtype("u8"),
            np.dtype("V12"),
            np.dtype("c16"),
            np.dtype("V24"),
        ]
        sizes = [0, 1, 7, 8, 16, 24, 32, 135, 256]
        for dt in dtypes:
            itemsize = dt.itemsize
            for n in sizes:
                nbytes = n * itemsize
                for offset in (0, 1, 2, 3, 5, 7, 8, 15):
                    raw = rng.integers(0, 256, size=nbytes + 32, dtype=np.uint8)
                    arr = raw[offset : offset + nbytes].view(dt)
                    shuf = ext.bitshuffle(arr)
                    unshuf = ext.bitunshuffle(shuf)
                    np.testing.assert_array_equal(
                        arr.view(np.uint8), unshuf.view(np.uint8)
                    )
                    comp = ext.compress_lz4(arr)
                    decomp = ext.decompress_lz4(comp, arr.shape, dt)
                    np.testing.assert_array_equal(
                        arr.view(np.uint8), decomp.view(np.uint8)
                    )


@unittest.skipUnless(ext.using_NEON(), "NEON not available")
class TestNeonDifferential(unittest.TestCase):
    _DTYPES = TEST_DTYPES + [
        np.bool_,
        np.int8,
        np.int16,
        np.float16,
        np.complex64,
        b"S10",
    ]
    _KERNEL_PAIRS = (
        (ext.trans_bit_byte_NEON, ext.trans_bit_byte_scal),
        (ext.trans_bit_elem_NEON, ext.trans_bit_elem_scal),
        (ext.shuffle_bit_eightelem_NEON, ext.shuffle_bit_eightelem_scal),
        (ext.untrans_bit_elem_NEON, ext.untrans_bit_elem_scal),
    )

    def _assert_matches_scalar(self, arr, kernel_pairs=None, msg_suffix=""):
        pairs = self._KERNEL_PAIRS if kernel_pairs is None else kernel_pairs
        for neon_fn, scal_fn in pairs:
            out_neon = neon_fn(arr).view(np.uint8)
            out_scal = scal_fn(arr).view(np.uint8)
            self.assertTrue(
                np.array_equal(out_neon, out_scal),
                msg=(
                    f"{neon_fn.__name__} != {scal_fn.__name__} "
                    f"for dtype={arr.dtype} size={arr.size}{msg_suffix}"
                ),
            )

    def test_dtypes_match_scalar(self):
        rng = np.random.RandomState(0x5EED0001)
        counts = [8 * k for k in range(1, 17)]
        for dtype in self._DTYPES:
            itemsize = np.dtype(dtype).itemsize
            for count in counts:
                raw = rng.randint(0, 256, count * itemsize, dtype=np.uint8)
                self._assert_matches_scalar(raw.view(dtype))

    def test_remainder_boundaries(self):
        rng = np.random.RandomState(0x5EED0002)
        sizes = list(range(8, 137, 8)) + [8192, 8200, 8208, 8216]
        for size in sizes:
            arr = rng.randint(0, 256, size, dtype=np.uint8)
            self._assert_matches_scalar(arr)

    def test_unaligned_input(self):
        rng = np.random.RandomState(0x5EED0003)
        full_dtypes = (
            np.uint8,
            np.uint16,
            b"S3",
            np.uint32,
            b"S6",
            np.uint64,
        )
        bit_pairs = (
            (ext.trans_bit_byte_NEON, ext.trans_bit_byte_scal),
            (ext.shuffle_bit_eightelem_NEON, ext.shuffle_bit_eightelem_scal),
        )
        groups = (
            (full_dtypes, self._KERNEL_PAIRS),
            ((b"S12", np.complex128, b"S24"), bit_pairs),
        )
        for dtypes, kernel_pairs in groups:
            for dtype in dtypes:
                dt = np.dtype(dtype)
                itemsize = dt.itemsize
                alignment = dt.alignment
                for count in (8, 16, 24, 72, 136):
                    nbytes = count * itemsize
                    buf = rng.randint(0, 256, nbytes + 16, dtype=np.uint8)
                    for off in range(1, 8):
                        arr = buf[off : off + nbytes].view(dtype)
                        if alignment > 1 and off % alignment != 0:
                            self.assertFalse(arr.flags["ALIGNED"])
                        self._assert_matches_scalar(
                            arr,
                            kernel_pairs=kernel_pairs,
                            msg_suffix=f" off={off}",
                        )

    def test_roundtrip_api(self):
        import bitshuffle

        rng = np.random.RandomState(0x5EED0004)
        odd_counts = (1, 3, 7, 9, 15, 17, 63, 65, 129, 513, 1029, 8195)
        for dtype in self._DTYPES:
            itemsize = np.dtype(dtype).itemsize
            for count in odd_counts:
                arr = rng.randint(0, 256, count * itemsize, dtype=np.uint8).view(dtype)
                unshuf = bitshuffle.bitunshuffle(bitshuffle.bitshuffle(arr))
                self.assertEqual(unshuf.dtype, arr.dtype)
                self.assertTrue(
                    np.array_equal(unshuf.view(np.uint8), arr.view(np.uint8)),
                    msg=f"bitshuffle roundtrip failed for dtype={dtype} count={count}",
                )
                comp = bitshuffle.compress_lz4(arr)
                decomp = bitshuffle.decompress_lz4(comp, arr.shape, arr.dtype)
                self.assertEqual(decomp.dtype, arr.dtype)
                self.assertTrue(
                    np.array_equal(decomp.view(np.uint8), arr.view(np.uint8)),
                    msg=f"lz4 roundtrip failed for dtype={dtype} count={count}",
                )


class TestGoldenWireFormat(unittest.TestCase):
    GOLDEN = {
        1: (
            "5e2712e9c444837db0d7f0541233a155baa2d3eefa4de5a609edf4f5f2aa19cd",
            "cc1ffb4a429be6a0163a80213569427a2cc779e57f122f6c30d9505451af5c6e",
        ),
        2: (
            "46168a187c1f4060dacf31f97088e753da9a8a4f1eb6a85a297353a4c3c6f400",
            "e9d96f07cfced5b883304da6cda04ba8cc99698c592a36773a74fc29dd12aa5c",
        ),
        3: (
            "cd302c4a6bba685a3a27bfcb327e6160530ee9bd8e342f78f5ee50eeba3c7b6b",
            "d9fb8a0e9421e657190ef2336c29dcfc51c9da8285ab022ab0705eb97e9ef1f0",
        ),
        4: (
            "1085031fe02715599f29e2df227cb3a61627435aa36da070a759f65a078e6b0c",
            "6e7d9f4d2c0da22acedd704074d4506c843891e79c0686f4e579abde2bc77724",
        ),
        6: (
            "7587006d96a6af61e5137cf8b775a5c564fae452f2a40ab91d9396c5170f2fe5",
            "9b61a41331a921d6eaa2f4601543b7c2739f945f95e180044b847bfaa3c7012e",
        ),
        8: (
            "361ba4f63713c5235e2fc9e04cc45293e65d4c6078ef8a4787d5f8014e146817",
            "11ffacfd803d475a492a6ac028ef0ec0738075f69c7d08d5aa54c27fa417fc42",
        ),
        12: (
            "d21e7f6cc5807002b9f0ec78aa6c9d1ce43d0389e7035bbbea8c220122ec702f",
            "23bda51391486c887d08af85f1fd212f2d751941054f587bc1e02085e0a975be",
        ),
        16: (
            "7369ba92ac6640a7b46f224f9f45e52e0d3dea39cc8fdcc15ce2839517af5543",
            "19b2a1541671af9e48935bc65587f8ee52082ba2c386c710f86c86ffea20ddfb",
        ),
        24: (
            "bef6dd62af139ae112e6f872f5b424a3de3d539b9951c536bf5eb8149009f00e",
            "3674b37909073c3c811cbbb668a4e2d9716c327807362ab95e01f87609e21a76",
        ),
    }

    def test_golden_digests(self):
        import hashlib
        import sys
        import bitshuffle

        self.assertEqual(len(self.GOLDEN), 9)
        buf = np.random.RandomState(0xB17540FF).randint(0, 256, 8208, dtype=np.uint8)
        dtype_map = {
            1: np.uint8,
            2: np.uint16,
            3: b"S3",
            4: np.uint32,
            6: b"S6",
            8: np.uint64,
            12: b"S12",
            16: b"S16",
            24: b"S24",
        }
        for elem_size, (exp_shuf, exp_lz4) in self.GOLDEN.items():
            arr = buf.view(dtype_map[elem_size])
            got_shuf = hashlib.sha256(bitshuffle.bitshuffle(arr).tobytes()).hexdigest()
            self.assertEqual(
                got_shuf,
                exp_shuf,
                msg=f"bitshuffle digest mismatch for elem_size={elem_size}",
            )
            # Vendored lz4/lz4.c hashes native-endian 32-bit words without
            # LZ4_STATIC_LINKING_ONLY_ENDIANNESS_INDEPENDENT_OUTPUT.
            if sys.byteorder == "little":
                got_lz4 = hashlib.sha256(
                    bitshuffle.compress_lz4(arr).tobytes()
                ).hexdigest()
                self.assertEqual(
                    got_lz4,
                    exp_lz4,
                    msg=f"compress_lz4 digest mismatch for elem_size={elem_size}",
                )


class TestEncodeBufferReuse(unittest.TestCase):
    def _make_data(self, nelem, elem_size):
        rng = np.random.default_rng(42 + nelem + elem_size)
        raw = rng.integers(0, 256, size=nelem * elem_size, dtype=np.uint8)
        return raw.view(np.dtype((np.void, elem_size)))

    def test_trans_bit_elem_with_buf_sizes_and_elem_sizes(self):
        # Small (< 8192 B), exact 8 KB boundary (8192 B), large (> 8192 B)
        cases = [
            (8, 1),
            (64, 3),
            (64, 5),
            (64, 6),
            (64, 7),
            (1024, 8),  # exact 8192 B
            (2048, 4),  # exact 8192 B
            (512, 16),  # exact 8192 B, hierarchical byte transpose
            (680, 12),  # 8160 B, elem_size > 8 && elem_size % 4 == 0
            (344, 24),  # 8256 B (> 8192 B), elem_size > 8 && elem_size % 4 == 0
            (2048, 8),  # 16384 B (> 8192 B)
        ]
        for nelem, elem_size in cases:
            arr = self._make_data(nelem, elem_size)
            expected = ext.trans_bit_elem(arr)

            # Default out and tmp_buf
            out_default = ext.trans_bit_elem_with_buf(arr)
            self.assertTrue(
                np.array_equal(out_default.view(np.uint8), expected.view(np.uint8)),
                f"mismatch for nelem={nelem}, elem_size={elem_size}",
            )

            # Reused out and tmp_buf
            out = np.empty_like(arr)
            tmp_buf = np.empty(arr.nbytes + 64, dtype=np.uint8)
            res = ext.trans_bit_elem_with_buf(arr, out=out, tmp_buf=tmp_buf)
            self.assertIs(res, out)
            self.assertTrue(
                np.array_equal(out.view(np.uint8), expected.view(np.uint8)),
                f"reused buf mismatch for nelem={nelem}, elem_size={elem_size}",
            )

    def test_trans_bit_elem_with_buf_zero_size(self):
        arr = np.empty(0, dtype=np.uint64)
        out = np.empty(0, dtype=np.uint64)
        tmp_buf = np.empty(0, dtype=np.uint8)
        res = ext.trans_bit_elem_with_buf(arr, out=out, tmp_buf=tmp_buf)
        self.assertIs(res, out)
        self.assertEqual(res.size, 0)

    def test_trans_bit_elem_with_buf_aliasing_and_alignment_constraints(self):
        arr = self._make_data(128, 8)
        out = np.empty_like(arr)
        tmp_buf = np.empty(arr.nbytes, dtype=np.uint8)

        # in == out must be rejected
        with self.assertRaises(ValueError):
            ext.trans_bit_elem_with_buf(arr, out=arr, tmp_buf=tmp_buf)

        # Partial overlap between arr and out must be rejected
        backing = np.zeros(arr.nbytes + 16, dtype=np.uint8)
        arr_ov = backing[: arr.nbytes].view(arr.dtype)
        out_ov = backing[8 : 8 + arr.nbytes].view(arr.dtype)
        with self.assertRaises(ValueError):
            ext.trans_bit_elem_with_buf(arr_ov, out=out_ov, tmp_buf=tmp_buf)

        # tmp_buf overlapping arr or out must be rejected
        with self.assertRaises(ValueError):
            ext.trans_bit_elem_with_buf(arr, out=out, tmp_buf=arr.view(np.uint8))
        with self.assertRaises(ValueError):
            ext.trans_bit_elem_with_buf(arr, out=out, tmp_buf=out.view(np.uint8))

        # Misaligned out or tmp_buf (non-8-byte aligned) must be rejected
        unaligned_raw = np.zeros(arr.nbytes + 16, dtype=np.uint8)
        offset = 1 if (unaligned_raw.ctypes.data % 8 == 0) else 0
        misaligned_u8 = unaligned_raw[offset : offset + arr.nbytes]
        self.assertNotEqual(misaligned_u8.ctypes.data % 8, 0)

        with self.assertRaises(ValueError):
            ext.trans_bit_elem_with_buf(
                arr, out=misaligned_u8.view(arr.dtype), tmp_buf=tmp_buf
            )
        with self.assertRaises(ValueError):
            ext.trans_bit_elem_with_buf(arr, out=out, tmp_buf=misaligned_u8)

    def test_compress_lz4_and_bitshuffle_misaligned_and_boundary_roundtrip(self):
        cases = [
            (0, 8, 0),
            (13, 8, 0),  # < 8192 B, includes leftover < 8
            (67, 3, 0),  # odd elem_size
            (1024, 8, 0),  # exact 8192 B
            (512, 16, 0),  # exact 8192 B, elem_size > 8
            (680, 12, 0),  # 8160 B, elem_size=12
            (2048, 8, 2048),  # > 8192 B single block (16384 B)
            (50000, 8, 0),  # multi-block
            (10000, 12, 0),  # multi-block odd elem_size > 8
        ]
        for nelem, elem_size, block_size in cases:
            arr = self._make_data(nelem, elem_size)
            shuf = ext.bitshuffle(arr, block_size=block_size)
            unshuf = ext.bitunshuffle(shuf, block_size=block_size)
            self.assertTrue(np.array_equal(unshuf.view(np.uint8), arr.view(np.uint8)))

            comp = ext.compress_lz4(arr, block_size=block_size)
            decomp = ext.decompress_lz4(
                comp, arr.shape, arr.dtype, block_size=block_size
            )
            self.assertTrue(np.array_equal(decomp.view(np.uint8), arr.view(np.uint8)))

            if hasattr(ext, "compress_zstd"):
                zcomp = ext.compress_zstd(arr, block_size=block_size)
                zdecomp = ext.decompress_zstd(
                    zcomp, arr.shape, arr.dtype, block_size=block_size
                )
                self.assertTrue(
                    np.array_equal(zdecomp.view(np.uint8), arr.view(np.uint8))
                )

        # Misaligned input buffer for bitshuffle / compress_lz4
        raw = np.arange(8256 + 15, dtype=np.uint8)
        for off in (1, 3, 7):
            mis_arr = raw[off : off + 8256].view(np.uint64)
            comp = ext.compress_lz4(mis_arr)
            decomp = ext.decompress_lz4(comp, mis_arr.shape, mis_arr.dtype)
            self.assertTrue(np.array_equal(decomp, mis_arr))


if __name__ == "__main__":
    unittest.main()
