// B12: a lossless 12-bit form of BF16 matrices (Mistral 5's BF16 projections and head), decoded by the skinny GEMM
// as it stages its weights (and into a BF16 copy for longer steps). A matrix [N, K] (K a multiple of 256) is stored
// as records of 256 values of a row, [N, K / 256] records of B12_REC = 400 bytes:
//   bytes   0 ..  16  the table: the record's distinct high bytes (sign and the exponent's upper 7 bits) in
//                     ascending order, unused entries repeating the first;
//   two halves h of 128 positions at 16 + 192 h: 128 low bytes (BF16 bits 0-7: the exponent's lowest bit and the
//                     mantissa), then 64 bytes of 4-bit codes (the even position in the low nibble), each the
//                     index of the position's high byte in the table.
// Positions are in MMA fragment order: position q = 32 t + 4 c + j of half h holds value k = 128 h + 16 c + 2 t +
// (j & 1) + 8 (j >> 1), the four values B fragment lane t takes from the 16 values of sub-step c. A lane's 32
// low bytes (16 code bytes) of a half are contiguous, and so is each half with the table before the first.
// A record with more than 16 distinct high bytes (or a high byte 0xFF) is an exception: its table's last byte is
// 0xFF, its first four hold an index i (u32), and its 256 values are BF16 in a side area at [i * 256, i * 256 + 256)
// (in order); its codes and low bytes are unused.
#pragma once

#include <cstdint>

constexpr int B12_BLOCK = 256, B12_REC = 400, B12_TABLE = 0, B12_HALF = 192, B12_CODES = 128;

// Byte offset of half h (its low bytes; its codes follow at + B12_CODES).
__host__ __device__ constexpr int b12_half(int h) { return 16 + B12_HALF * h; }

// The value (k within the record) at position q of half h.
__host__ __device__ constexpr int b12_k(int h, int q) { return 128 * h + ((q >> 2) & 7) * 16 + ((q >> 5) & 3) * 2 + (q & 1) + ((q >> 1) & 1) * 8; }

__device__ __forceinline__ bool b12_exception(uint32_t table_w) { return (table_w >> 24) == 0xffu; }

// Four positions 4 i .. 4 i + 3 (one lane, one sub-step): low bytes `lo` (byte j: position 4 i + j), codes `c`
// (nibble j), the record's table t (16 bytes) -> BF16 pairs (values 2 t4, 2 t4 + 1) and (2 t4 + 8, 2 t4 + 9) of the
// sub-step's 16.
__device__ __forceinline__ void b12_decode4(uint32_t lo, uint32_t c, uint4 t, uint32_t& p0, uint32_t& p1) {
    const uint32_t s = c & 0x7777u;
    const uint32_t h0 = __byte_perm(t.x, t.y, s);  // entries 0-7
    const uint32_t h1 = __byte_perm(t.z, t.w, s);  // entries 8-15
    // Byte j from h1 where code j has bit 3: selector nibble j = j + 4 bit3.
    const uint32_t hb = __byte_perm(h0, h1, 0x3210u | ((c >> 1) & 0x4444u));
    p0 = __byte_perm(lo, hb, 0x5140u);
    p1 = __byte_perm(lo, hb, 0x7362u);
}

// The raw bytes of the 16 values of sub-step c of half h of the record at rp (global memory, read-only path): the lanes'
// low-byte words in lo.x .. lo.w, their codes in the halves of cc.
__device__ __forceinline__ void b12_fetch16(const uint8_t* rp, int h, int c, uint4& lo, uint2& cc) {
    const uint8_t* l = rp + b12_half(h) + 4 * c;
    const uint8_t* q = rp + b12_half(h) + B12_CODES + 2 * c;
    lo = make_uint4(__ldg(reinterpret_cast<const unsigned int*>(l)), __ldg(reinterpret_cast<const unsigned int*>(l + 32)),
                    __ldg(reinterpret_cast<const unsigned int*>(l + 64)), __ldg(reinterpret_cast<const unsigned int*>(l + 96)));
    cc = make_uint2((uint32_t)__ldg(reinterpret_cast<const unsigned short*>(q)) | (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(q + 16)) << 16,
                    (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(q + 32)) | (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(q + 48)) << 16);
}

// b12_fetch16's bytes decoded: the 16 values in order (out[i]: values 2 i, 2 i + 1 of the 16).
__device__ __forceinline__ void b12_decode16(uint4 lo, uint2 cc, uint4 t, uint32_t out[8]) {
    b12_decode4(lo.x, cc.x, t, out[0], out[4]);
    b12_decode4(lo.y, cc.x >> 16, t, out[1], out[5]);
    b12_decode4(lo.z, cc.y, t, out[2], out[6]);
    b12_decode4(lo.w, cc.y >> 16, t, out[3], out[7]);
}
