#pragma once
#include <cstdint>
#include <cstddef>
#include <queue>
#include <vector>
#include <arm_neon.h>
#include "wrapper.h"

static uint8_t* g_sq_base = nullptr;
static float* g_mins = nullptr;
static float* g_scales = nullptr;

inline void global_quantize_base(const float* __restrict base, size_t base_number, size_t vecdim) {
    if (!g_sq_base) {
        g_sq_base = (uint8_t*)aligned_alloc(64, base_number * vecdim);
        g_mins = new float[vecdim];
        g_scales = new float[vecdim];
        for (size_t j = 0; j < vecdim; ++j) {
            float min_v = base[j], max_v = base[j];
            for (size_t i = 1; i < base_number; ++i) {
                float v = base[i * vecdim + j];
                if (v < min_v) min_v = v;
                if (v > max_v) max_v = v;
            }
            g_mins[j] = min_v;
            float range = max_v - min_v;
            g_scales[j] = (range == 0.0f) ? 1.0f : (255.0f / range);
        }
        for (size_t i = 0; i < base_number; ++i) {
            for (size_t j = 0; j < vecdim; ++j) {
                g_sq_base[i * vecdim + j] = static_cast<uint8_t>((base[i * vecdim + j] - g_mins[j]) * g_scales[j]);
            }
        }
    }
}

struct CoarseResult {
    int32_t dist; uint32_t id;
    bool operator<(const CoarseResult& other) const { return dist < other.dist; }
};

inline std::priority_queue<std::pair<float, uint32_t>> sq_search_two_stage(
    const float* __restrict base, const float* __restrict query, 
    size_t base_number, size_t vecdim, size_t k, size_t p) 
{
    global_quantize_base(base, base_number, vecdim);

    int16_t q_quant[256] __attribute__((aligned(64)));
    float q_prime[256];
    float max_abs = 0.0f;
    for (size_t j = 0; j < vecdim; ++j) {
        q_prime[j] = query[j] / g_scales[j];
        if (std::abs(q_prime[j]) > max_abs) max_abs = std::abs(q_prime[j]);
    }
    float q_scale = (max_abs == 0.0f) ? 1.0f : (32767.0f / max_abs);
    for (size_t j = 0; j < vecdim; ++j) q_quant[j] = static_cast<int16_t>(q_prime[j] * q_scale);

    std::priority_queue<CoarseResult> coarse_heap;
    const uint8_t* __restrict sq_ptr = (const uint8_t*)__builtin_assume_aligned(g_sq_base, 64);

    size_t i = 0;
    for (; i + 1 < base_number; i += 2) {
        const uint8_t* b0 = sq_ptr + i * vecdim;
        const uint8_t* b1 = sq_ptr + (i + 1) * vecdim;
        int32x4_t acc0 = vdupq_n_s32(0);
        int32x4_t acc1 = vdupq_n_s32(0);

        for (size_t j = 0; j < vecdim; j += 8) {
            int16x8_t q_vec = vld1q_s16(q_quant + j);
            
            uint16x8_t b0_u16 = vmovl_u8(vld1_u8(b0 + j));
            int16x8_t b0_s16 = vreinterpretq_s16_u16(b0_u16);
            acc0 = vmlal_s16(acc0, vget_low_s16(b0_s16), vget_low_s16(q_vec));
            acc0 = vmlal_s16(acc0, vget_high_s16(b0_s16), vget_high_s16(q_vec));

            uint16x8_t b1_u16 = vmovl_u8(vld1_u8(b1 + j));
            int16x8_t b1_s16 = vreinterpretq_s16_u16(b1_u16);
            acc1 = vmlal_s16(acc1, vget_low_s16(b1_s16), vget_low_s16(q_vec));
            acc1 = vmlal_s16(acc1, vget_high_s16(b1_s16), vget_high_s16(q_vec));
        }

        int32_t d0 = -(vaddvq_s32(acc0));
        int32_t d1 = -(vaddvq_s32(acc1));

        if (coarse_heap.size() < p) {
            coarse_heap.push({d0, (uint32_t)i});
            coarse_heap.push({d1, (uint32_t)(i + 1)});
        } else {
            if (d0 < coarse_heap.top().dist) { coarse_heap.pop(); coarse_heap.push({d0, (uint32_t)i}); }
            if (d1 < coarse_heap.top().dist) { coarse_heap.pop(); coarse_heap.push({d1, (uint32_t)(i + 1)}); }
        }
    }

    for (; i < base_number; ++i) {
        const uint8_t* b = sq_ptr + i * vecdim;
        int32x4_t acc = vdupq_n_s32(0);
        for (size_t j = 0; j < vecdim; j += 8) {
            int16x8_t q_vec = vld1q_s16(q_quant + j);
            uint16x8_t b_u16 = vmovl_u8(vld1_u8(b + j));
            int16x8_t b_s16 = vreinterpretq_s16_u16(b_u16);
            acc = vmlal_s16(acc, vget_low_s16(b_s16), vget_low_s16(q_vec));
            acc = vmlal_s16(acc, vget_high_s16(b_s16), vget_high_s16(q_vec));
        }
        int32_t d = -(vaddvq_s32(acc));
        if (coarse_heap.size() < p) coarse_heap.push({d, (uint32_t)i});
        else if (d < coarse_heap.top().dist) { coarse_heap.pop(); coarse_heap.push({d, (uint32_t)i}); }
    }

    std::vector<uint32_t> cand; cand.reserve(p);
    while (!coarse_heap.empty()) { cand.push_back(coarse_heap.top().id); coarse_heap.pop(); }

    std::priority_queue<std::pair<float, uint32_t>> res;
    const simd8float32 q_v[12] = { 
        simd8float32(query), simd8float32(query+8), simd8float32(query+16), simd8float32(query+24),
        simd8float32(query+32), simd8float32(query+40), simd8float32(query+48), simd8float32(query+56),
        simd8float32(query+64), simd8float32(query+72), simd8float32(query+80), simd8float32(query+88)
    };

    for (uint32_t id : cand) {
        const float* b = base + id * 96;
        simd8float32 s0, s1, s2, s3; s0.zero(); s1.zero(); s2.zero(); s3.zero();
        s0 = s0 + simd8float32(b + 0) * q_v[0];   s1 = s1 + simd8float32(b + 8) * q_v[1];
        s2 = s2 + simd8float32(b + 16) * q_v[2]; s3 = s3 + simd8float32(b + 24) * q_v[3];
        s0 = s0 + simd8float32(b + 32) * q_v[4]; s1 = s1 + simd8float32(b + 40) * q_v[5];
        s2 = s2 + simd8float32(b + 48) * q_v[6]; s3 = s3 + simd8float32(b + 56) * q_v[7];
        s0 = s0 + simd8float32(b + 64) * q_v[8]; s1 = s1 + simd8float32(b + 72) * q_v[9];
        s2 = s2 + simd8float32(b + 80) * q_v[10];s3 = s3 + simd8float32(b + 88) * q_v[11];
        float dist = 1.0f - (s0 + s1 + s2 + s3).horizontal_sum();
        if (res.size() < k) res.push({dist, id});
        else if (dist < res.top().first) { res.pop(); res.push({dist, id}); }
    }
    return res;
}