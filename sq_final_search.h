#pragma once
#include <cstdint>
#include <cstddef>
#include <queue>
#include <vector>
#include "wrapper.h"

static uint8_t* g_sq_base = nullptr;
static float* g_mins = nullptr;
static float* g_scales = nullptr;

inline void global_quantize_base(const float* __restrict base, size_t base_number, size_t vecdim) 
{
    if (!g_sq_base) {
        g_sq_base = new uint8_t[base_number * vecdim];
        g_mins = new float[vecdim];
        g_scales = new float[vecdim];

        for (size_t j = 0; j < vecdim; ++j) {
            float min_v = base[j];
            float max_v = base[j];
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
                float val = base[i * vecdim + j];
                g_sq_base[i * vecdim + j] = static_cast<uint8_t>((val - g_mins[j]) * g_scales[j]);
            }
        }
    }
}

struct CoarseResult {
    float dist;
    uint32_t id;
    bool operator<(const CoarseResult& other) const {
        return dist < other.dist;
    }
};

struct FineResult {
    float dist;
    uint32_t id;
    bool operator<(const FineResult& other) const {
        return dist < other.dist;
    }
};

inline std::priority_queue<std::pair<float, uint32_t>> sq_search_two_stage(
    const float* __restrict base, 
    const float* __restrict query, 
    size_t base_number, 
    size_t vecdim, 
    size_t k, 
    size_t p) 
{
    global_quantize_base(base, base_number, vecdim);

    std::vector<float> q_prime(vecdim);
    for (size_t j = 0; j < vecdim; ++j) {
        q_prime[j] = query[j] / g_scales[j];
    }

    std::priority_queue<CoarseResult> coarse_heap;

    for (size_t i = 0; i < base_number; ++i) {
        float dp = 0.0f;
        const uint8_t* b_quant = g_sq_base + i * vecdim; 
        
        for (size_t j = 0; j < vecdim; ++j) {
            dp += q_prime[j] * static_cast<float>(b_quant[j]);
        }
        
        float proxy_dist = -dp;

        if (coarse_heap.size() < p) {
            coarse_heap.push({proxy_dist, static_cast<uint32_t>(i)});
        } else if (proxy_dist < coarse_heap.top().dist) {
            coarse_heap.pop();
            coarse_heap.push({proxy_dist, static_cast<uint32_t>(i)});
        }
    }

    std::vector<uint32_t> candidates;
    candidates.reserve(p);
    while (!coarse_heap.empty()) {
        candidates.push_back(coarse_heap.top().id);
        coarse_heap.pop();
    }

    std::priority_queue<FineResult> fine_heap;

    if (vecdim == 96) {
        const simd8float32 q0(query + 0);   const simd8float32 q1(query + 8);
        const simd8float32 q2(query + 16);  const simd8float32 q3(query + 24);
        const simd8float32 q4(query + 32);  const simd8float32 q5(query + 40);
        const simd8float32 q6(query + 48);  const simd8float32 q7(query + 56);
        const simd8float32 q8(query + 64);  const simd8float32 q9(query + 72);
        const simd8float32 q10(query + 80); const simd8float32 q11(query + 88);

        for (uint32_t id : candidates) {
            const float* __restrict b = base + id * 96;
            
            simd8float32 s0, s1, s2, s3;
            s0.zero(); s1.zero(); s2.zero(); s3.zero();

            s0 = s0 + simd8float32(b + 0)  * q0;
            s1 = s1 + simd8float32(b + 8)  * q1;
            s2 = s2 + simd8float32(b + 16) * q2;
            s3 = s3 + simd8float32(b + 24) * q3;

            s0 = s0 + simd8float32(b + 32) * q4;
            s1 = s1 + simd8float32(b + 40) * q5;
            s2 = s2 + simd8float32(b + 48) * q6;
            s3 = s3 + simd8float32(b + 56) * q7;

            s0 = s0 + simd8float32(b + 64) * q8;
            s1 = s1 + simd8float32(b + 72) * q9;
            s2 = s2 + simd8float32(b + 80) * q10;
            s3 = s3 + simd8float32(b + 88) * q11;

            float distance = 1.0f - (s0 + s1 + s2 + s3).horizontal_sum();

            if (fine_heap.size() < k) {
                fine_heap.push({distance, id});
            } else if (distance < fine_heap.top().dist) {
                fine_heap.pop();
                fine_heap.push({distance, id});
            }
        }
    } else {
        size_t simd_chunks = vecdim / 8;
        std::vector<simd8float32> query_simd(simd_chunks);
        for (size_t j = 0; j < simd_chunks; ++j) {
            query_simd[j] = simd8float32(query + j * 8);
        }

        for (uint32_t id : candidates) {
            simd8float32 vec_sum;
            vec_sum.zero();
            const float* __restrict b = base + id * vecdim;
            
            for (size_t j = 0; j < simd_chunks; ++j) {
                vec_sum = vec_sum + simd8float32(b + j * 8) * query_simd[j];
            }

            float distance = vec_sum.horizontal_sum();

            for (size_t j = simd_chunks * 8; j < vecdim; ++j) {
                distance += b[j] * query[j];
            }

            distance = 1.0f - distance;

            if (fine_heap.size() < k) {
                fine_heap.push({distance, id});
            } else if (distance < fine_heap.top().dist) {
                fine_heap.pop();
                fine_heap.push({distance, id});
            }
        }
    }

    std::priority_queue<std::pair<float, uint32_t>> res_queue;
    while (!fine_heap.empty()) {
        res_queue.emplace(fine_heap.top().dist, fine_heap.top().id);
        fine_heap.pop();
    }
    
    return res_queue;
}