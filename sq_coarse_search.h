#pragma once
#include <cstdint>
#include <cstddef>
#include <queue>
#include <vector>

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

    std::priority_queue<std::pair<float, uint32_t>> res_queue;
    return res_queue; 
}