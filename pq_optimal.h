#pragma once
#include <cstdint>
#include <cstddef>
#include <vector>
#include <limits>
#include <cmath>
#include <queue>
#include <arm_neon.h>
#include "wrapper.h"

static uint8_t* g_pq_base = nullptr;
static float* g_codebooks = nullptr;

inline void lazy_init_pq(const float* __restrict base, size_t base_number, size_t vecdim) {
    if (g_pq_base) return;

    const size_t M = 8;
    const size_t K = 256;
    const size_t sub_dim = vecdim / M; 
    
    g_pq_base = new uint8_t[base_number * M];
    g_codebooks = new float[M * K * sub_dim];

    for (size_t m = 0; m < M; ++m) {
        float* centroids = g_codebooks + m * K * sub_dim;
        for (size_t k = 0; k < K; ++k) {
            size_t rand_idx = (k * 131) % base_number;
            for (size_t d = 0; d < sub_dim; ++d) {
                centroids[k * sub_dim + d] = base[rand_idx * vecdim + m * sub_dim + d];
            }
        }

        std::vector<size_t> counts(K, 0);
        std::vector<float> new_centroids(K * sub_dim, 0.0f);

        for (int iter = 0; iter < 15; ++iter) {
            std::fill(counts.begin(), counts.end(), 0);
            std::fill(new_centroids.begin(), new_centroids.end(), 0.0f);

            for (size_t i = 0; i < base_number; ++i) {
                const float* sub_vec = base + i * vecdim + m * sub_dim;
                float min_dist = std::numeric_limits<float>::max();
                size_t best_k = 0;

                for (size_t k = 0; k < K; ++k) {
                    const float* c = centroids + k * sub_dim;
                    float32x4_t diff0 = vsubq_f32(vld1q_f32(sub_vec + 0), vld1q_f32(c + 0));
                    float32x4_t diff1 = vsubq_f32(vld1q_f32(sub_vec + 4), vld1q_f32(c + 4));
                    float32x4_t diff2 = vsubq_f32(vld1q_f32(sub_vec + 8), vld1q_f32(c + 8));
                    
                    float32x4_t acc = vmulq_f32(diff0, diff0);
                    acc = vfmaq_f32(acc, diff1, diff1);
                    acc = vfmaq_f32(acc, diff2, diff2);

                    float dist = vaddvq_f32(acc);

                    if (dist < min_dist) {
                        min_dist = dist;
                        best_k = k;
                    }
                }

                if (iter == 14) g_pq_base[i * M + m] = static_cast<uint8_t>(best_k);
                for (size_t d = 0; d < sub_dim; ++d) new_centroids[best_k * sub_dim + d] += sub_vec[d];
                counts[best_k]++;
            }

            for (size_t k = 0; k < K; ++k) {
                if (counts[k] > 0) {
                    for (size_t d = 0; d < sub_dim; ++d) {
                        centroids[k * sub_dim + d] = new_centroids[k * sub_dim + d] / counts[k];
                    }
                }
            }
        }
    }
}

struct CoarseResult {
    float dist; uint32_t id;
    bool operator<(const CoarseResult& other) const { return dist < other.dist; }
};

inline std::priority_queue<std::pair<float, uint32_t>> pq_search_two_stage(
    const float* __restrict base, 
    const float* __restrict query, 
    size_t base_number, 
    size_t vecdim, 
    size_t k, 
    size_t p) 
{
    lazy_init_pq(base, base_number, vecdim);

    const size_t M = 8;
    const size_t K = 256;
    const size_t sub_dim = vecdim / M;

    float lut[M][K];
    for (size_t m = 0; m < M; ++m) {
        const float* q_sub = query + m * sub_dim;
        const float* centroids = g_codebooks + m * K * sub_dim;
        
        float32x4_t qv0 = vld1q_f32(q_sub + 0);
        float32x4_t qv1 = vld1q_f32(q_sub + 4);
        float32x4_t qv2 = vld1q_f32(q_sub + 8);

        for (size_t j = 0; j < K; j += 4) {
            const float* c0 = centroids + (j + 0) * sub_dim;
            const float* c1 = centroids + (j + 1) * sub_dim;
            const float* c2 = centroids + (j + 2) * sub_dim;
            const float* c3 = centroids + (j + 3) * sub_dim;
            
            float32x4_t dp0 = vmulq_f32(qv0, vld1q_f32(c0 + 0));
            float32x4_t dp1 = vmulq_f32(qv0, vld1q_f32(c1 + 0));
            float32x4_t dp2 = vmulq_f32(qv0, vld1q_f32(c2 + 0));
            float32x4_t dp3 = vmulq_f32(qv0, vld1q_f32(c3 + 0));
            
            dp0 = vfmaq_f32(dp0, qv1, vld1q_f32(c0 + 4));
            dp1 = vfmaq_f32(dp1, qv1, vld1q_f32(c1 + 4));
            dp2 = vfmaq_f32(dp2, qv1, vld1q_f32(c2 + 4));
            dp3 = vfmaq_f32(dp3, qv1, vld1q_f32(c3 + 4));
            
            dp0 = vfmaq_f32(dp0, qv2, vld1q_f32(c0 + 8));
            dp1 = vfmaq_f32(dp1, qv2, vld1q_f32(c1 + 8));
            dp2 = vfmaq_f32(dp2, qv2, vld1q_f32(c2 + 8));
            dp3 = vfmaq_f32(dp3, qv2, vld1q_f32(c3 + 8));
            
            lut[m][j + 0] = vaddvq_f32(dp0);
            lut[m][j + 1] = vaddvq_f32(dp1);
            lut[m][j + 2] = vaddvq_f32(dp2);
            lut[m][j + 3] = vaddvq_f32(dp3);
        }
    }

    std::priority_queue<CoarseResult> coarse_heap;
    for (size_t i = 0; i < base_number; ++i) {
        const uint8_t* codes = g_pq_base + i * M;
        float score = lut[0][codes[0]] + lut[1][codes[1]] + lut[2][codes[2]] + lut[3][codes[3]] +
                      lut[4][codes[4]] + lut[5][codes[5]] + lut[6][codes[6]] + lut[7][codes[7]];
        float dist = -score;
        if (coarse_heap.size() < p) {
            coarse_heap.push({dist, (uint32_t)i});
        } else if (dist < coarse_heap.top().dist) {
            coarse_heap.pop();
            coarse_heap.push({dist, (uint32_t)i});
        }
    }

    std::vector<uint32_t> cand; 
    cand.reserve(p);
    while (!coarse_heap.empty()) { cand.push_back(coarse_heap.top().id); coarse_heap.pop(); }

    std::priority_queue<std::pair<float, uint32_t>> res;
    const simd8float32 q_v[12] = { 
        simd8float32(query), simd8float32(query+8), simd8float32(query+16), simd8float32(query+24),
        simd8float32(query+32), simd8float32(query+40), simd8float32(query+48), simd8float32(query+56),
        simd8float32(query+64), simd8float32(query+72), simd8float32(query+80), simd8float32(query+88)
    };

    for (uint32_t id : cand) {
        const float* b = base + id * 96;
        simd8float32 s0, s1, s2, s3; 
        s0.zero(); s1.zero(); s2.zero(); s3.zero();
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