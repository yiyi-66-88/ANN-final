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
        const size_t BLOCK_SIZE = 2048;

        for (int iter = 0; iter < 4; ++iter) {
            std::fill(counts.begin(), counts.end(), 0);
            std::fill(new_centroids.begin(), new_centroids.end(), 0.0f);

            for (size_t b = 0; b < base_number; b += BLOCK_SIZE) {
                size_t end_b = (b + BLOCK_SIZE < base_number) ? (b + BLOCK_SIZE) : base_number;
                
                for (size_t i = b; i < end_b; i += 4) {
                    const float* sub_vec = base + i * vecdim + m * sub_dim;
                    
                    float32x4_t v0 = vld1q_f32(sub_vec + 0);
                    float32x4_t v1 = vld1q_f32(sub_vec + 4);
                    float32x4_t v2 = vld1q_f32(sub_vec + 8);

                    float min_dist = std::numeric_limits<float>::max();
                    size_t best_k = 0;

                    for (size_t k = 0; k < K; k += 4) {
                        const float* c0 = centroids + (k + 0) * sub_dim;
                        const float* c1 = centroids + (k + 1) * sub_dim;
                        const float* c2 = centroids + (k + 2) * sub_dim;
                        const float* c3 = centroids + (k + 3) * sub_dim;

                        float32x4_t d0_0 = vsubq_f32(v0, vld1q_f32(c0 + 0));
                        float32x4_t d0_1 = vsubq_f32(v1, vld1q_f32(c0 + 4));
                        float32x4_t d0_2 = vsubq_f32(v2, vld1q_f32(c0 + 8));
                        float32x4_t acc0 = vmulq_f32(d0_0, d0_0);
                        acc0 = vfmaq_f32(acc0, d0_1, d0_1);
                        acc0 = vfmaq_f32(acc0, d0_2, d0_2);

                        float32x4_t d1_0 = vsubq_f32(v0, vld1q_f32(c1 + 0));
                        float32x4_t d1_1 = vsubq_f32(v1, vld1q_f32(c1 + 4));
                        float32x4_t d1_2 = vsubq_f32(v2, vld1q_f32(c1 + 8));
                        float32x4_t acc1 = vmulq_f32(d1_0, d1_0);
                        acc1 = vfmaq_f32(acc1, d1_1, d1_1);
                        acc1 = vfmaq_f32(acc1, d1_2, d1_2);

                        float32x4_t d2_0 = vsubq_f32(v0, vld1q_f32(c2 + 0));
                        float32x4_t d2_1 = vsubq_f32(v1, vld1q_f32(c2 + 4));
                        float32x4_t d2_2 = vsubq_f32(v2, vld1q_f32(c2 + 8));
                        float32x4_t acc2 = vmulq_f32(d2_0, d2_0);
                        acc2 = vfmaq_f32(acc2, d2_1, d2_1);
                        acc2 = vfmaq_f32(acc2, d2_2, d2_2);

                        float32x4_t d3_0 = vsubq_f32(v0, vld1q_f32(c3 + 0));
                        float32x4_t d3_1 = vsubq_f32(v1, vld1q_f32(c3 + 4));
                        float32x4_t d3_2 = vsubq_f32(v2, vld1q_f32(c3 + 8));
                        float32x4_t acc3 = vmulq_f32(d3_0, d3_0);
                        acc3 = vfmaq_f32(acc3, d3_1, d3_1);
                        acc3 = vfmaq_f32(acc3, d3_2, d3_2);

                        float dist0 = vaddvq_f32(acc0);
                        float dist1 = vaddvq_f32(acc1);
                        float dist2 = vaddvq_f32(acc2);
                        float dist3 = vaddvq_f32(acc3);

                        if (dist0 < min_dist) { min_dist = dist0; best_k = k + 0; }
                        if (dist1 < min_dist) { min_dist = dist1; best_k = k + 1; }
                        if (dist2 < min_dist) { min_dist = dist2; best_k = k + 2; }
                        if (dist3 < min_dist) { min_dist = dist3; best_k = k + 3; }
                    }

                    for (size_t d = 0; d < sub_dim; ++d) new_centroids[best_k * sub_dim + d] += sub_vec[d];
                    counts[best_k]++;
                }
            }

            for (size_t k = 0; k < K; ++k) {
                if (counts[k] > 0) {
                    for (size_t d = 0; d < sub_dim; ++d) {
                        centroids[k * sub_dim + d] = new_centroids[k * sub_dim + d] / counts[k];
                    }
                }
            }
        }

        for (size_t b = 0; b < base_number; b += BLOCK_SIZE) {
            size_t end_b = (b + BLOCK_SIZE < base_number) ? (b + BLOCK_SIZE) : base_number;
            
            for (size_t i = b; i < end_b; ++i) {
                const float* sub_vec = base + i * vecdim + m * sub_dim;
                
                float32x4_t v0 = vld1q_f32(sub_vec + 0);
                float32x4_t v1 = vld1q_f32(sub_vec + 4);
                float32x4_t v2 = vld1q_f32(sub_vec + 8);

                float min_dist = std::numeric_limits<float>::max();
                size_t best_k = 0;

                for (size_t k = 0; k < K; k += 4) {
                    const float* c0 = centroids + (k + 0) * sub_dim;
                    const float* c1 = centroids + (k + 1) * sub_dim;
                    const float* c2 = centroids + (k + 2) * sub_dim;
                    const float* c3 = centroids + (k + 3) * sub_dim;

                    float32x4_t d0_0 = vsubq_f32(v0, vld1q_f32(c0 + 0));
                    float32x4_t d0_1 = vsubq_f32(v1, vld1q_f32(c0 + 4));
                    float32x4_t d0_2 = vsubq_f32(v2, vld1q_f32(c0 + 8));
                    float32x4_t acc0 = vmulq_f32(d0_0, d0_0);
                    acc0 = vfmaq_f32(acc0, d0_1, d0_1);
                    acc0 = vfmaq_f32(acc0, d0_2, d0_2);

                    float32x4_t d1_0 = vsubq_f32(v0, vld1q_f32(c1 + 0));
                    float32x4_t d1_1 = vsubq_f32(v1, vld1q_f32(c1 + 4));
                    float32x4_t d1_2 = vsubq_f32(v2, vld1q_f32(c1 + 8));
                    float32x4_t acc1 = vmulq_f32(d1_0, d1_0);
                    acc1 = vfmaq_f32(acc1, d1_1, d1_1);
                    acc1 = vfmaq_f32(acc1, d1_2, d1_2);

                    float32x4_t d2_0 = vsubq_f32(v0, vld1q_f32(c2 + 0));
                    float32x4_t d2_1 = vsubq_f32(v1, vld1q_f32(c2 + 4));
                    float32x4_t d2_2 = vsubq_f32(v2, vld1q_f32(c2 + 8));
                    float32x4_t acc2 = vmulq_f32(d2_0, d2_0);
                    acc2 = vfmaq_f32(acc2, d2_1, d2_1);
                    acc2 = vfmaq_f32(acc2, d2_2, d2_2);

                    float32x4_t d3_0 = vsubq_f32(v0, vld1q_f32(c3 + 0));
                    float32x4_t d3_1 = vsubq_f32(v1, vld1q_f32(c3 + 4));
                    float32x4_t d3_2 = vsubq_f32(v2, vld1q_f32(c3 + 8));
                    float32x4_t acc3 = vmulq_f32(d3_0, d3_0);
                    acc3 = vfmaq_f32(acc3, d3_1, d3_1);
                    acc3 = vfmaq_f32(acc3, d3_2, d3_2);

                    float dist0 = vaddvq_f32(acc0);
                    float dist1 = vaddvq_f32(acc1);
                    float dist2 = vaddvq_f32(acc2);
                    float dist3 = vaddvq_f32(acc3);

                    if (dist0 < min_dist) { min_dist = dist0; best_k = k + 0; }
                    if (dist1 < min_dist) { min_dist = dist1; best_k = k + 1; }
                    if (dist2 < min_dist) { min_dist = dist2; best_k = k + 2; }
                    if (dist3 < min_dist) { min_dist = dist3; best_k = k + 3; }
                }
                g_pq_base[i * M + m] = static_cast<uint8_t>(best_k);
            }
        }
    }
}

struct CoarseResultU32 {
    uint32_t dist; uint32_t id;
    bool operator<(const CoarseResultU32& other) const { return dist < other.dist; }
};

struct FineResult {
    float dist; uint32_t id;
    bool operator<(const FineResult& other) const { return dist < other.dist; }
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
    float min_lut_val = std::numeric_limits<float>::max();
    float max_lut_val = std::numeric_limits<float>::lowest();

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
            
            float v0 = -vaddvq_f32(dp0);
            float v1 = -vaddvq_f32(dp1);
            float v2 = -vaddvq_f32(dp2);
            float v3 = -vaddvq_f32(dp3);

            lut[m][j + 0] = v0; lut[m][j + 1] = v1; lut[m][j + 2] = v2; lut[m][j + 3] = v3;
            
            if (v0 < min_lut_val) min_lut_val = v0; if (v0 > max_lut_val) max_lut_val = v0;
            if (v1 < min_lut_val) min_lut_val = v1; if (v1 > max_lut_val) max_lut_val = v1;
            if (v2 < min_lut_val) min_lut_val = v2; if (v2 > max_lut_val) max_lut_val = v2;
            if (v3 < min_lut_val) min_lut_val = v3; if (v3 > max_lut_val) max_lut_val = v3;
        }
    }

    uint8_t lut_u8[M][K];
    float scale = (max_lut_val - min_lut_val == 0.0f) ? 1.0f : 255.0f / (max_lut_val - min_lut_val);
    for (size_t m = 0; m < M; ++m) {
        for (size_t j = 0; j < K; ++j) {
            lut_u8[m][j] = static_cast<uint8_t>((lut[m][j] - min_lut_val) * scale);
        }
    }

    size_t actual_p = (p < 600) ? 600 : p;
    std::priority_queue<CoarseResultU32> coarse_heap;
    uint32_t coarse_threshold = std::numeric_limits<uint32_t>::max();

    size_t i = 0;
    for (; i + 7 < base_number; i += 8) {
        const uint8_t* c0 = g_pq_base + i * M;
        const uint8_t* c1 = g_pq_base + (i + 1) * M;
        const uint8_t* c2 = g_pq_base + (i + 2) * M;
        const uint8_t* c3 = g_pq_base + (i + 3) * M;
        const uint8_t* c4 = g_pq_base + (i + 4) * M;
        const uint8_t* c5 = g_pq_base + (i + 5) * M;
        const uint8_t* c6 = g_pq_base + (i + 6) * M;
        const uint8_t* c7 = g_pq_base + (i + 7) * M;

        uint32_t d0 = lut_u8[0][c0[0]] + lut_u8[1][c0[1]] + lut_u8[2][c0[2]] + lut_u8[3][c0[3]] + lut_u8[4][c0[4]] + lut_u8[5][c0[5]] + lut_u8[6][c0[6]] + lut_u8[7][c0[7]];
        uint32_t d1 = lut_u8[0][c1[0]] + lut_u8[1][c1[1]] + lut_u8[2][c1[2]] + lut_u8[3][c1[3]] + lut_u8[4][c1[4]] + lut_u8[5][c1[5]] + lut_u8[6][c1[6]] + lut_u8[7][c1[7]];
        uint32_t d2 = lut_u8[0][c2[0]] + lut_u8[1][c2[1]] + lut_u8[2][c2[2]] + lut_u8[3][c2[3]] + lut_u8[4][c2[4]] + lut_u8[5][c2[5]] + lut_u8[6][c2[6]] + lut_u8[7][c2[7]];
        uint32_t d3 = lut_u8[0][c3[0]] + lut_u8[1][c3[1]] + lut_u8[2][c3[2]] + lut_u8[3][c3[3]] + lut_u8[4][c3[4]] + lut_u8[5][c3[5]] + lut_u8[6][c3[6]] + lut_u8[7][c3[7]];
        uint32_t d4 = lut_u8[0][c4[0]] + lut_u8[1][c4[1]] + lut_u8[2][c4[2]] + lut_u8[3][c4[3]] + lut_u8[4][c4[4]] + lut_u8[5][c4[5]] + lut_u8[6][c4[6]] + lut_u8[7][c4[7]];
        uint32_t d5 = lut_u8[0][c5[0]] + lut_u8[1][c5[1]] + lut_u8[2][c5[2]] + lut_u8[3][c5[3]] + lut_u8[4][c5[4]] + lut_u8[5][c5[5]] + lut_u8[6][c5[6]] + lut_u8[7][c5[7]];
        uint32_t d6 = lut_u8[0][c6[0]] + lut_u8[1][c6[1]] + lut_u8[2][c6[2]] + lut_u8[3][c6[3]] + lut_u8[4][c6[4]] + lut_u8[5][c6[5]] + lut_u8[6][c6[6]] + lut_u8[7][c6[7]];
        uint32_t d7 = lut_u8[0][c7[0]] + lut_u8[1][c7[1]] + lut_u8[2][c7[2]] + lut_u8[3][c7[3]] + lut_u8[4][c7[4]] + lut_u8[5][c7[5]] + lut_u8[6][c7[6]] + lut_u8[7][c7[7]];

        if (d0 < coarse_threshold) { coarse_heap.push({d0, (uint32_t)(i + 0)}); if (coarse_heap.size() > actual_p) coarse_heap.pop(); if (coarse_heap.size() == actual_p) coarse_threshold = coarse_heap.top().dist; }
        if (d1 < coarse_threshold) { coarse_heap.push({d1, (uint32_t)(i + 1)}); if (coarse_heap.size() > actual_p) coarse_heap.pop(); if (coarse_heap.size() == actual_p) coarse_threshold = coarse_heap.top().dist; }
        if (d2 < coarse_threshold) { coarse_heap.push({d2, (uint32_t)(i + 2)}); if (coarse_heap.size() > actual_p) coarse_heap.pop(); if (coarse_heap.size() == actual_p) coarse_threshold = coarse_heap.top().dist; }
        if (d3 < coarse_threshold) { coarse_heap.push({d3, (uint32_t)(i + 3)}); if (coarse_heap.size() > actual_p) coarse_heap.pop(); if (coarse_heap.size() == actual_p) coarse_threshold = coarse_heap.top().dist; }
        if (d4 < coarse_threshold) { coarse_heap.push({d4, (uint32_t)(i + 4)}); if (coarse_heap.size() > actual_p) coarse_heap.pop(); if (coarse_heap.size() == actual_p) coarse_threshold = coarse_heap.top().dist; }
        if (d5 < coarse_threshold) { coarse_heap.push({d5, (uint32_t)(i + 5)}); if (coarse_heap.size() > actual_p) coarse_heap.pop(); if (coarse_heap.size() == actual_p) coarse_threshold = coarse_heap.top().dist; }
        if (d6 < coarse_threshold) { coarse_heap.push({d6, (uint32_t)(i + 6)}); if (coarse_heap.size() > actual_p) coarse_heap.pop(); if (coarse_heap.size() == actual_p) coarse_threshold = coarse_heap.top().dist; }
        if (d7 < coarse_threshold) { coarse_heap.push({d7, (uint32_t)(i + 7)}); if (coarse_heap.size() > actual_p) coarse_heap.pop(); if (coarse_heap.size() == actual_p) coarse_threshold = coarse_heap.top().dist; }
    }

    for (; i < base_number; ++i) {
        const uint8_t* c = g_pq_base + i * M;
        uint32_t d = lut_u8[0][c[0]] + lut_u8[1][c[1]] + lut_u8[2][c[2]] + lut_u8[3][c[3]] + lut_u8[4][c[4]] + lut_u8[5][c[5]] + lut_u8[6][c[6]] + lut_u8[7][c[7]];
        if (d < coarse_threshold) {
            coarse_heap.push({d, (uint32_t)i});
            if (coarse_heap.size() > actual_p) coarse_heap.pop();
            if (coarse_heap.size() == actual_p) coarse_threshold = coarse_heap.top().dist;
        }
    }

    std::vector<uint32_t> cand; 
    cand.reserve(actual_p);
    while (!coarse_heap.empty()) { cand.push_back(coarse_heap.top().id); coarse_heap.pop(); }

    std::priority_queue<FineResult> fine_heap;
    float current_threshold = std::numeric_limits<float>::max();

    const simd8float32 q_v[12] = { 
        simd8float32(query), simd8float32(query+8), simd8float32(query+16), simd8float32(query+24),
        simd8float32(query+32), simd8float32(query+40), simd8float32(query+48), simd8float32(query+56),
        simd8float32(query+64), simd8float32(query+72), simd8float32(query+80), simd8float32(query+88)
    };

    for (size_t c = 0; c < cand.size(); ++c) {
        uint32_t id = cand[c];
        if (c + 1 < cand.size()) {
            __builtin_prefetch(base + cand[c + 1] * 96, 0, 3);
        }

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
        
        if (fine_heap.size() < k) {
            fine_heap.push({dist, id});
            if (fine_heap.size() == k) current_threshold = fine_heap.top().dist;
        } else if (dist < current_threshold) {
            fine_heap.pop();
            fine_heap.push({dist, id});
            current_threshold = fine_heap.top().dist;
        }
    }

    std::priority_queue<std::pair<float, uint32_t>> res;
    while (!fine_heap.empty()) {
        res.emplace(fine_heap.top().dist, fine_heap.top().id);
        fine_heap.pop();
    }
    return res;
}