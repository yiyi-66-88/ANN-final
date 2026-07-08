#pragma once
#include <cstdint>
#include <cstddef>
#include <vector>
#include <limits>
#include <cmath>
#include <queue>
#include <pthread.h>
#include <arm_neon.h>
#include "wrapper.h"

static uint8_t* g_pq_base = nullptr;
static float* g_codebooks = nullptr;

struct EncodeArgs {
    const float* base;
    size_t base_number;
    size_t vecdim;
    size_t m;
};

inline void* encode_thread_func(void* arg) {
    EncodeArgs* args = (EncodeArgs*)arg;
    size_t m = args->m;
    size_t base_number = args->base_number;
    size_t vecdim = args->vecdim;
    const float* base = args->base;

    const size_t K = 256;
    const size_t M = 8;
    const size_t sub_dim = vecdim / M;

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
            g_pq_base[m * base_number + i] = static_cast<uint8_t>(best_k);
        }
    }
    return nullptr;
}

inline void lazy_init_pq(const float* __restrict base, size_t base_number, size_t vecdim) {
    if (g_pq_base) return;

    const size_t M = 8;
    const size_t K = 256;
    const size_t sub_dim = vecdim / M; 
    
    g_pq_base = new uint8_t[base_number * M];
    g_codebooks = new float[M * K * sub_dim];

    pthread_t threads[8];
    EncodeArgs args[8];

    for (size_t m = 0; m < M; ++m) {
        args[m] = {base, base_number, vecdim, m};
        pthread_create(&threads[m], nullptr, encode_thread_func, &args[m]);
    }

    for (size_t m = 0; m < M; ++m) {
        pthread_join(threads[m], nullptr);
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

inline std::priority_queue<FineResult> pq_search_two_stage(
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

    const uint8_t* c0 = g_pq_base + 0 * base_number;
    const uint8_t* c1 = g_pq_base + 1 * base_number;
    const uint8_t* c2 = g_pq_base + 2 * base_number;
    const uint8_t* c3 = g_pq_base + 3 * base_number;
    const uint8_t* c4 = g_pq_base + 4 * base_number;
    const uint8_t* c5 = g_pq_base + 5 * base_number;
    const uint8_t* c6 = g_pq_base + 6 * base_number;
    const uint8_t* c7 = g_pq_base + 7 * base_number;

    const uint8_t* l0 = lut_u8[0]; const uint8_t* l1 = lut_u8[1];
    const uint8_t* l2 = lut_u8[2]; const uint8_t* l3 = lut_u8[3];
    const uint8_t* l4 = lut_u8[4]; const uint8_t* l5 = lut_u8[5];
    const uint8_t* l6 = lut_u8[6]; const uint8_t* l7 = lut_u8[7];

    size_t i = 0;
    for (; i + 15 < base_number; i += 16) {
        uint32_t d0 = l0[c0[i+0]] + l1[c1[i+0]] + l2[c2[i+0]] + l3[c3[i+0]] + l4[c4[i+0]] + l5[c5[i+0]] + l6[c6[i+0]] + l7[c7[i+0]];
        uint32_t d1 = l0[c0[i+1]] + l1[c1[i+1]] + l2[c2[i+1]] + l3[c3[i+1]] + l4[c4[i+1]] + l5[c5[i+1]] + l6[c6[i+1]] + l7[c7[i+1]];
        uint32_t d2 = l0[c0[i+2]] + l1[c1[i+2]] + l2[c2[i+2]] + l3[c3[i+2]] + l4[c4[i+2]] + l5[c5[i+2]] + l6[c6[i+2]] + l7[c7[i+2]];
        uint32_t d3 = l0[c0[i+3]] + l1[c1[i+3]] + l2[c2[i+3]] + l3[c3[i+3]] + l4[c4[i+3]] + l5[c5[i+3]] + l6[c6[i+3]] + l7[c7[i+3]];
        uint32_t d4 = l0[c0[i+4]] + l1[c1[i+4]] + l2[c2[i+4]] + l3[c3[i+4]] + l4[c4[i+4]] + l5[c5[i+4]] + l6[c6[i+4]] + l7[c7[i+4]];
        uint32_t d5 = l0[c0[i+5]] + l1[c1[i+5]] + l2[c2[i+5]] + l3[c3[i+5]] + l4[c4[i+5]] + l5[c5[i+5]] + l6[c6[i+5]] + l7[c7[i+5]];
        uint32_t d6 = l0[c0[i+6]] + l1[c1[i+6]] + l2[c2[i+6]] + l3[c3[i+6]] + l4[c4[i+6]] + l5[c5[i+6]] + l6[c6[i+6]] + l7[c7[i+6]];
        uint32_t d7 = l0[c0[i+7]] + l1[c1[i+7]] + l2[c2[i+7]] + l3[c3[i+7]] + l4[c4[i+7]] + l5[c5[i+7]] + l6[c6[i+7]] + l7[c7[i+7]];
        uint32_t d8 = l0[c0[i+8]] + l1[c1[i+8]] + l2[c2[i+8]] + l3[c3[i+8]] + l4[c4[i+8]] + l5[c5[i+8]] + l6[c6[i+8]] + l7[c7[i+8]];
        uint32_t d9 = l0[c0[i+9]] + l1[c1[i+9]] + l2[c2[i+9]] + l3[c3[i+9]] + l4[c4[i+9]] + l5[c5[i+9]] + l6[c6[i+9]] + l7[c7[i+9]];
        uint32_t d10 = l0[c0[i+10]] + l1[c1[i+10]] + l2[c2[i+10]] + l3[c3[i+10]] + l4[c4[i+10]] + l5[c5[i+10]] + l6[c6[i+10]] + l7[c7[i+10]];
        uint32_t d11 = l0[c0[i+11]] + l1[c1[i+11]] + l2[c2[i+11]] + l3[c3[i+11]] + l4[c4[i+11]] + l5[c5[i+11]] + l6[c6[i+11]] + l7[c7[i+11]];
        uint32_t d12 = l0[c0[i+12]] + l1[c1[i+12]] + l2[c2[i+12]] + l3[c3[i+12]] + l4[c4[i+12]] + l5[c5[i+12]] + l6[c6[i+12]] + l7[c7[i+12]];
        uint32_t d13 = l0[c0[i+13]] + l1[c1[i+13]] + l2[c2[i+13]] + l3[c3[i+13]] + l4[c4[i+13]] + l5[c5[i+13]] + l6[c6[i+13]] + l7[c7[i+13]];
        uint32_t d14 = l0[c0[i+14]] + l1[c1[i+14]] + l2[c2[i+14]] + l3[c3[i+14]] + l4[c4[i+14]] + l5[c5[i+14]] + l6[c6[i+14]] + l7[c7[i+14]];
        uint32_t d15 = l0[c0[i+15]] + l1[c1[i+15]] + l2[c2[i+15]] + l3[c3[i+15]] + l4[c4[i+15]] + l5[c5[i+15]] + l6[c6[i+15]] + l7[c7[i+15]];

        if (d0 < coarse_threshold) { coarse_heap.push({d0, (uint32_t)(i + 0)}); if (coarse_heap.size() > actual_p) coarse_heap.pop(); if (coarse_heap.size() == actual_p) coarse_threshold = coarse_heap.top().dist; }
        if (d1 < coarse_threshold) { coarse_heap.push({d1, (uint32_t)(i + 1)}); if (coarse_heap.size() > actual_p) coarse_heap.pop(); if (coarse_heap.size() == actual_p) coarse_threshold = coarse_heap.top().dist; }
        if (d2 < coarse_threshold) { coarse_heap.push({d2, (uint32_t)(i + 2)}); if (coarse_heap.size() > actual_p) coarse_heap.pop(); if (coarse_heap.size() == actual_p) coarse_threshold = coarse_heap.top().dist; }
        if (d3 < coarse_threshold) { coarse_heap.push({d3, (uint32_t)(i + 3)}); if (coarse_heap.size() > actual_p) coarse_heap.pop(); if (coarse_heap.size() == actual_p) coarse_threshold = coarse_heap.top().dist; }
        if (d4 < coarse_threshold) { coarse_heap.push({d4, (uint32_t)(i + 4)}); if (coarse_heap.size() > actual_p) coarse_heap.pop(); if (coarse_heap.size() == actual_p) coarse_threshold = coarse_heap.top().dist; }
        if (d5 < coarse_threshold) { coarse_heap.push({d5, (uint32_t)(i + 5)}); if (coarse_heap.size() > actual_p) coarse_heap.pop(); if (coarse_heap.size() == actual_p) coarse_threshold = coarse_heap.top().dist; }
        if (d6 < coarse_threshold) { coarse_heap.push({d6, (uint32_t)(i + 6)}); if (coarse_heap.size() > actual_p) coarse_heap.pop(); if (coarse_heap.size() == actual_p) coarse_threshold = coarse_heap.top().dist; }
        if (d7 < coarse_threshold) { coarse_heap.push({d7, (uint32_t)(i + 7)}); if (coarse_heap.size() > actual_p) coarse_heap.pop(); if (coarse_heap.size() == actual_p) coarse_threshold = coarse_heap.top().dist; }
        if (d8 < coarse_threshold) { coarse_heap.push({d8, (uint32_t)(i + 8)}); if (coarse_heap.size() > actual_p) coarse_heap.pop(); if (coarse_heap.size() == actual_p) coarse_threshold = coarse_heap.top().dist; }
        if (d9 < coarse_threshold) { coarse_heap.push({d9, (uint32_t)(i + 9)}); if (coarse_heap.size() > actual_p) coarse_heap.pop(); if (coarse_heap.size() == actual_p) coarse_threshold = coarse_heap.top().dist; }
        if (d10 < coarse_threshold) { coarse_heap.push({d10, (uint32_t)(i + 10)}); if (coarse_heap.size() > actual_p) coarse_heap.pop(); if (coarse_heap.size() == actual_p) coarse_threshold = coarse_heap.top().dist; }
        if (d11 < coarse_threshold) { coarse_heap.push({d11, (uint32_t)(i + 11)}); if (coarse_heap.size() > actual_p) coarse_heap.pop(); if (coarse_heap.size() == actual_p) coarse_threshold = coarse_heap.top().dist; }
        if (d12 < coarse_threshold) { coarse_heap.push({d12, (uint32_t)(i + 12)}); if (coarse_heap.size() > actual_p) coarse_heap.pop(); if (coarse_heap.size() == actual_p) coarse_threshold = coarse_heap.top().dist; }
        if (d13 < coarse_threshold) { coarse_heap.push({d13, (uint32_t)(i + 13)}); if (coarse_heap.size() > actual_p) coarse_heap.pop(); if (coarse_heap.size() == actual_p) coarse_threshold = coarse_heap.top().dist; }
        if (d14 < coarse_threshold) { coarse_heap.push({d14, (uint32_t)(i + 14)}); if (coarse_heap.size() > actual_p) coarse_heap.pop(); if (coarse_heap.size() == actual_p) coarse_threshold = coarse_heap.top().dist; }
        if (d15 < coarse_threshold) { coarse_heap.push({d15, (uint32_t)(i + 15)}); if (coarse_heap.size() > actual_p) coarse_heap.pop(); if (coarse_heap.size() == actual_p) coarse_threshold = coarse_heap.top().dist; }
    }

    for (; i < base_number; ++i) {
        uint32_t d = l0[c0[i]] + l1[c1[i]] + l2[c2[i]] + l3[c3[i]] + l4[c4[i]] + l5[c5[i]] + l6[c6[i]] + l7[c7[i]];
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

    return fine_heap;
}