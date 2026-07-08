#pragma once
#include <cstdint>
#include <cstddef>
#include <vector>
#include <limits>
#include <cmath>
#include <queue>
#include <algorithm>
#include <arm_neon.h>
#include <omp.h>
#include "wrapper.h"

static uint8_t* g_pq_base = nullptr;
static uint8_t* g_pq_fastscan = nullptr;
static float* g_codebooks = nullptr;

inline void lazy_init_pq(const float* __restrict base, size_t base_number, size_t vecdim) {
    if (g_pq_base) return;

    const size_t M = 8;
    const size_t K = 256;
    const size_t sub_dim = vecdim / M; 
    
    g_pq_base = new uint8_t[base_number * M];
    g_pq_fastscan = new uint8_t[base_number * M];
    g_codebooks = new float[M * K * sub_dim];

    #pragma omp parallel for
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

                        float32x4_t d0_0 = vsubq_f32(v0, vld1q_f32(c0 + 0)); float32x4_t d0_1 = vsubq_f32(v1, vld1q_f32(c0 + 4)); float32x4_t d0_2 = vsubq_f32(v2, vld1q_f32(c0 + 8));
                        float32x4_t acc0 = vmulq_f32(d0_0, d0_0); acc0 = vfmaq_f32(acc0, d0_1, d0_1); acc0 = vfmaq_f32(acc0, d0_2, d0_2);

                        float32x4_t d1_0 = vsubq_f32(v0, vld1q_f32(c1 + 0)); float32x4_t d1_1 = vsubq_f32(v1, vld1q_f32(c1 + 4)); float32x4_t d1_2 = vsubq_f32(v2, vld1q_f32(c1 + 8));
                        float32x4_t acc1 = vmulq_f32(d1_0, d1_0); acc1 = vfmaq_f32(acc1, d1_1, d1_1); acc1 = vfmaq_f32(acc1, d1_2, d1_2);

                        float32x4_t d2_0 = vsubq_f32(v0, vld1q_f32(c2 + 0)); float32x4_t d2_1 = vsubq_f32(v1, vld1q_f32(c2 + 4)); float32x4_t d2_2 = vsubq_f32(v2, vld1q_f32(c2 + 8));
                        float32x4_t acc2 = vmulq_f32(d2_0, d2_0); acc2 = vfmaq_f32(acc2, d2_1, d2_1); acc2 = vfmaq_f32(acc2, d2_2, d2_2);

                        float32x4_t d3_0 = vsubq_f32(v0, vld1q_f32(c3 + 0)); float32x4_t d3_1 = vsubq_f32(v1, vld1q_f32(c3 + 4)); float32x4_t d3_2 = vsubq_f32(v2, vld1q_f32(c3 + 8));
                        float32x4_t acc3 = vmulq_f32(d3_0, d3_0); acc3 = vfmaq_f32(acc3, d3_1, d3_1); acc3 = vfmaq_f32(acc3, d3_2, d3_2);

                        float dist0 = vaddvq_f32(acc0); float dist1 = vaddvq_f32(acc1);
                        float dist2 = vaddvq_f32(acc2); float dist3 = vaddvq_f32(acc3);

                        if (dist0 < min_dist) { min_dist = dist0; best_k = k + 0; } if (dist1 < min_dist) { min_dist = dist1; best_k = k + 1; }
                        if (dist2 < min_dist) { min_dist = dist2; best_k = k + 2; } if (dist3 < min_dist) { min_dist = dist3; best_k = k + 3; }
                    }
                    for (size_t d = 0; d < sub_dim; ++d) new_centroids[best_k * sub_dim + d] += sub_vec[d];
                    counts[best_k]++;
                }
            }

            for (size_t k = 0; k < K; ++k) {
                if (counts[k] > 0) {
                    for (size_t d = 0; d < sub_dim; ++d) centroids[k * sub_dim + d] = new_centroids[k * sub_dim + d] / counts[k];
                }
            }
        }

        for (size_t b = 0; b < base_number; b += BLOCK_SIZE) {
            size_t end_b = (b + BLOCK_SIZE < base_number) ? (b + BLOCK_SIZE) : base_number;
            for (size_t i = b; i < end_b; ++i) {
                const float* sub_vec = base + i * vecdim + m * sub_dim;
                float32x4_t v0 = vld1q_f32(sub_vec + 0); float32x4_t v1 = vld1q_f32(sub_vec + 4); float32x4_t v2 = vld1q_f32(sub_vec + 8);
                float min_dist = std::numeric_limits<float>::max(); size_t best_k = 0;
                for (size_t k = 0; k < K; k += 4) {
                    const float* c0 = centroids + (k + 0) * sub_dim; const float* c1 = centroids + (k + 1) * sub_dim;
                    const float* c2 = centroids + (k + 2) * sub_dim; const float* c3 = centroids + (k + 3) * sub_dim;

                    float32x4_t d0_0 = vsubq_f32(v0, vld1q_f32(c0 + 0)); float32x4_t d0_1 = vsubq_f32(v1, vld1q_f32(c0 + 4)); float32x4_t d0_2 = vsubq_f32(v2, vld1q_f32(c0 + 8));
                    float32x4_t acc0 = vmulq_f32(d0_0, d0_0); acc0 = vfmaq_f32(acc0, d0_1, d0_1); acc0 = vfmaq_f32(acc0, d0_2, d0_2);

                    float32x4_t d1_0 = vsubq_f32(v0, vld1q_f32(c1 + 0)); float32x4_t d1_1 = vsubq_f32(v1, vld1q_f32(c1 + 4)); float32x4_t d1_2 = vsubq_f32(v2, vld1q_f32(c1 + 8));
                    float32x4_t acc1 = vmulq_f32(d1_0, d1_0); acc1 = vfmaq_f32(acc1, d1_1, d1_1); acc1 = vfmaq_f32(acc1, d1_2, d1_2);

                    float32x4_t d2_0 = vsubq_f32(v0, vld1q_f32(c2 + 0)); float32x4_t d2_1 = vsubq_f32(v1, vld1q_f32(c2 + 4)); float32x4_t d2_2 = vsubq_f32(v2, vld1q_f32(c2 + 8));
                    float32x4_t acc2 = vmulq_f32(d2_0, d2_0); acc2 = vfmaq_f32(acc2, d2_1, d2_1); acc2 = vfmaq_f32(acc2, d2_2, d2_2);

                    float32x4_t d3_0 = vsubq_f32(v0, vld1q_f32(c3 + 0)); float32x4_t d3_1 = vsubq_f32(v1, vld1q_f32(c3 + 4)); float32x4_t d3_2 = vsubq_f32(v2, vld1q_f32(c3 + 8));
                    float32x4_t acc3 = vmulq_f32(d3_0, d3_0); acc3 = vfmaq_f32(acc3, d3_1, d3_1); acc3 = vfmaq_f32(acc3, d3_2, d3_2);

                    float dist0 = vaddvq_f32(acc0); float dist1 = vaddvq_f32(acc1); float dist2 = vaddvq_f32(acc2); float dist3 = vaddvq_f32(acc3);
                    if (dist0 < min_dist) { min_dist = dist0; best_k = k + 0; } if (dist1 < min_dist) { min_dist = dist1; best_k = k + 1; }
                    if (dist2 < min_dist) { min_dist = dist2; best_k = k + 2; } if (dist3 < min_dist) { min_dist = dist3; best_k = k + 3; }
                }
                g_pq_base[m * base_number + i] = static_cast<uint8_t>(best_k);
            }
        }
    }

    size_t num_blocks = base_number / 16;
    #pragma omp parallel for
    for (size_t b = 0; b < num_blocks; ++b) {
        for (size_t m = 0; m < M; ++m) {
            for (size_t k = 0; k < 16; ++k) {
                g_pq_fastscan[b * M * 16 + m * 16 + k] = g_pq_base[m * base_number + b * 16 + k];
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
        float32x4_t qv0 = vld1q_f32(q_sub + 0); float32x4_t qv1 = vld1q_f32(q_sub + 4); float32x4_t qv2 = vld1q_f32(q_sub + 8);
        for (size_t j = 0; j < K; j += 4) {
            const float* c0 = centroids + (j + 0) * sub_dim; const float* c1 = centroids + (j + 1) * sub_dim;
            const float* c2 = centroids + (j + 2) * sub_dim; const float* c3 = centroids + (j + 3) * sub_dim;
            float32x4_t dp0 = vmulq_f32(qv0, vld1q_f32(c0 + 0)); float32x4_t dp1 = vmulq_f32(qv0, vld1q_f32(c1 + 0));
            float32x4_t dp2 = vmulq_f32(qv0, vld1q_f32(c2 + 0)); float32x4_t dp3 = vmulq_f32(qv0, vld1q_f32(c3 + 0));
            dp0 = vfmaq_f32(dp0, qv1, vld1q_f32(c0 + 4)); dp1 = vfmaq_f32(dp1, qv1, vld1q_f32(c1 + 4));
            dp2 = vfmaq_f32(dp2, qv1, vld1q_f32(c2 + 4)); dp3 = vfmaq_f32(dp3, qv1, vld1q_f32(c3 + 4));
            dp0 = vfmaq_f32(dp0, qv2, vld1q_f32(c0 + 8)); dp1 = vfmaq_f32(dp1, qv2, vld1q_f32(c1 + 8));
            dp2 = vfmaq_f32(dp2, qv2, vld1q_f32(c2 + 8)); dp3 = vfmaq_f32(dp3, qv2, vld1q_f32(c3 + 8));
            float v0 = -vaddvq_f32(dp0); float v1 = -vaddvq_f32(dp1); float v2 = -vaddvq_f32(dp2); float v3 = -vaddvq_f32(dp3);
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
        for (size_t j = 0; j < K; ++j) lut_u8[m][j] = static_cast<uint8_t>((lut[m][j] - min_lut_val) * scale);
    }

    size_t actual_p = (p < 600) ? 600 : p;
    size_t num_blocks = base_number / 16;
    std::vector<CoarseResultU32> global_buffer;

    #pragma omp parallel
    {
        std::vector<CoarseResultU32> local_buffer;
        size_t buffer_capacity = actual_p * 2;
        local_buffer.reserve(buffer_capacity);
        uint32_t local_threshold = std::numeric_limits<uint32_t>::max();

        #pragma omp for nowait
        for (size_t b = 0; b < num_blocks; ++b) {
            const uint8_t* block_ptr = g_pq_fastscan + b * M * 16;
            uint32_t dists[16] = {0};
            for (size_t m = 0; m < M; ++m) {
                const uint8_t* m_ptr = block_ptr + m * 16;
                const uint8_t* lut_m = lut_u8[m];
                dists[0] += lut_m[m_ptr[0]]; dists[1] += lut_m[m_ptr[1]]; dists[2] += lut_m[m_ptr[2]]; dists[3] += lut_m[m_ptr[3]];
                dists[4] += lut_m[m_ptr[4]]; dists[5] += lut_m[m_ptr[5]]; dists[6] += lut_m[m_ptr[6]]; dists[7] += lut_m[m_ptr[7]];
                dists[8] += lut_m[m_ptr[8]]; dists[9] += lut_m[m_ptr[9]]; dists[10] += lut_m[m_ptr[10]]; dists[11] += lut_m[m_ptr[11]];
                dists[12] += lut_m[m_ptr[12]]; dists[13] += lut_m[m_ptr[13]]; dists[14] += lut_m[m_ptr[14]]; dists[15] += lut_m[m_ptr[15]];
            }
            uint32_t base_id = b * 16;
            if (dists[0] < local_threshold) local_buffer.push_back({dists[0], base_id + 0}); if (dists[1] < local_threshold) local_buffer.push_back({dists[1], base_id + 1});
            if (dists[2] < local_threshold) local_buffer.push_back({dists[2], base_id + 2}); if (dists[3] < local_threshold) local_buffer.push_back({dists[3], base_id + 3});
            if (dists[4] < local_threshold) local_buffer.push_back({dists[4], base_id + 4}); if (dists[5] < local_threshold) local_buffer.push_back({dists[5], base_id + 5});
            if (dists[6] < local_threshold) local_buffer.push_back({dists[6], base_id + 6}); if (dists[7] < local_threshold) local_buffer.push_back({dists[7], base_id + 7});
            if (dists[8] < local_threshold) local_buffer.push_back({dists[8], base_id + 8}); if (dists[9] < local_threshold) local_buffer.push_back({dists[9], base_id + 9});
            if (dists[10] < local_threshold) local_buffer.push_back({dists[10], base_id + 10}); if (dists[11] < local_threshold) local_buffer.push_back({dists[11], base_id + 11});
            if (dists[12] < local_threshold) local_buffer.push_back({dists[12], base_id + 12}); if (dists[13] < local_threshold) local_buffer.push_back({dists[13], base_id + 13});
            if (dists[14] < local_threshold) local_buffer.push_back({dists[14], base_id + 14}); if (dists[15] < local_threshold) local_buffer.push_back({dists[15], base_id + 15});
            
            if (local_buffer.size() >= buffer_capacity) {
                std::nth_element(local_buffer.begin(), local_buffer.begin() + actual_p, local_buffer.end());
                local_buffer.resize(actual_p);
                local_threshold = local_buffer.back().dist;
            }
        }

        #pragma omp single
        {
            const uint8_t* c0 = g_pq_base + 0 * base_number; const uint8_t* c1 = g_pq_base + 1 * base_number; const uint8_t* c2 = g_pq_base + 2 * base_number; const uint8_t* c3 = g_pq_base + 3 * base_number;
            const uint8_t* c4 = g_pq_base + 4 * base_number; const uint8_t* c5 = g_pq_base + 5 * base_number; const uint8_t* c6 = g_pq_base + 6 * base_number; const uint8_t* c7 = g_pq_base + 7 * base_number;
            const uint8_t* l0 = lut_u8[0]; const uint8_t* l1 = lut_u8[1]; const uint8_t* l2 = lut_u8[2]; const uint8_t* l3 = lut_u8[3];
            const uint8_t* l4 = lut_u8[4]; const uint8_t* l5 = lut_u8[5]; const uint8_t* l6 = lut_u8[6]; const uint8_t* l7 = lut_u8[7];
            for (size_t i = num_blocks * 16; i < base_number; ++i) {
                uint32_t d = l0[c0[i]] + l1[c1[i]] + l2[c2[i]] + l3[c3[i]] + l4[c4[i]] + l5[c5[i]] + l6[c6[i]] + l7[c7[i]];
                if (d < local_threshold) local_buffer.push_back({d, (uint32_t)i});
            }
        }
        if (local_buffer.size() > actual_p) {
            std::nth_element(local_buffer.begin(), local_buffer.begin() + actual_p, local_buffer.end());
            local_buffer.resize(actual_p);
        }
        #pragma omp critical
        {
            global_buffer.insert(global_buffer.end(), local_buffer.begin(), local_buffer.end());
        }
    }
    if (global_buffer.size() > actual_p) {
        std::nth_element(global_buffer.begin(), global_buffer.begin() + actual_p, global_buffer.end());
        global_buffer.resize(actual_p);
    }

    std::priority_queue<FineResult> fine_heap;
    float current_threshold = std::numeric_limits<float>::max();
    const simd8float32 q_v[12] = { 
        simd8float32(query), simd8float32(query+8), simd8float32(query+16), simd8float32(query+24),
        simd8float32(query+32), simd8float32(query+40), simd8float32(query+48), simd8float32(query+56),
        simd8float32(query+64), simd8float32(query+72), simd8float32(query+80), simd8float32(query+88)
    };

    for (size_t c = 0; c < global_buffer.size(); ++c) {
        uint32_t id = global_buffer[c].id;
        const float* b = base + id * 96;
        simd8float32 s0, s1, s2, s3; s0.zero(); s1.zero(); s2.zero(); s3.zero();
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