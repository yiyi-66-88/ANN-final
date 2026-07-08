#pragma once
#include <cstdint>
#include <cstddef>
#include <vector>
#include <limits>
#include <cmath>
#include <queue>
#include <algorithm>
#include <arm_neon.h>
#include "wrapper.h"

static uint8_t* g_pq_base = nullptr;
static float* g_codebooks_soa = nullptr;

inline void lazy_init_pq_soa(const float* __restrict base, size_t base_number, size_t vecdim) {
    if (g_pq_base) return;

    const size_t M = 8;
    const size_t K = 256;
    const size_t sub_dim = vecdim / M;

    g_pq_base = new uint8_t[base_number * M];
    float* temp_codebooks = new float[M * K * sub_dim];
    g_codebooks_soa = new float[M * sub_dim * K];

    for (size_t m = 0; m < M; ++m) {
        float* centroids = temp_codebooks + m * K * sub_dim;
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

        for (size_t d = 0; d < sub_dim; ++d) {
            for (size_t k = 0; k < K; ++k) {
                g_codebooks_soa[m * sub_dim * K + d * K + k] = centroids[k * sub_dim + d];
            }
        }
    }
    delete[] temp_codebooks;
}

struct CoarseResult {
    float dist;
    uint32_t id;
    bool operator<(const CoarseResult& other) const { return dist < other.dist; }
};

inline std::priority_queue<std::pair<float, uint32_t>> pq_search_two_stage_soa(
    const float* __restrict base,
    const float* __restrict query,
    size_t base_number,
    size_t vecdim,
    size_t k,
    size_t p)
{
    lazy_init_pq_soa(base, base_number, vecdim);

    const size_t M = 8;
    const size_t K = 256;
    const size_t sub_dim = vecdim / M;

    alignas(32) float lut[M][K];
    for (size_t m = 0; m < M; ++m) {
        const float* q_sub = query + m * sub_dim;
        const float* cb_soa = g_codebooks_soa + m * sub_dim * K;

        for (size_t j = 0; j < K; j += 4) {
            float32x4_t dp_acc = vdupq_n_f32(0.0f);
            for (size_t d = 0; d < sub_dim; ++d) {
                float32x4_t q_val = vdupq_n_f32(q_sub[d]);
                float32x4_t c_vals = vld1q_f32(cb_soa + d * K + j);
                dp_acc = vfmaq_f32(dp_acc, q_val, c_vals);
            }
            vst1q_f32(&lut[m][j], dp_acc);
        }
    }

    std::vector<CoarseResult> cand_buf;
    cand_buf.reserve(512);
    float threshold = std::numeric_limits<float>::max();

    auto add_cand = [&](float dist, uint32_t id) __attribute__((always_inline)) {
        if (dist < threshold) {
            cand_buf.push_back({dist, id});
            if (cand_buf.size() == 512) {
                std::nth_element(cand_buf.begin(), cand_buf.begin() + p, cand_buf.end());
                cand_buf.resize(p);
                threshold = std::max_element(cand_buf.begin(), cand_buf.end())->dist;
            }
        }
    };

    size_t i = 0;
    for (; i + 3 < base_number; i += 4) {
        __builtin_prefetch(g_pq_base + (i + 16) * M, 0, 1);
        
        const uint8_t* c0 = g_pq_base + i * M;
        const uint8_t* c1 = c0 + M;
        const uint8_t* c2 = c1 + M;
        const uint8_t* c3 = c2 + M;

        float s0 = lut[0][c0[0]] + lut[1][c0[1]] + lut[2][c0[2]] + lut[3][c0[3]] + 
                   lut[4][c0[4]] + lut[5][c0[5]] + lut[6][c0[6]] + lut[7][c0[7]];
        float s1 = lut[0][c1[0]] + lut[1][c1[1]] + lut[2][c1[2]] + lut[3][c1[3]] + 
                   lut[4][c1[4]] + lut[5][c1[5]] + lut[6][c1[6]] + lut[7][c1[7]];
        float s2 = lut[0][c2[0]] + lut[1][c2[1]] + lut[2][c2[2]] + lut[3][c2[3]] + 
                   lut[4][c2[4]] + lut[5][c2[5]] + lut[6][c2[6]] + lut[7][c2[7]];
        float s3 = lut[0][c3[0]] + lut[1][c3[1]] + lut[2][c3[2]] + lut[3][c3[3]] + 
                   lut[4][c3[4]] + lut[5][c3[5]] + lut[6][c3[6]] + lut[7][c3[7]];

        add_cand(-s0, i);
        add_cand(-s1, i + 1);
        add_cand(-s2, i + 2);
        add_cand(-s3, i + 3);
    }
    for (; i < base_number; ++i) {
        const uint8_t* c = g_pq_base + i * M;
        float s = lut[0][c[0]] + lut[1][c[1]] + lut[2][c[2]] + lut[3][c[3]] + 
                  lut[4][c[4]] + lut[5][c[5]] + lut[6][c[6]] + lut[7][c[7]];
        add_cand(-s, i);
    }

    if (cand_buf.size() > p) {
        std::nth_element(cand_buf.begin(), cand_buf.begin() + p, cand_buf.end());
        cand_buf.resize(p);
    }

    std::vector<CoarseResult> res_buf;
    res_buf.reserve(k + 1);
    float fine_thresh = std::numeric_limits<float>::max();

    const simd8float32 q_v[12] = {
        simd8float32(query), simd8float32(query+8), simd8float32(query+16), simd8float32(query+24),
        simd8float32(query+32), simd8float32(query+40), simd8float32(query+48), simd8float32(query+56),
        simd8float32(query+64), simd8float32(query+72), simd8float32(query+80), simd8float32(query+88)
    };

    for (size_t idx = 0; idx < cand_buf.size(); ++idx) {
        if (idx + 1 < cand_buf.size()) __builtin_prefetch(base + cand_buf[idx+1].id * 96, 0, 1);
        
        uint32_t id = cand_buf[idx].id;
        const float* b = base + id * 96;
        
        simd8float32 s0, s1, s2, s3;
        s0.zero(); s1.zero(); s2.zero(); s3.zero();
        
        s0 = s0 + simd8float32(b + 0) * q_v[0];   s1 = s1 + simd8float32(b + 8) * q_v[1];
        s2 = s2 + simd8float32(b + 16) * q_v[2]; s3 = s3 + simd8float32(b + 24) * q_v[3];
        s0 = s0 + simd8float32(b + 32) * q_v[4]; s1 = s1 + simd8float32(b + 40) * q_v[5];
        s2 = s2 + simd8float32(b + 48) * q_v[6]; s3 = s3 + simd8float32(b + 56) * q_v[7];
        s0 = s0 + simd8float32(b + 64) * q_v[8]; s1 = s1 + simd8float32(b + 72) * q_v[9];
        s2 = s2 + simd8float32(b + 80) * q_v[10];s3 = s3 + simd8float32(b + 88) * q_v[11];
        
        s0 = s0 + s1;
        s2 = s2 + s3;
        s0 = s0 + s2;
        float dist = 1.0f - s0.horizontal_sum();
        
        if (res_buf.size() < k) {
            res_buf.push_back({dist, id});
            if (res_buf.size() == k) {
                std::make_heap(res_buf.begin(), res_buf.end());
                fine_thresh = res_buf.front().dist;
            }
        } else if (dist < fine_thresh) {
            std::pop_heap(res_buf.begin(), res_buf.end());
            res_buf.back() = {dist, id};
            std::push_heap(res_buf.begin(), res_buf.end());
            fine_thresh = res_buf.front().dist;
        }
    }
    
    std::priority_queue<std::pair<float, uint32_t>> res;
    for (const auto& r : res_buf) {
        res.push({r.dist, r.id});
    }
    
    return res;
}