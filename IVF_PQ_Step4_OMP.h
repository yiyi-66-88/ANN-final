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

struct FineResultS4 {
    float dist; uint32_t id;
    bool operator<(const FineResultS4& o) const { return dist < o.dist; }
};

struct CoarseResultS4 {
    float dist; uint32_t id;
    bool operator<(const CoarseResultS4& o) const { return dist < o.dist; }
};

struct PQNodeS4 {
    uint32_t id;
    uint8_t code[8];
};

static std::vector<std::vector<PQNodeS4>> g_ivf_pq_lists_s4;
static float* g_coarse_centroids_s4 = nullptr;
static float* g_pq_centroids_s4 = nullptr;
static bool g_ivf_pq_s4_init = false;

inline float l2_dist_96_s4(const float* __restrict a, const float* __restrict b) {
    float32x4_t diff0, diff1, diff2, diff3;
    float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f), acc2 = vdupq_n_f32(0.0f), acc3 = vdupq_n_f32(0.0f);
    for (int i = 0; i < 96; i += 16) {
        diff0 = vsubq_f32(vld1q_f32(a + i), vld1q_f32(b + i)); acc0 = vfmaq_f32(acc0, diff0, diff0);
        diff1 = vsubq_f32(vld1q_f32(a + i + 4), vld1q_f32(b + i + 4)); acc1 = vfmaq_f32(acc1, diff1, diff1);
        diff2 = vsubq_f32(vld1q_f32(a + i + 8), vld1q_f32(b + i + 8)); acc2 = vfmaq_f32(acc2, diff2, diff2);
        diff3 = vsubq_f32(vld1q_f32(a + i + 12), vld1q_f32(b + i + 12)); acc3 = vfmaq_f32(acc3, diff3, diff3);
    }
    acc0 = vaddq_f32(acc0, acc1); acc2 = vaddq_f32(acc2, acc3); acc0 = vaddq_f32(acc0, acc2);
    return vaddvq_f32(acc0);
}

inline float l2_dist_12_s4(const float* __restrict a, const float* __restrict b) {
    float32x4_t d0 = vsubq_f32(vld1q_f32(a), vld1q_f32(b));
    float32x4_t d1 = vsubq_f32(vld1q_f32(a + 4), vld1q_f32(b + 4));
    float32x4_t d2 = vsubq_f32(vld1q_f32(a + 8), vld1q_f32(b + 8));
    float32x4_t acc = vmulq_f32(d0, d0); acc = vfmaq_f32(acc, d1, d1); acc = vfmaq_f32(acc, d2, d2);
    return vaddvq_f32(acc);
}

inline void init_ivf_pq_s4(const float* base, size_t base_number, size_t vecdim) {
    if (g_ivf_pq_s4_init) return;
    const size_t nlist = 1024;
    g_coarse_centroids_s4 = new float[nlist * vecdim];
    for (size_t i = 0; i < nlist; ++i) {
        size_t idx = (i * 131) % base_number;
        for (size_t d = 0; d < vecdim; ++d) g_coarse_centroids_s4[i * vecdim + d] = base[idx * vecdim + d];
    }
    std::vector<size_t> c_counts(nlist, 0); std::vector<float> c_new(nlist * vecdim, 0.0f);
    for (int iter = 0; iter < 5; ++iter) {
        std::fill(c_counts.begin(), c_counts.end(), 0); std::fill(c_new.begin(), c_new.end(), 0.0f);
        #pragma omp parallel
        {
            std::vector<size_t> l_counts(nlist, 0); std::vector<float> l_new(nlist * vecdim, 0.0f);
            #pragma omp for
            for (size_t i = 0; i < base_number; ++i) {
                float min_d = std::numeric_limits<float>::max(); size_t best_c = 0;
                for (size_t c = 0; c < nlist; ++c) {
                    float d = l2_dist_96_s4(base + i * vecdim, g_coarse_centroids_s4 + c * vecdim);
                    if (d < min_d) { min_d = d; best_c = c; }
                }
                l_counts[best_c]++; for (size_t d = 0; d < vecdim; ++d) l_new[best_c * vecdim + d] += base[i * vecdim + d];
            }
            #pragma omp critical
            { for (size_t c = 0; c < nlist; ++c) { c_counts[c] += l_counts[c]; for (size_t d = 0; d < vecdim; ++d) c_new[c * vecdim + d] += l_new[c * vecdim + d]; } }
        }
        for (size_t c = 0; c < nlist; ++c) if (c_counts[c] > 0) for (size_t d = 0; d < vecdim; ++d) g_coarse_centroids_s4[c * vecdim + d] = c_new[c * vecdim + d] / c_counts[c];
    }

    g_pq_centroids_s4 = new float[8 * 256 * 12];
    for (int m = 0; m < 8; ++m) for (int k = 0; k < 256; ++k) {
        size_t idx = (m * 17 + k * 131) % base_number;
        for (int d = 0; d < 12; ++d) g_pq_centroids_s4[m * 256 * 12 + k * 12 + d] = base[idx * 96 + m * 12 + d];
    }
    std::vector<size_t> p_counts(8 * 256, 0); std::vector<float> p_new(8 * 256 * 12, 0.0f);
    for (int iter = 0; iter < 10; ++iter) {
        std::fill(p_counts.begin(), p_counts.end(), 0); std::fill(p_new.begin(), p_new.end(), 0.0f);
        #pragma omp parallel
        {
            std::vector<size_t> l_counts(8 * 256, 0); std::vector<float> l_new(8 * 256 * 12, 0.0f);
            #pragma omp for
            for (size_t i = 0; i < base_number; ++i) {
                for (int m = 0; m < 8; ++m) {
                    float min_d = std::numeric_limits<float>::max(); int best_k = 0;
                    for (int k = 0; k < 256; ++k) {
                        float d = l2_dist_12_s4(base + i * 96 + m * 12, g_pq_centroids_s4 + m * 256 * 12 + k * 12);
                        if (d < min_d) { min_d = d; best_k = k; }
                    }
                    l_counts[m * 256 + best_k]++; for (int d = 0; d < 12; ++d) l_new[m * 256 * 12 + best_k * 12 + d] += base[i * 96 + m * 12 + d];
                }
            }
            #pragma omp critical
            { for (int mk = 0; mk < 8 * 256; ++mk) { p_counts[mk] += l_counts[mk]; for (int d = 0; d < 12; ++d) p_new[mk * 12 + d] += l_new[mk * 12 + d]; } }
        }
        for (int m = 0; m < 8; ++m) for (int k = 0; k < 256; ++k) if (p_counts[m * 256 + k] > 0)
            for (int d = 0; d < 12; ++d) g_pq_centroids_s4[m * 256 * 12 + k * 12 + d] = p_new[m * 256 * 12 + k * 12 + d] / p_counts[m * 256 + k];
    }

    g_ivf_pq_lists_s4.resize(nlist);
    std::vector<std::vector<std::vector<PQNodeS4>>> local_lists(omp_get_max_threads(), std::vector<std::vector<PQNodeS4>>(nlist));
    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        #pragma omp for
        for (size_t i = 0; i < base_number; ++i) {
            float min_c_d = std::numeric_limits<float>::max(); size_t best_c = 0;
            for (size_t c = 0; c < nlist; ++c) {
                float d = l2_dist_96_s4(base + i * vecdim, g_coarse_centroids_s4 + c * vecdim);
                if (d < min_c_d) { min_c_d = d; best_c = c; }
            }
            PQNodeS4 node; node.id = i;
            for (int m = 0; m < 8; ++m) {
                float min_k_d = std::numeric_limits<float>::max(); int best_k = 0;
                for (int k = 0; k < 256; ++k) {
                    float d = l2_dist_12_s4(base + i * 96 + m * 12, g_pq_centroids_s4 + m * 256 * 12 + k * 12);
                    if (d < min_k_d) { min_k_d = d; best_k = k; }
                }
                node.code[m] = best_k;
            }
            local_lists[tid][best_c].push_back(node);
        }
    }
    for (int t = 0; t < omp_get_max_threads(); ++t) for (size_t c = 0; c < nlist; ++c) 
        g_ivf_pq_lists_s4[c].insert(g_ivf_pq_lists_s4[c].end(), local_lists[t][c].begin(), local_lists[t][c].end());
    g_ivf_pq_s4_init = true;
}

inline std::vector<std::priority_queue<FineResultS4>> search_ivf_pq_s4(
    const float* __restrict base, const float* __restrict queries, 
    size_t base_number, size_t query_number, size_t vecdim, size_t k, size_t nprobe, size_t rerank_k) 
{
    const size_t nlist = 1024;
    std::vector<std::priority_queue<FineResultS4>> final_results(query_number);

    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t q = 0; q < query_number; ++q) {
        const float* query = queries + q * vecdim;
        
        CoarseResultS4 coarse_res[1024];
        for (size_t c = 0; c < nlist; ++c) {
            coarse_res[c] = {l2_dist_96_s4(query, g_coarse_centroids_s4 + c * vecdim), static_cast<uint32_t>(c)};
        }
        
        size_t actual_nprobe = (nprobe < nlist) ? nprobe : nlist;
        std::nth_element(coarse_res, coarse_res + actual_nprobe, coarse_res + nlist);

        float lut[8][256];
        for (int m = 0; m < 8; ++m) for (int j = 0; j < 256; ++j) lut[m][j] = l2_dist_12_s4(query + m * 12, g_pq_centroids_s4 + m * 256 * 12 + j * 12);

        std::vector<FineResultS4> cand_container;
        cand_container.reserve(1024);
        std::priority_queue<FineResultS4, std::vector<FineResultS4>> candidate_heap(std::less<FineResultS4>(), std::move(cand_container));
        
        float current_threshold = std::numeric_limits<float>::max();

        for (size_t p = 0; p < actual_nprobe; ++p) {
            const auto& bucket = g_ivf_pq_lists_s4[coarse_res[p].id];
            size_t i = 0;
            for (; i + 3 < bucket.size(); i += 4) {
                __builtin_prefetch(&bucket[i + 8], 0, 1); 
                const uint8_t* c0 = bucket[i].code; const uint8_t* c1 = bucket[i+1].code; const uint8_t* c2 = bucket[i+2].code; const uint8_t* c3 = bucket[i+3].code;
                float d0 = lut[0][c0[0]] + lut[1][c0[1]] + lut[2][c0[2]] + lut[3][c0[3]] + lut[4][c0[4]] + lut[5][c0[5]] + lut[6][c0[6]] + lut[7][c0[7]];
                float d1 = lut[0][c1[0]] + lut[1][c1[1]] + lut[2][c1[2]] + lut[3][c1[3]] + lut[4][c1[4]] + lut[5][c1[5]] + lut[6][c1[6]] + lut[7][c1[7]];
                float d2 = lut[0][c2[0]] + lut[1][c2[1]] + lut[2][c2[2]] + lut[3][c2[3]] + lut[4][c2[4]] + lut[5][c2[5]] + lut[6][c2[6]] + lut[7][c2[7]];
                float d3 = lut[0][c3[0]] + lut[1][c3[1]] + lut[2][c3[2]] + lut[3][c3[3]] + lut[4][c3[4]] + lut[5][c3[5]] + lut[6][c3[6]] + lut[7][c3[7]];
                
                if (candidate_heap.size() < rerank_k) {
                    candidate_heap.push({d0, bucket[i].id}); candidate_heap.push({d1, bucket[i+1].id}); candidate_heap.push({d2, bucket[i+2].id}); candidate_heap.push({d3, bucket[i+3].id});
                    if (candidate_heap.size() >= rerank_k) { while(candidate_heap.size() > rerank_k) candidate_heap.pop(); current_threshold = candidate_heap.top().dist; }
                } else {
                    if (d0 < current_threshold) { candidate_heap.pop(); candidate_heap.push({d0, bucket[i].id}); current_threshold = candidate_heap.top().dist; }
                    if (d1 < current_threshold) { candidate_heap.pop(); candidate_heap.push({d1, bucket[i+1].id}); current_threshold = candidate_heap.top().dist; }
                    if (d2 < current_threshold) { candidate_heap.pop(); candidate_heap.push({d2, bucket[i+2].id}); current_threshold = candidate_heap.top().dist; }
                    if (d3 < current_threshold) { candidate_heap.pop(); candidate_heap.push({d3, bucket[i+3].id}); current_threshold = candidate_heap.top().dist; }
                }
            }
            for (; i < bucket.size(); ++i) {
                float dist = lut[0][bucket[i].code[0]] + lut[1][bucket[i].code[1]] + lut[2][bucket[i].code[2]] + lut[3][bucket[i].code[3]] + lut[4][bucket[i].code[4]] + lut[5][bucket[i].code[5]] + lut[6][bucket[i].code[6]] + lut[7][bucket[i].code[7]];
                if (candidate_heap.size() < rerank_k) { candidate_heap.push({dist, bucket[i].id}); if (candidate_heap.size() == rerank_k) current_threshold = candidate_heap.top().dist; } 
                else if (dist < current_threshold) { candidate_heap.pop(); candidate_heap.push({dist, bucket[i].id}); current_threshold = candidate_heap.top().dist; }
            }
        }

        std::vector<FineResultS4> final_container;
        final_container.reserve(64);
        std::priority_queue<FineResultS4, std::vector<FineResultS4>> final_heap(std::less<FineResultS4>(), std::move(final_container));
        
        float final_threshold = std::numeric_limits<float>::max();
        while (!candidate_heap.empty()) {
            uint32_t id = candidate_heap.top().id; candidate_heap.pop();
            float exact_dist = l2_dist_96_s4(query, base + id * vecdim);
            if (final_heap.size() < k) { final_heap.push({exact_dist, id}); if (final_heap.size() == k) final_threshold = final_heap.top().dist; } 
            else if (exact_dist < final_threshold) { final_heap.pop(); final_heap.push({exact_dist, id}); final_threshold = final_heap.top().dist; }
        }
        final_results[q] = std::move(final_heap);
    }
    return final_results;
}