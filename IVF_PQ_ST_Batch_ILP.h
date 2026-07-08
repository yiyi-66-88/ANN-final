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

struct FineResultB {
    float dist; uint32_t id;
    bool operator<(const FineResultB& o) const { return dist < o.dist; }
};

struct CoarseResultB {
    float dist; uint32_t id;
    bool operator<(const CoarseResultB& o) const { return dist < o.dist; }
};

struct PQNodeB {
    uint32_t id;
    uint8_t code[8];
};

static std::vector<std::vector<PQNodeB>> g_ivf_pq_lists_b;
static float* g_coarse_centroids_b = nullptr;
static float* g_pq_centroids_b = nullptr;
static bool g_ivf_pq_b_init = false;

inline float l2_dist_96_b(const float* __restrict a, const float* __restrict b) {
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

inline float l2_dist_12_b(const float* __restrict a, const float* __restrict b) {
    float32x4_t d0 = vsubq_f32(vld1q_f32(a), vld1q_f32(b));
    float32x4_t d1 = vsubq_f32(vld1q_f32(a + 4), vld1q_f32(b + 4));
    float32x4_t d2 = vsubq_f32(vld1q_f32(a + 8), vld1q_f32(b + 8));
    float32x4_t acc = vmulq_f32(d0, d0); acc = vfmaq_f32(acc, d1, d1); acc = vfmaq_f32(acc, d2, d2);
    return vaddvq_f32(acc);
}

inline void init_ivf_pq_b(const float* base, size_t base_number, size_t vecdim) {
    if (g_ivf_pq_b_init) return;
    const size_t nlist = 1024;
    g_coarse_centroids_b = new float[nlist * vecdim];
    for (size_t i = 0; i < nlist; ++i) {
        size_t idx = (i * 131) % base_number;
        for (size_t d = 0; d < vecdim; ++d) g_coarse_centroids_b[i * vecdim + d] = base[idx * vecdim + d];
    }
    std::vector<size_t> c_counts(nlist, 0); std::vector<float> c_new(nlist * vecdim, 0.0f);
    for (int iter = 0; iter < 5; ++iter) {
        std::fill(c_counts.begin(), c_counts.end(), 0); std::fill(c_new.begin(), c_new.end(), 0.0f);
        for (size_t i = 0; i < base_number; ++i) {
            float min_d = std::numeric_limits<float>::max(); size_t best_c = 0;
            for (size_t c = 0; c < nlist; ++c) {
                float d = l2_dist_96_b(base + i * vecdim, g_coarse_centroids_b + c * vecdim);
                if (d < min_d) { min_d = d; best_c = c; }
            }
            c_counts[best_c]++;
            for (size_t d = 0; d < vecdim; ++d) c_new[best_c * vecdim + d] += base[i * vecdim + d];
        }
        for (size_t c = 0; c < nlist; ++c) if (c_counts[c] > 0) for (size_t d = 0; d < vecdim; ++d) g_coarse_centroids_b[c * vecdim + d] = c_new[c * vecdim + d] / c_counts[c];
    }

    g_pq_centroids_b = new float[8 * 256 * 12];
    for (int m = 0; m < 8; ++m) for (int k = 0; k < 256; ++k) {
        size_t idx = (m * 17 + k * 131) % base_number;
        for (int d = 0; d < 12; ++d) g_pq_centroids_b[m * 256 * 12 + k * 12 + d] = base[idx * 96 + m * 12 + d];
    }
    std::vector<size_t> p_counts(8 * 256, 0); std::vector<float> p_new(8 * 256 * 12, 0.0f);
    for (int iter = 0; iter < 10; ++iter) {
        std::fill(p_counts.begin(), p_counts.end(), 0); std::fill(p_new.begin(), p_new.end(), 0.0f);
        for (size_t i = 0; i < base_number; ++i) {
            for (int m = 0; m < 8; ++m) {
                float min_d = std::numeric_limits<float>::max(); int best_k = 0;
                for (int k = 0; k < 256; ++k) {
                    float d = l2_dist_12_b(base + i * 96 + m * 12, g_pq_centroids_b + m * 256 * 12 + k * 12);
                    if (d < min_d) { min_d = d; best_k = k; }
                }
                p_counts[m * 256 + best_k]++;
                for (int d = 0; d < 12; ++d) p_new[m * 256 * 12 + best_k * 12 + d] += base[i * 96 + m * 12 + d];
            }
        }
        for (int m = 0; m < 8; ++m) for (int k = 0; k < 256; ++k) if (p_counts[m * 256 + k] > 0)
            for (int d = 0; d < 12; ++d) g_pq_centroids_b[m * 256 * 12 + k * 12 + d] = p_new[m * 256 * 12 + k * 12 + d] / p_counts[m * 256 + k];
    }

    g_ivf_pq_lists_b.resize(nlist);
    for (size_t i = 0; i < base_number; ++i) {
        float min_c_d = std::numeric_limits<float>::max(); size_t best_c = 0;
        for (size_t c = 0; c < nlist; ++c) {
            float d = l2_dist_96_b(base + i * vecdim, g_coarse_centroids_b + c * vecdim);
            if (d < min_c_d) { min_c_d = d; best_c = c; }
        }
        PQNodeB node; node.id = i;
        for (int m = 0; m < 8; ++m) {
            float min_k_d = std::numeric_limits<float>::max(); int best_k = 0;
            for (int k = 0; k < 256; ++k) {
                float d = l2_dist_12_b(base + i * 96 + m * 12, g_pq_centroids_b + m * 256 * 12 + k * 12);
                if (d < min_k_d) { min_k_d = d; best_k = k; }
            }
            node.code[m] = best_k;
        }
        g_ivf_pq_lists_b[best_c].push_back(node);
    }
    g_ivf_pq_b_init = true;
}

inline std::vector<std::priority_queue<FineResultB>> search_ivf_pq_batch_ilp(
    const float* __restrict base, const float* __restrict queries, 
    size_t base_number, size_t query_number, size_t vecdim, size_t k, size_t nprobe, size_t rerank_k) 
{
    const size_t nlist = 1024;
    std::vector<std::priority_queue<FineResultB>> final_results(query_number);
    
    const size_t BATCH_SIZE = 4;

    for (size_t q_start = 0; q_start < query_number; q_start += BATCH_SIZE) {
        size_t q_end = std::min(q_start + BATCH_SIZE, query_number);
        size_t current_batch_size = q_end - q_start;

        std::vector<std::vector<uint32_t>> bucket_to_queries(nlist);
        float luts[BATCH_SIZE][8][256];
        std::vector<std::priority_queue<FineResultB>> batch_heaps(current_batch_size);
        std::vector<float> thresholds(current_batch_size, std::numeric_limits<float>::max());

        for (size_t b = 0; b < current_batch_size; ++b) {
            size_t q = q_start + b;
            const float* query = queries + q * vecdim;
            
            std::vector<CoarseResultB> coarse_res;
            coarse_res.reserve(nlist);
            for (size_t c = 0; c < nlist; ++c) coarse_res.push_back({l2_dist_96_b(query, g_coarse_centroids_b + c * vecdim), static_cast<uint32_t>(c)});
            
            size_t actual_nprobe = (nprobe < nlist) ? nprobe : nlist;
            std::nth_element(coarse_res.begin(), coarse_res.begin() + actual_nprobe, coarse_res.end());
            for (size_t p = 0; p < actual_nprobe; ++p) bucket_to_queries[coarse_res[p].id].push_back(b);
            
            for (int m = 0; m < 8; ++m) for (int j = 0; j < 256; ++j) luts[b][m][j] = l2_dist_12_b(query + m * 12, g_pq_centroids_b + m * 256 * 12 + j * 12);
        }

        for (size_t c = 0; c < nlist; ++c) {
            if (bucket_to_queries[c].empty()) continue;
            const auto& bucket = g_ivf_pq_lists_b[c];
            const auto& qs = bucket_to_queries[c];
            
            size_t i = 0;
            for (; i + 3 < bucket.size(); i += 4) {
                __builtin_prefetch(&bucket[i + 8], 0, 1);
                const uint8_t* c0 = bucket[i].code;
                const uint8_t* c1 = bucket[i+1].code;
                const uint8_t* c2 = bucket[i+2].code;
                const uint8_t* c3 = bucket[i+3].code;

                for (uint32_t b : qs) {
                    float d0 = luts[b][0][c0[0]] + luts[b][1][c0[1]] + luts[b][2][c0[2]] + luts[b][3][c0[3]] + luts[b][4][c0[4]] + luts[b][5][c0[5]] + luts[b][6][c0[6]] + luts[b][7][c0[7]];
                    float d1 = luts[b][0][c1[0]] + luts[b][1][c1[1]] + luts[b][2][c1[2]] + luts[b][3][c1[3]] + luts[b][4][c1[4]] + luts[b][5][c1[5]] + luts[b][6][c1[6]] + luts[b][7][c1[7]];
                    float d2 = luts[b][0][c2[0]] + luts[b][1][c2[1]] + luts[b][2][c2[2]] + luts[b][3][c2[3]] + luts[b][4][c2[4]] + luts[b][5][c2[5]] + luts[b][6][c2[6]] + luts[b][7][c2[7]];
                    float d3 = luts[b][0][c3[0]] + luts[b][1][c3[1]] + luts[b][2][c3[2]] + luts[b][3][c3[3]] + luts[b][4][c3[4]] + luts[b][5][c3[5]] + luts[b][6][c3[6]] + luts[b][7][c3[7]];

                    auto& heap = batch_heaps[b];
                    auto& th = thresholds[b];
                    if (heap.size() < rerank_k) {
                        heap.push({d0, bucket[i].id}); heap.push({d1, bucket[i+1].id}); heap.push({d2, bucket[i+2].id}); heap.push({d3, bucket[i+3].id});
                        if (heap.size() >= rerank_k) { while(heap.size() > rerank_k) heap.pop(); th = heap.top().dist; }
                    } else {
                        if (d0 < th) { heap.pop(); heap.push({d0, bucket[i].id}); th = heap.top().dist; }
                        if (d1 < th) { heap.pop(); heap.push({d1, bucket[i+1].id}); th = heap.top().dist; }
                        if (d2 < th) { heap.pop(); heap.push({d2, bucket[i+2].id}); th = heap.top().dist; }
                        if (d3 < th) { heap.pop(); heap.push({d3, bucket[i+3].id}); th = heap.top().dist; }
                    }
                }
            }
            for (; i < bucket.size(); ++i) {
                const uint8_t* c0 = bucket[i].code;
                for (uint32_t b : qs) {
                    float d0 = luts[b][0][c0[0]] + luts[b][1][c0[1]] + luts[b][2][c0[2]] + luts[b][3][c0[3]] + luts[b][4][c0[4]] + luts[b][5][c0[5]] + luts[b][6][c0[6]] + luts[b][7][c0[7]];
                    auto& heap = batch_heaps[b];
                    auto& th = thresholds[b];
                    if (heap.size() < rerank_k) { heap.push({d0, bucket[i].id}); if (heap.size() == rerank_k) th = heap.top().dist; } 
                    else if (d0 < th) { heap.pop(); heap.push({d0, bucket[i].id}); th = heap.top().dist; }
                }
            }
        }

        for (size_t b = 0; b < current_batch_size; ++b) {
            size_t q = q_start + b;
            const float* query = queries + q * vecdim;
            auto& candidate_heap = batch_heaps[b];
            std::priority_queue<FineResultB> final_heap;
            float final_threshold = std::numeric_limits<float>::max();

            while (!candidate_heap.empty()) {
                uint32_t id = candidate_heap.top().id;
                candidate_heap.pop();
                float exact_dist = l2_dist_96_b(query, base + id * vecdim);
                if (final_heap.size() < k) { final_heap.push({exact_dist, id}); if (final_heap.size() == k) final_threshold = final_heap.top().dist; } 
                else if (exact_dist < final_threshold) { final_heap.pop(); final_heap.push({exact_dist, id}); final_threshold = final_heap.top().dist; }
            }
            final_results[q] = std::move(final_heap);
        }
    }

    return final_results;
}