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
#include <atomic>
#include <iostream>

struct FineResultG {
    float dist; uint32_t id;
    bool operator<(const FineResultG& other) const { return dist < other.dist; }
};

struct CoarseResultG {
    float dist; uint32_t id;
    bool operator<(const CoarseResultG& other) const { return dist < other.dist; }
};

struct PQNodeG {
    uint32_t id;
    uint8_t code[8];
};

static std::vector<std::vector<PQNodeG>> g_ivf_pq_lists_g;
static float* g_coarse_centroids_g = nullptr;
static float* g_pq_centroids_g = nullptr;
static bool g_ivf_pq_g_init = false;

// Query-Adaptive IVF-PQ statistics.
// nprobe == 0 means adaptive mode is enabled.
static std::atomic<size_t> g_adaptive_total_task{0};
static std::atomic<size_t> g_adaptive_easy_task{0};
static std::atomic<size_t> g_adaptive_medium_task{0};
static std::atomic<size_t> g_adaptive_hard_task{0};
static std::atomic<size_t> g_adaptive_sum_nprobe_task{0};
static std::atomic<size_t> g_adaptive_sum_rerank_task{0};

inline void reset_adaptive_ivf_pq_task_stats() {
    g_adaptive_total_task.store(0);
    g_adaptive_easy_task.store(0);
    g_adaptive_medium_task.store(0);
    g_adaptive_hard_task.store(0);
    g_adaptive_sum_nprobe_task.store(0);
    g_adaptive_sum_rerank_task.store(0);
}

inline void print_adaptive_ivf_pq_task_stats() {
    size_t total = g_adaptive_total_task.load();
    size_t easy = g_adaptive_easy_task.load();
    size_t medium = g_adaptive_medium_task.load();
    size_t hard = g_adaptive_hard_task.load();
    size_t sum_nprobe = g_adaptive_sum_nprobe_task.load();
    size_t sum_rerank = g_adaptive_sum_rerank_task.load();

    std::cout << "Adaptive IVF-PQ statistics" << std::endl;
    std::cout << "Total queries : " << total << std::endl;
    std::cout << "Easy queries  : " << easy << std::endl;
    std::cout << "Medium queries: " << medium << std::endl;
    std::cout << "Hard queries  : " << hard << std::endl;

    if (total > 0) {
        std::cout << "Avg nprobe   : "
                  << static_cast<double>(sum_nprobe) / total
                  << std::endl;
        std::cout << "Avg rerank_k : "
                  << static_cast<double>(sum_rerank) / total
                  << std::endl;
    }
}


inline float l2_dist_96_simd_tk(const float* __restrict a, const float* __restrict b) {
    float32x4_t diff0, diff1, diff2, diff3;
    float32x4_t acc0 = vdupq_n_f32(0.0f); float32x4_t acc1 = vdupq_n_f32(0.0f);
    float32x4_t acc2 = vdupq_n_f32(0.0f); float32x4_t acc3 = vdupq_n_f32(0.0f);
    for (int i = 0; i < 96; i += 16) {
        float32x4_t a0 = vld1q_f32(a + i); float32x4_t b0 = vld1q_f32(b + i);
        float32x4_t a1 = vld1q_f32(a + i + 4); float32x4_t b1 = vld1q_f32(b + i + 4);
        float32x4_t a2 = vld1q_f32(a + i + 8); float32x4_t b2 = vld1q_f32(b + i + 8);
        float32x4_t a3 = vld1q_f32(a + i + 12); float32x4_t b3 = vld1q_f32(b + i + 12);
        diff0 = vsubq_f32(a0, b0); acc0 = vfmaq_f32(acc0, diff0, diff0);
        diff1 = vsubq_f32(a1, b1); acc1 = vfmaq_f32(acc1, diff1, diff1);
        diff2 = vsubq_f32(a2, b2); acc2 = vfmaq_f32(acc2, diff2, diff2);
        diff3 = vsubq_f32(a3, b3); acc3 = vfmaq_f32(acc3, diff3, diff3);
    }
    acc0 = vaddq_f32(acc0, acc1); acc2 = vaddq_f32(acc2, acc3); acc0 = vaddq_f32(acc0, acc2);
    return vaddvq_f32(acc0);
}

inline float l2_dist_12_simd_tk(const float* __restrict a, const float* __restrict b) {
    float32x4_t d0 = vsubq_f32(vld1q_f32(a), vld1q_f32(b));
    float32x4_t d1 = vsubq_f32(vld1q_f32(a + 4), vld1q_f32(b + 4));
    float32x4_t d2 = vsubq_f32(vld1q_f32(a + 8), vld1q_f32(b + 8));
    float32x4_t acc = vmulq_f32(d0, d0);
    acc = vfmaq_f32(acc, d1, d1);
    acc = vfmaq_f32(acc, d2, d2);
    return vaddvq_f32(acc);
}

inline void init_ivf_pq_global_task(const float* base, size_t base_number, size_t vecdim) {
    if (g_ivf_pq_g_init) return;
    const size_t nlist = 1024;
    g_coarse_centroids_g = new float[nlist * vecdim];
    for (size_t i = 0; i < nlist; ++i) {
        size_t idx = (i * 131) % base_number;
        for (size_t d = 0; d < vecdim; ++d) g_coarse_centroids_g[i * vecdim + d] = base[idx * vecdim + d];
    }
    std::vector<size_t> c_counts(nlist, 0);
    std::vector<float> c_new(nlist * vecdim, 0.0f);
    for (int iter = 0; iter < 5; ++iter) {
        std::fill(c_counts.begin(), c_counts.end(), 0);
        std::fill(c_new.begin(), c_new.end(), 0.0f);
        for (size_t i = 0; i < base_number; ++i) {
            float min_d = std::numeric_limits<float>::max();
            size_t best_c = 0;
            for (size_t c = 0; c < nlist; ++c) {
                float d = l2_dist_96_simd_tk(base + i * vecdim, g_coarse_centroids_g + c * vecdim);
                if (d < min_d) { min_d = d; best_c = c; }
            }
            c_counts[best_c]++;
            for (size_t d = 0; d < vecdim; ++d) c_new[best_c * vecdim + d] += base[i * vecdim + d];
        }
        for (size_t c = 0; c < nlist; ++c) {
            if (c_counts[c] > 0) {
                for (size_t d = 0; d < vecdim; ++d) g_coarse_centroids_g[c * vecdim + d] = c_new[c * vecdim + d] / c_counts[c];
            }
        }
    }

    g_pq_centroids_g = new float[8 * 256 * 12];
    for (int m = 0; m < 8; ++m) {
        for (int k = 0; k < 256; ++k) {
            size_t idx = (m * 17 + k * 131) % base_number;
            for (int d = 0; d < 12; ++d) g_pq_centroids_g[m * 256 * 12 + k * 12 + d] = base[idx * 96 + m * 12 + d];
        }
    }
    std::vector<size_t> p_counts(8 * 256, 0);
    std::vector<float> p_new(8 * 256 * 12, 0.0f);
    for (int iter = 0; iter < 10; ++iter) {
        std::fill(p_counts.begin(), p_counts.end(), 0);
        std::fill(p_new.begin(), p_new.end(), 0.0f);
        for (size_t i = 0; i < base_number; ++i) {
            for (int m = 0; m < 8; ++m) {
                float min_d = std::numeric_limits<float>::max();
                int best_k = 0;
                for (int k = 0; k < 256; ++k) {
                    float d = l2_dist_12_simd_tk(base + i * 96 + m * 12, g_pq_centroids_g + m * 256 * 12 + k * 12);
                    if (d < min_d) { min_d = d; best_k = k; }
                }
                p_counts[m * 256 + best_k]++;
                for (int d = 0; d < 12; ++d) p_new[m * 256 * 12 + best_k * 12 + d] += base[i * 96 + m * 12 + d];
            }
        }
        for (int m = 0; m < 8; ++m) {
            for (int k = 0; k < 256; ++k) {
                if (p_counts[m * 256 + k] > 0) {
                    for (int d = 0; d < 12; ++d) g_pq_centroids_g[m * 256 * 12 + k * 12 + d] = p_new[m * 256 * 12 + k * 12 + d] / p_counts[m * 256 + k];
                }
            }
        }
    }

    g_ivf_pq_lists_g.resize(nlist);
    for (size_t i = 0; i < base_number; ++i) {
        float min_c_d = std::numeric_limits<float>::max();
        size_t best_c = 0;
        for (size_t c = 0; c < nlist; ++c) {
            float d = l2_dist_96_simd_tk(base + i * vecdim, g_coarse_centroids_g + c * vecdim);
            if (d < min_c_d) { min_c_d = d; best_c = c; }
        }
        PQNodeG node;
        node.id = i;
        for (int m = 0; m < 8; ++m) {
            float min_k_d = std::numeric_limits<float>::max();
            int best_k = 0;
            for (int k = 0; k < 256; ++k) {
                float d = l2_dist_12_simd_tk(base + i * 96 + m * 12, g_pq_centroids_g + m * 256 * 12 + k * 12);
                if (d < min_k_d) { min_k_d = d; best_k = k; }
            }
            node.code[m] = best_k;
        }
        g_ivf_pq_lists_g[best_c].push_back(node);
    }
    g_ivf_pq_g_init = true;
}

inline std::priority_queue<FineResultG> process_single_task_core(
    const float* __restrict base, const float* __restrict query, 
    size_t base_number, size_t vecdim, size_t k, size_t nprobe) 
{
    const size_t nlist = 1024;
    std::vector<CoarseResultG> coarse_res;
    coarse_res.reserve(nlist);

    for (size_t c = 0; c < nlist; ++c) {
        float dist = l2_dist_96_simd_tk(query, g_coarse_centroids_g + c * vecdim);
        coarse_res.push_back({dist, static_cast<uint32_t>(c)});
    }

    size_t selected_nprobe = nprobe;
    size_t selected_rerank = 400;

    // Query-Adaptive IVF-PQ:
    // If nprobe == 0, select nprobe and rerank_k according to query difficulty.
    if (nprobe == 0) {
        std::nth_element(
            coarse_res.begin(),
            coarse_res.begin() + 1,
            coarse_res.end()
        );

        float d1 = coarse_res[0].dist;
        float d2 = coarse_res[1].dist;

        if (d2 < d1) {
            std::swap(d1, d2);
        }

        float gap_ratio = (d2 - d1) / (std::fabs(d1) + 1e-6f);

        if (gap_ratio >= 0.25f) {
            // easy query: nearest centroid is much closer
            selected_nprobe = 32;
            selected_rerank = 300;
            g_adaptive_easy_task.fetch_add(1, std::memory_order_relaxed);
        } else if (gap_ratio >= 0.10f) {
            // medium query: use original balanced setting
            selected_nprobe = 64;
            selected_rerank = 400;
            g_adaptive_medium_task.fetch_add(1, std::memory_order_relaxed);
        } else {
            // hard query: near cluster boundary, search more clusters
            selected_nprobe = 96;
            selected_rerank = 600;
            g_adaptive_hard_task.fetch_add(1, std::memory_order_relaxed);
        }

        g_adaptive_total_task.fetch_add(1, std::memory_order_relaxed);
        g_adaptive_sum_nprobe_task.fetch_add(selected_nprobe, std::memory_order_relaxed);
        g_adaptive_sum_rerank_task.fetch_add(selected_rerank, std::memory_order_relaxed);
    }

    size_t actual_nprobe = (selected_nprobe < nlist) ? selected_nprobe : nlist;
    if (actual_nprobe < nlist) {
        std::nth_element(coarse_res.begin(), coarse_res.begin() + actual_nprobe, coarse_res.end());
    }

    float lut[8][256];
    for (int m = 0; m < 8; ++m) {
        for (int j = 0; j < 256; ++j) {
            lut[m][j] = l2_dist_12_simd_tk(query + m * 12, g_pq_centroids_g + m * 256 * 12 + j * 12);
        }
    }

    size_t rerank_k = std::max<size_t>(selected_rerank, k);
    std::priority_queue<FineResultG> candidate_heap;
    float current_threshold = std::numeric_limits<float>::max();

    for (size_t p = 0; p < actual_nprobe; ++p) {
        uint32_t c = coarse_res[p].id;
        const auto& bucket = g_ivf_pq_lists_g[c];
        
        for (size_t i = 0; i < bucket.size(); ++i) {
            const auto& node = bucket[i];
            float dist = lut[0][node.code[0]] + lut[1][node.code[1]] + lut[2][node.code[2]] + lut[3][node.code[3]] +
                         lut[4][node.code[4]] + lut[5][node.code[5]] + lut[6][node.code[6]] + lut[7][node.code[7]];
            
            if (candidate_heap.size() < rerank_k) {
                candidate_heap.push({dist, node.id});
                if (candidate_heap.size() == rerank_k) current_threshold = candidate_heap.top().dist;
            } else if (dist < current_threshold) {
                candidate_heap.pop();
                candidate_heap.push({dist, node.id});
                current_threshold = candidate_heap.top().dist;
            }
        }
    }

    std::priority_queue<FineResultG> final_heap;
    float final_threshold = std::numeric_limits<float>::max();

    while (!candidate_heap.empty()) {
        uint32_t id = candidate_heap.top().id;
        candidate_heap.pop();
        float exact_dist = l2_dist_96_simd_tk(query, base + id * vecdim);
        if (final_heap.size() < k) {
            final_heap.push({exact_dist, id});
            if (final_heap.size() == k) final_threshold = final_heap.top().dist;
        } else if (exact_dist < final_threshold) {
            final_heap.pop();
            final_heap.push({exact_dist, id});
            final_threshold = final_heap.top().dist;
        }
    }
    return final_heap;
}
