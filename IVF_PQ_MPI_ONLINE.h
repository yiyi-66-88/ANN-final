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

inline float l2_dist_96_simd_on(const float* __restrict a, const float* __restrict b) {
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

inline float l2_dist_12_simd_on(const float* __restrict a, const float* __restrict b) {
    float32x4_t d0 = vsubq_f32(vld1q_f32(a), vld1q_f32(b));
    float32x4_t d1 = vsubq_f32(vld1q_f32(a + 4), vld1q_f32(b + 4));
    float32x4_t d2 = vsubq_f32(vld1q_f32(a + 8), vld1q_f32(b + 8));
    float32x4_t acc = vmulq_f32(d0, d0);
    acc = vfmaq_f32(acc, d1, d1);
    acc = vfmaq_f32(acc, d2, d2);
    return vaddvq_f32(acc);
}

inline void init_ivf_pq_global_online(const float* base, size_t base_number, size_t vecdim) {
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
                float d = l2_dist_96_simd_on(base + i * vecdim, g_coarse_centroids_g + c * vecdim);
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
                    float d = l2_dist_12_simd_on(base + i * 96 + m * 12, g_pq_centroids_g + m * 256 * 12 + k * 12);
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
            float d = l2_dist_96_simd_on(base + i * vecdim, g_coarse_centroids_g + c * vecdim);
            if (d < min_c_d) { min_c_d = d; best_c = c; }
        }
        PQNodeG node;
        node.id = i;
        for (int m = 0; m < 8; ++m) {
            float min_k_d = std::numeric_limits<float>::max();
            int best_k = 0;
            for (int k = 0; k < 256; ++k) {
                float d = l2_dist_12_simd_on(base + i * 96 + m * 12, g_pq_centroids_g + m * 256 * 12 + k * 12);
                if (d < min_k_d) { min_k_d = d; best_k = k; }
            }
            node.code[m] = best_k;
        }
        g_ivf_pq_lists_g[best_c].push_back(node);
    }
    g_ivf_pq_g_init = true;
}

inline std::priority_queue<FineResultG> search_ivf_pq_cluster_parallel(
    const float* __restrict base, const float* __restrict query, 
    size_t base_number, size_t vecdim, size_t k, size_t nprobe) 
{
    const size_t nlist = 1024;
    std::vector<CoarseResultG> coarse_res;
    coarse_res.reserve(nlist);

    for (size_t c = 0; c < nlist; ++c) {
        float dist = l2_dist_96_simd_on(query, g_coarse_centroids_g + c * vecdim);
        coarse_res.push_back({dist, static_cast<uint32_t>(c)});
    }

    size_t actual_nprobe = (nprobe < nlist) ? nprobe : nlist;
    if (actual_nprobe < nlist) {
        std::nth_element(coarse_res.begin(), coarse_res.begin() + actual_nprobe, coarse_res.end());
    }

    float lut[8][256];
    for (int m = 0; m < 8; ++m) {
        for (int j = 0; j < 256; ++j) {
            lut[m][j] = l2_dist_12_simd_on(query + m * 12, g_pq_centroids_g + m * 256 * 12 + j * 12);
        }
    }

    size_t rerank_k = std::max<size_t>(400, k);
    int max_threads = omp_get_max_threads();
    std::vector<std::priority_queue<FineResultG>> local_heaps(max_threads);

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        std::priority_queue<FineResultG> t_heap;
        float t_threshold = std::numeric_limits<float>::max();

        #pragma omp for nowait schedule(dynamic, 1)
        for (size_t p = 0; p < actual_nprobe; ++p) {
            uint32_t c = coarse_res[p].id;
            const auto& bucket = g_ivf_pq_lists_g[c];
            
            for (size_t i = 0; i < bucket.size(); ++i) {
                const auto& node = bucket[i];
                float dist = lut[0][node.code[0]] + lut[1][node.code[1]] + lut[2][node.code[2]] + lut[3][node.code[3]] +
                             lut[4][node.code[4]] + lut[5][node.code[5]] + lut[6][node.code[6]] + lut[7][node.code[7]];
                
                if (t_heap.size() < rerank_k) {
                    t_heap.push({dist, node.id});
                    if (t_heap.size() == rerank_k) t_threshold = t_heap.top().dist;
                } else if (dist < t_threshold) {
                    t_heap.pop();
                    t_heap.push({dist, node.id});
                    t_threshold = t_heap.top().dist;
                }
            }
        }
        local_heaps[tid] = std::move(t_heap);
    }

    std::priority_queue<FineResultG> candidate_heap;
    for (int i = 0; i < max_threads; ++i) {
        while (!local_heaps[i].empty()) {
            candidate_heap.push(local_heaps[i].top());
            local_heaps[i].pop();
            if (candidate_heap.size() > rerank_k) candidate_heap.pop();
        }
    }

    std::priority_queue<FineResultG> final_heap;
    float final_threshold = std::numeric_limits<float>::max();

    while (!candidate_heap.empty()) {
        uint32_t id = candidate_heap.top().id;
        candidate_heap.pop();

        float exact_dist = l2_dist_96_simd_on(query, base + id * vecdim);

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

inline std::vector<FineResultG> drain_and_offset_heap_online(std::priority_queue<FineResultG>& heap, size_t k_needed, size_t global_offset) {
    std::vector<FineResultG> res(k_needed, {std::numeric_limits<float>::max(), 0});
    int count = 0;
    while (!heap.empty() && count < k_needed) {
        res[count] = heap.top();
        res[count].id += global_offset;
        heap.pop();
        count++;
    }
    return res;
}
