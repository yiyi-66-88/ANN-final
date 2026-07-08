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
#include <pthread.h>
#include "wrapper.h"

static std::vector<std::vector<uint32_t>> g_ivf_lists;
static float* g_coarse_centroids = nullptr;
static bool g_ivf_initialized = false;

inline float l2_dist_96(const float* __restrict a, const float* __restrict b) {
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

inline void lazy_init_ivf(const float* __restrict base, size_t base_number, size_t vecdim) {
    if (g_ivf_initialized) return;
    const size_t nlist = 1024;
    g_coarse_centroids = new float[nlist * vecdim];
    g_ivf_lists.resize(nlist);

    for (size_t i = 0; i < nlist; ++i) {
        size_t idx = (i * 131) % base_number;
        for (size_t d = 0; d < vecdim; ++d) g_coarse_centroids[i * vecdim + d] = base[idx * vecdim + d];
    }

    std::vector<size_t> counts(nlist, 0);
    std::vector<float> new_centroids(nlist * vecdim, 0.0f);

    for (int iter = 0; iter < 10; ++iter) {
        std::fill(counts.begin(), counts.end(), 0);
        std::fill(new_centroids.begin(), new_centroids.end(), 0.0f);

        #pragma omp parallel
        {
            std::vector<size_t> local_counts(nlist, 0);
            std::vector<float> local_new_centroids(nlist * vecdim, 0.0f);
            #pragma omp for
            for (size_t i = 0; i < base_number; ++i) {
                float min_dist = std::numeric_limits<float>::max();
                size_t best_c = 0;
                for (size_t c = 0; c < nlist; ++c) {
                    float dist = l2_dist_96(base + i * vecdim, g_coarse_centroids + c * vecdim);
                    if (dist < min_dist) { min_dist = dist; best_c = c; }
                }
                local_counts[best_c]++;
                for (size_t d = 0; d < vecdim; ++d) local_new_centroids[best_c * vecdim + d] += base[i * vecdim + d];
            }
            #pragma omp critical
            {
                for (size_t c = 0; c < nlist; ++c) {
                    counts[c] += local_counts[c];
                    for (size_t d = 0; d < vecdim; ++d) new_centroids[c * vecdim + d] += local_new_centroids[c * vecdim + d];
                }
            }
        }
        for (size_t c = 0; c < nlist; ++c) {
            if (counts[c] > 0) {
                for (size_t d = 0; d < vecdim; ++d) g_coarse_centroids[c * vecdim + d] = new_centroids[c * vecdim + d] / counts[c];
            }
        }
    }

    int max_threads = omp_get_max_threads();
    std::vector<std::vector<std::vector<uint32_t>>> local_lists(max_threads, std::vector<std::vector<uint32_t>>(nlist));

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        #pragma omp for
        for (size_t i = 0; i < base_number; ++i) {
            float min_dist = std::numeric_limits<float>::max();
            size_t best_c = 0;
            for (size_t c = 0; c < nlist; ++c) {
                float dist = l2_dist_96(base + i * vecdim, g_coarse_centroids + c * vecdim);
                if (dist < min_dist) { min_dist = dist; best_c = c; }
            }
            local_lists[tid][best_c].push_back(i);
        }
    }

    for (int t = 0; t < max_threads; ++t) {
        for (size_t c = 0; c < nlist; ++c) {
            g_ivf_lists[c].insert(g_ivf_lists[c].end(), local_lists[t][c].begin(), local_lists[t][c].end());
        }
    }
    g_ivf_initialized = true;
}

struct CoarseResultF32 {
    float dist; uint32_t id;
    bool operator<(const CoarseResultF32& other) const { return dist < other.dist; }
};

struct FineResult {
    float dist; uint32_t id;
    bool operator<(const FineResult& other) const { return dist < other.dist; }
};

struct PthreadTaskArgs {
    const float* base;
    const float* queries;
    size_t vecdim;
    size_t k;
    size_t nprobe;
    size_t start_q;
    size_t end_q;
    std::vector<std::priority_queue<FineResult>>* batch_results;
};

inline void* ivf_worker_thread(void* arg) {
    PthreadTaskArgs* task = static_cast<PthreadTaskArgs*>(arg);
    const size_t nlist = 1024;

    for (size_t q = task->start_q; q < task->end_q; ++q) {
        const float* query = task->queries + q * task->vecdim;
        std::vector<CoarseResultF32> coarse_res;
        coarse_res.reserve(nlist);

        for (size_t c = 0; c < nlist; ++c) {
            float dist = l2_dist_96(query, g_coarse_centroids + c * task->vecdim);
            coarse_res.push_back({dist, static_cast<uint32_t>(c)});
        }

        size_t actual_nprobe = (task->nprobe < nlist) ? task->nprobe : nlist;
        std::nth_element(coarse_res.begin(), coarse_res.begin() + actual_nprobe, coarse_res.end());

        std::priority_queue<FineResult> fine_heap;
        float current_threshold = std::numeric_limits<float>::max();

        for (size_t p = 0; p < actual_nprobe; ++p) {
            uint32_t c = coarse_res[p].id;
            const auto& bucket = g_ivf_lists[c];

            for (size_t i = 0; i < bucket.size(); ++i) {
                uint32_t id = bucket[i];
                if (i + 1 < bucket.size()) __builtin_prefetch(task->base + bucket[i+1] * task->vecdim, 0, 3);
                
                float dist = l2_dist_96(query, task->base + id * task->vecdim);

                if (fine_heap.size() < task->k) {
                    fine_heap.push({dist, id});
                    if (fine_heap.size() == task->k) current_threshold = fine_heap.top().dist;
                } else if (dist < current_threshold) {
                    fine_heap.pop();
                    fine_heap.push({dist, id});
                    current_threshold = fine_heap.top().dist;
                }
            }
        }
        (*(task->batch_results))[q] = std::move(fine_heap);
    }
    return nullptr;
}

inline std::vector<std::priority_queue<FineResult>> ivf_search_batch_pthread(
    const float* __restrict base, const float* __restrict queries,
    size_t base_number, size_t query_number, size_t vecdim, size_t k, size_t nprobe) 
{
    lazy_init_ivf(base, base_number, vecdim);
    std::vector<std::priority_queue<FineResult>> batch_results(query_number);

    int num_threads = 8;
    std::vector<pthread_t> threads(num_threads);
    std::vector<PthreadTaskArgs> args(num_threads);

    size_t chunk_size = query_number / num_threads;
    size_t remainder = query_number % num_threads;
    size_t current_start = 0;

    for (int t = 0; t < num_threads; ++t) {
        args[t].base = base;
        args[t].queries = queries;
        args[t].vecdim = vecdim;
        args[t].k = k;
        args[t].nprobe = nprobe;
        args[t].batch_results = &batch_results;
        
        args[t].start_q = current_start;
        size_t t_chunk = chunk_size + (t < remainder ? 1 : 0);
        args[t].end_q = current_start + t_chunk;
        current_start = args[t].end_q;

        pthread_create(&threads[t], nullptr, ivf_worker_thread, &args[t]);
    }

    for (int t = 0; t < num_threads; ++t) {
        pthread_join(threads[t], nullptr);
    }

    return batch_results;
}