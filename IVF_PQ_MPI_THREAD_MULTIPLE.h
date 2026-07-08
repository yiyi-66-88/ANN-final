#pragma once
#include "IVF_PQ_MPI_OMP.h"
#include <vector>
#include <queue>
#include <limits>
#include <cstddef>

struct ThreadRange {
    size_t start = 0;
    size_t count = 0;
};

struct ThreadRangeResults {
    ThreadRange range;
    std::vector<FineResultG> results;
};

inline ThreadRange split_query_range_for_thread(size_t total_queries, int tid, int num_threads) {
    size_t base = total_queries / static_cast<size_t>(num_threads);
    size_t rem = total_queries % static_cast<size_t>(num_threads);
    size_t start = static_cast<size_t>(tid) * base + std::min<size_t>(static_cast<size_t>(tid), rem);
    size_t count = base + (static_cast<size_t>(tid) < rem ? 1 : 0);
    return {start, count};
}

inline ThreadRangeResults compute_thread_range_results_multiple(
    const float* local_base,
    const float* test_query,
    size_t total_queries,
    size_t vecdim,
    size_t local_base_number,
    size_t k,
    size_t nprobe,
    size_t global_offset,
    int tid,
    int num_threads)
{
    ThreadRangeResults out;
    out.range = split_query_range_for_thread(total_queries, tid, num_threads);
    out.results.resize(out.range.count * k, {std::numeric_limits<float>::max(), 0});

    for (size_t i = 0; i < out.range.count; ++i) {
        const size_t q = out.range.start + i;
        const float* query = test_query + q * vecdim;
        auto local_heap = search_ivf_pq_single_query(local_base, query, local_base_number, vecdim, k, nprobe);
        auto local_results = drain_and_offset_heap_omp(local_heap, k, global_offset);
        for (size_t j = 0; j < k; ++j) {
            out.results[i * k + j] = local_results[j];
        }
    }

    return out;
}

inline void merge_thread_range_results_into_heaps(
    const ThreadRangeResults& thread_results,
    std::vector<std::priority_queue<FineResultG>>& final_heaps,
    size_t k)
{
    for (size_t i = 0; i < thread_results.range.count; ++i) {
        const size_t q = thread_results.range.start + i;
        for (size_t j = 0; j < k; ++j) {
            FineResultG item = thread_results.results[i * k + j];
            if (item.dist != std::numeric_limits<float>::max()) {
                final_heaps[q].push(item);
                if (final_heaps[q].size() > k) {
                    final_heaps[q].pop();
                }
            }
        }
    }
}
