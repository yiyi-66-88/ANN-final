#pragma once
#include "IVF_PQ_MPI_OMP.h"
#include <vector>
#include <queue>
#include <limits>
#include <cstddef>

inline std::vector<FineResultG> compute_local_query_batch_blocking(
    const float* local_base,
    const float* test_query,
    size_t batch_start,
    size_t batch_count,
    size_t vecdim,
    size_t local_base_number,
    size_t k,
    size_t nprobe,
    size_t global_offset)
{
    std::vector<FineResultG> results(batch_count * k, {std::numeric_limits<float>::max(), 0});

    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t i = 0; i < batch_count; ++i) {
        const float* query = test_query + (batch_start + i) * vecdim;
        auto local_heap = search_ivf_pq_single_query(local_base, query, local_base_number, vecdim, k, nprobe);
        auto local_results = drain_and_offset_heap_omp(local_heap, k, global_offset);
        for (size_t j = 0; j < k; ++j) {
            results[i * k + j] = local_results[j];
        }
    }

    return results;
}

inline void merge_gathered_query_batch_blocking(
    const std::vector<FineResultG>& gathered,
    std::vector<std::priority_queue<FineResultG>>& final_heaps,
    size_t batch_start,
    size_t batch_count,
    size_t k,
    int num_procs)
{
    for (size_t q = 0; q < batch_count; ++q) {
        std::priority_queue<FineResultG> global_heap;
        for (int p = 0; p < num_procs; ++p) {
            const size_t base = (static_cast<size_t>(p) * batch_count + q) * k;
            for (size_t i = 0; i < k; ++i) {
                const FineResultG item = gathered[base + i];
                if (item.dist != std::numeric_limits<float>::max()) {
                    global_heap.push(item);
                    if (global_heap.size() > k) {
                        global_heap.pop();
                    }
                }
            }
        }
        final_heaps[batch_start + q] = global_heap;
    }
}
