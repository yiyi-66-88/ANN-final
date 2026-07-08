#pragma once
#include "HNSW_MPI_SHARD.h"
#include <limits>
#include <vector>

inline std::vector<HnswMPIResult> search_hnsw_query_batch_shard_omp(
    const hnswlib::HierarchicalNSW<float>* index,
    const float* queries,
    size_t batch_start,
    size_t batch_count,
    size_t vecdim,
    size_t k)
{
    std::vector<HnswMPIResult> local_results(batch_count * k, {std::numeric_limits<float>::max(), 0});

    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t i = 0; i < batch_count; ++i) {
        auto heap = index->searchKnn(queries + (batch_start + i) * vecdim, k);
        auto query_results = drain_hnsw_result_heap(heap, k);
        for (size_t j = 0; j < k; ++j) {
            local_results[i * k + j] = query_results[j];
        }
    }

    return local_results;
}
