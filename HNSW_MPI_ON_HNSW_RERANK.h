#pragma once
#include "HNSW_MPI_ON_HNSW_ADAPTIVE.h"
#include <algorithm>
#include <cstdint>
#include <limits>
#include <queue>
#include <vector>

#ifndef HNSW_RERANK_CANDIDATES
#define HNSW_RERANK_CANDIDATES 20
#endif

inline float exact_l2_distance_hnsw_rerank(const float* a, const float* b, size_t vecdim) {
    float acc = 0.0f;
    for (size_t d = 0; d < vecdim; ++d) {
        const float diff = a[d] - b[d];
        acc += diff * diff;
    }
    return acc;
}

inline std::vector<HnswMPIResult> search_hnsw_on_hnsw_rerank_batch_omp(
    const HnswOnHnswIndex& index,
    const float* base,
    const float* queries,
    size_t batch_start,
    size_t batch_count,
    size_t vecdim,
    size_t k,
    HnswAdaptiveSearchStats& stats)
{
    std::vector<HnswMPIResult> local_results(batch_count * k, {std::numeric_limits<float>::max(), 0});
    double searched_partitions = 0.0;
    const size_t candidate_k = std::max(k, static_cast<size_t>(HNSW_RERANK_CANDIDATES));

    #pragma omp parallel for schedule(dynamic, 1) reduction(+:searched_partitions)
    for (size_t i = 0; i < batch_count; ++i) {
        const float* query = queries + (batch_start + i) * vecdim;
        const auto selected_partitions = adaptive_exact_route_partitions(index, query, vecdim);
        searched_partitions += static_cast<double>(selected_partitions.size());

        std::vector<uint32_t> candidate_ids;
        candidate_ids.reserve(candidate_k * selected_partitions.size());

        for (uint32_t partition_id : selected_partitions) {
            const int local_partition_id = index.partition_to_local[partition_id];
            if (local_partition_id < 0) {
                continue;
            }

            auto hnsw_heap = index.local_partitions[local_partition_id].index->searchKnn(query, candidate_k);
            while (!hnsw_heap.empty()) {
                candidate_ids.push_back(static_cast<uint32_t>(hnsw_heap.top().second));
                hnsw_heap.pop();
            }
        }

        std::sort(candidate_ids.begin(), candidate_ids.end());
        candidate_ids.erase(std::unique(candidate_ids.begin(), candidate_ids.end()), candidate_ids.end());

        std::priority_queue<HnswMPIResult> query_heap;
        for (uint32_t id : candidate_ids) {
            const float dist = exact_l2_distance_hnsw_rerank(query, base + static_cast<size_t>(id) * vecdim, vecdim);
            query_heap.push({dist, id});
            if (query_heap.size() > k) {
                query_heap.pop();
            }
        }

        size_t count = 0;
        while (!query_heap.empty() && count < k) {
            local_results[i * k + count] = query_heap.top();
            query_heap.pop();
            ++count;
        }
    }

    stats.searched_partitions += searched_partitions;
    return local_results;
}
