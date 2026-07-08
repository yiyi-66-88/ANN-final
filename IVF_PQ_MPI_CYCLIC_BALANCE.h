#pragma once
#include "IVF_PQ_MPI_OMP.h"
#include "IVF_PQ_MPI_BLOCKING_BATCH.h"
#include <vector>
#include <queue>
#include <limits>
#include <cstddef>

inline std::vector<float> build_cyclic_local_base(
    const float* base,
    size_t base_number,
    size_t vecdim,
    int rank,
    int num_procs,
    size_t& local_base_number)
{
    local_base_number = 0;
    for (size_t id = static_cast<size_t>(rank); id < base_number; id += static_cast<size_t>(num_procs)) {
        ++local_base_number;
    }

    std::vector<float> local_base(local_base_number * vecdim);
    size_t local_id = 0;
    for (size_t id = static_cast<size_t>(rank); id < base_number; id += static_cast<size_t>(num_procs)) {
        const float* src = base + id * vecdim;
        float* dst = local_base.data() + local_id * vecdim;
        for (size_t d = 0; d < vecdim; ++d) {
            dst[d] = src[d];
        }
        ++local_id;
    }
    return local_base;
}

inline std::vector<FineResultG> drain_and_cyclic_map_heap(
    std::priority_queue<FineResultG>& heap,
    size_t k_needed,
    int rank,
    int num_procs)
{
    std::vector<FineResultG> res(k_needed, {std::numeric_limits<float>::max(), 0});
    size_t count = 0;
    while (!heap.empty() && count < k_needed) {
        res[count] = heap.top();
        res[count].id = static_cast<uint32_t>(
            static_cast<size_t>(rank) + static_cast<size_t>(res[count].id) * static_cast<size_t>(num_procs));
        heap.pop();
        ++count;
    }
    return res;
}

inline std::vector<FineResultG> compute_local_query_batch_cyclic(
    const float* local_base,
    const float* test_query,
    size_t batch_start,
    size_t batch_count,
    size_t vecdim,
    size_t local_base_number,
    size_t k,
    size_t nprobe,
    int rank,
    int num_procs)
{
    std::vector<FineResultG> results(batch_count * k, {std::numeric_limits<float>::max(), 0});

    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t i = 0; i < batch_count; ++i) {
        const float* query = test_query + (batch_start + i) * vecdim;
        auto local_heap = search_ivf_pq_single_query(local_base, query, local_base_number, vecdim, k, nprobe);
        auto local_results = drain_and_cyclic_map_heap(local_heap, k, rank, num_procs);
        for (size_t j = 0; j < k; ++j) {
            results[i * k + j] = local_results[j];
        }
    }

    return results;
}
