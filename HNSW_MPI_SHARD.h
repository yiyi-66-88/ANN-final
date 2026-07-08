#pragma once
#include "hnswlib/hnswlib/hnswlib.h"
#include <algorithm>
#include <cstdint>
#include <limits>
#include <queue>
#include <vector>

struct HnswMPIResult {
    float dist;
    uint32_t id;
    bool operator<(const HnswMPIResult& other) const {
        return dist < other.dist;
    }
};

inline hnswlib::HierarchicalNSW<float>* build_contiguous_shard_hnsw(
    hnswlib::L2Space& space,
    const float* base,
    size_t vecdim,
    size_t shard_offset,
    size_t shard_size,
    size_t M,
    size_t ef_construction,
    size_t ef_search)
{
    auto* index = new hnswlib::HierarchicalNSW<float>(&space, shard_size, M, ef_construction);
    for (size_t local_id = 0; local_id < shard_size; ++local_id) {
        const size_t global_id = shard_offset + local_id;
        index->addPoint(base + global_id * vecdim, global_id);
    }
    index->setEf(ef_search);
    return index;
}

inline std::vector<HnswMPIResult> drain_hnsw_result_heap(
    std::priority_queue<std::pair<float, hnswlib::labeltype>>& heap,
    size_t k)
{
    std::vector<HnswMPIResult> results(k, {std::numeric_limits<float>::max(), 0});
    size_t count = 0;
    while (!heap.empty() && count < k) {
        results[count] = {heap.top().first, static_cast<uint32_t>(heap.top().second)};
        heap.pop();
        ++count;
    }
    return results;
}

inline std::vector<HnswMPIResult> search_hnsw_query_batch_shard(
    const hnswlib::HierarchicalNSW<float>* index,
    const float* queries,
    size_t batch_start,
    size_t batch_count,
    size_t vecdim,
    size_t k)
{
    std::vector<HnswMPIResult> local_results(batch_count * k, {std::numeric_limits<float>::max(), 0});
    for (size_t i = 0; i < batch_count; ++i) {
        auto heap = index->searchKnn(queries + (batch_start + i) * vecdim, k);
        auto query_results = drain_hnsw_result_heap(heap, k);
        for (size_t j = 0; j < k; ++j) {
            local_results[i * k + j] = query_results[j];
        }
    }
    return local_results;
}

inline void merge_hnsw_gathered_batch(
    const std::vector<HnswMPIResult>& gathered,
    std::vector<std::priority_queue<HnswMPIResult>>& final_heaps,
    size_t batch_start,
    size_t batch_count,
    size_t k,
    int num_procs)
{
    for (size_t q = 0; q < batch_count; ++q) {
        std::priority_queue<HnswMPIResult> global_heap;
        for (int p = 0; p < num_procs; ++p) {
            const size_t base = (static_cast<size_t>(p) * batch_count + q) * k;
            for (size_t i = 0; i < k; ++i) {
                const HnswMPIResult item = gathered[base + i];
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
