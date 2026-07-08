#pragma once
#include "IVF_PQ_MPI_BLOCKING_BATCH.h"
#include <vector>
#include <queue>
#include <limits>
#include <cstddef>

inline void merge_rma_window_query_batch(
    const std::vector<FineResultG>& rma_buffer,
    std::vector<std::priority_queue<FineResultG>>& final_heaps,
    size_t batch_start,
    size_t batch_count,
    size_t k,
    size_t max_batch_count,
    int num_procs)
{
    for (size_t q = 0; q < batch_count; ++q) {
        std::priority_queue<FineResultG> global_heap;
        for (int p = 0; p < num_procs; ++p) {
            const size_t base = (static_cast<size_t>(p) * max_batch_count + q) * k;
            for (size_t i = 0; i < k; ++i) {
                const FineResultG item = rma_buffer[base + i];
                if (item.dist != std::numeric_limits<float>::max()) {
                    global_heap.push(item);
                    if (global_heap.size() > k) global_heap.pop();
                }
            }
        }
        final_heaps[batch_start + q] = global_heap;
    }
}
