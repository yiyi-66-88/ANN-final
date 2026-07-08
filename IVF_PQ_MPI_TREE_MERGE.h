#pragma once
#include "IVF_PQ_MPI_BLOCKING_BATCH.h"
#include <mpi.h>
#include <vector>
#include <queue>
#include <limits>
#include <cstddef>

inline void merge_two_local_batches_tree(
    std::vector<FineResultG>& dst,
    const std::vector<FineResultG>& src,
    size_t batch_count,
    size_t k)
{
    for (size_t q = 0; q < batch_count; ++q) {
        std::priority_queue<FineResultG> heap;
        for (size_t i = 0; i < k; ++i) {
            FineResultG a = dst[q * k + i];
            if (a.dist != std::numeric_limits<float>::max()) {
                heap.push(a);
                if (heap.size() > k) heap.pop();
            }
            FineResultG b = src[q * k + i];
            if (b.dist != std::numeric_limits<float>::max()) {
                heap.push(b);
                if (heap.size() > k) heap.pop();
            }
        }

        std::vector<FineResultG> merged(k, {std::numeric_limits<float>::max(), 0});
        size_t count = 0;
        while (!heap.empty() && count < k) {
            merged[count++] = heap.top();
            heap.pop();
        }
        for (size_t i = 0; i < k; ++i) {
            dst[q * k + i] = merged[i];
        }
    }
}

inline bool tree_merge_query_batch(
    std::vector<FineResultG>& local_results,
    size_t batch_count,
    size_t k,
    int rank,
    int num_procs,
    MPI_Comm comm)
{
    const int payload_bytes = static_cast<int>(batch_count * k * sizeof(FineResultG));
    for (int step = 1; step < num_procs; step <<= 1) {
        if ((rank % (step << 1)) == 0) {
            int partner = rank + step;
            if (partner < num_procs) {
                std::vector<FineResultG> incoming(batch_count * k);
                MPI_Recv(incoming.data(), payload_bytes, MPI_BYTE, partner, 3000 + step, comm, MPI_STATUS_IGNORE);
                merge_two_local_batches_tree(local_results, incoming, batch_count, k);
            }
        } else {
            int partner = rank - step;
            MPI_Send(local_results.data(), payload_bytes, MPI_BYTE, partner, 3000 + step, comm);
            return false;
        }
    }
    return rank == 0;
}

inline void store_tree_batch_at_root(
    const std::vector<FineResultG>& root_results,
    std::vector<std::priority_queue<FineResultG>>& final_heaps,
    size_t batch_start,
    size_t batch_count,
    size_t k)
{
    for (size_t q = 0; q < batch_count; ++q) {
        std::priority_queue<FineResultG> heap;
        for (size_t i = 0; i < k; ++i) {
            FineResultG item = root_results[q * k + i];
            if (item.dist != std::numeric_limits<float>::max()) {
                heap.push(item);
                if (heap.size() > k) heap.pop();
            }
        }
        final_heaps[batch_start + q] = heap;
    }
}
