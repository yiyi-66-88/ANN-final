#pragma once
#include "IVF_PQ_MPI_BLOCKING_BATCH.h"
#include <mpi.h>
#include <vector>
#include <queue>
#include <cstddef>

struct IgatherBatchSlot {
    std::vector<FineResultG> sendbuf;
    std::vector<FineResultG> recvbuf;
    MPI_Request request = MPI_REQUEST_NULL;
    size_t batch_start = 0;
    size_t batch_count = 0;
    bool active = false;
};

inline void wait_and_merge_igather_slot(
    IgatherBatchSlot& slot,
    std::vector<std::priority_queue<FineResultG>>& final_heaps,
    size_t k,
    int rank,
    int num_procs)
{
    if (!slot.active) return;
    MPI_Wait(&slot.request, MPI_STATUS_IGNORE);
    if (rank == 0) {
        merge_gathered_query_batch_blocking(
            slot.recvbuf, final_heaps, slot.batch_start, slot.batch_count, k, num_procs);
    }
    slot.active = false;
}
