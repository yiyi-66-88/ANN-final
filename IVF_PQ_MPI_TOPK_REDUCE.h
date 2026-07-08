#pragma once
#include "IVF_PQ_MPI_TREE_MERGE.h"
#include <mpi.h>
#include <queue>
#include <vector>
#include <limits>
#include <cstddef>

static size_t g_topk_reduce_k = 10;

inline void set_topk_reduce_k(size_t k) {
    g_topk_reduce_k = k;
}

inline void topk_reduce_op(void* invec, void* inoutvec, int* len, MPI_Datatype* datatype) {
    FineResultG* in = static_cast<FineResultG*>(invec);
    FineResultG* inout = static_cast<FineResultG*>(inoutvec);
    const int k = static_cast<int>(g_topk_reduce_k);

    for (int offset = 0; offset < *len; offset += k) {
        std::priority_queue<FineResultG> heap;
        for (int i = 0; i < k; ++i) {
            FineResultG a = inout[offset + i];
            if (a.dist != std::numeric_limits<float>::max()) {
                heap.push(a);
                if (heap.size() > static_cast<size_t>(k)) heap.pop();
            }
            FineResultG b = in[offset + i];
            if (b.dist != std::numeric_limits<float>::max()) {
                heap.push(b);
                if (heap.size() > static_cast<size_t>(k)) heap.pop();
            }
        }

        int count = 0;
        while (!heap.empty() && count < k) {
            inout[offset + count] = heap.top();
            heap.pop();
            ++count;
        }
        while (count < k) {
            inout[offset + count] = {std::numeric_limits<float>::max(), 0};
            ++count;
        }
    }
}

inline void create_fine_result_mpi_type(MPI_Datatype* fine_type) {
    MPI_Type_contiguous(static_cast<int>(sizeof(FineResultG)), MPI_BYTE, fine_type);
    MPI_Type_commit(fine_type);
}
