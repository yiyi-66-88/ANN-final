#pragma once
#include "HNSW_MPI_SHARD.h"
#include <cstdint>
#include <vector>

#ifndef HNSW_BLOCK_SIZE
#define HNSW_BLOCK_SIZE 1024
#endif

inline hnswlib::HierarchicalNSW<float>* build_block_cyclic_shard_hnsw(
    hnswlib::L2Space& space,
    const float* base,
    size_t base_number,
    size_t vecdim,
    size_t M,
    size_t ef_construction,
    size_t ef_search,
    int rank,
    int num_procs,
    size_t& shard_size)
{
    std::vector<uint32_t> owned_ids;
    owned_ids.reserve(base_number / static_cast<size_t>(num_procs) + HNSW_BLOCK_SIZE);

    for (size_t id = 0; id < base_number; ++id) {
        const size_t block_id = id / HNSW_BLOCK_SIZE;
        const int owner = static_cast<int>(block_id % static_cast<size_t>(num_procs));
        if (owner == rank) {
            owned_ids.push_back(static_cast<uint32_t>(id));
        }
    }

    shard_size = owned_ids.size();
    auto* index = new hnswlib::HierarchicalNSW<float>(&space, shard_size, M, ef_construction);
    for (uint32_t global_id : owned_ids) {
        index->addPoint(base + static_cast<size_t>(global_id) * vecdim, global_id);
    }
    index->setEf(ef_search);
    return index;
}
