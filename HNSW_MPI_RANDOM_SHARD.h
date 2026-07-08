#pragma once
#include "HNSW_MPI_SHARD.h"
#include <cstdint>
#include <limits>
#include <queue>
#include <vector>

inline uint32_t hnsw_hash32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}

inline hnswlib::HierarchicalNSW<float>* build_random_shard_hnsw(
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
    owned_ids.reserve(base_number / static_cast<size_t>(num_procs) + 1);
    for (size_t id = 0; id < base_number; ++id) {
        const uint32_t owner = hnsw_hash32(static_cast<uint32_t>(id)) % static_cast<uint32_t>(num_procs);
        if (owner == static_cast<uint32_t>(rank)) {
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
