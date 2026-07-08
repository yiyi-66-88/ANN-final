#pragma once
#include "HNSW_MPI_ON_HNSW.h"
#include "HNSW_MPI_IVF_KMEANS.h"
#include <cstdint>
#include <limits>
#include <vector>

inline HnswOnHnswIndex build_mpi_hnsw_on_hnsw_kmeans_index(
    hnswlib::L2Space& data_space,
    hnswlib::L2Space& router_space,
    const float* base,
    size_t base_number,
    size_t vecdim,
    size_t M,
    size_t ef_construction,
    size_t ef_search,
    int rank,
    int num_procs)
{
    HnswOnHnswIndex out;
    out.partitions = HNSW_PARTITIONS;
    out.vecdim = vecdim;
    out.partition_to_local.assign(HNSW_PARTITIONS, -1);

    train_sampled_kmeans_centroids(base, base_number, vecdim, HNSW_PARTITIONS, out.centroids);

    out.router = new hnswlib::HierarchicalNSW<float>(
        &router_space, HNSW_PARTITIONS, HNSW_ROUTER_M, HNSW_ROUTER_EF_CONSTRUCTION);
    for (size_t p = 0; p < HNSW_PARTITIONS; ++p) {
        out.router->addPoint(out.centroids.data() + p * vecdim, p);
    }
    out.router->setEf(HNSW_ROUTER_EF_SEARCH);

    std::vector<std::vector<uint32_t>> owned_partition_ids(HNSW_PARTITIONS);
    for (size_t id = 0; id < base_number; ++id) {
        const uint32_t partition_id = hnsw_ivf_nearest_centroid(
            base + id * vecdim, out.centroids.data(), HNSW_PARTITIONS, vecdim);
        if ((partition_id % static_cast<uint32_t>(num_procs)) == static_cast<uint32_t>(rank)) {
            owned_partition_ids[partition_id].push_back(static_cast<uint32_t>(id));
        }
    }

    for (size_t p = 0; p < HNSW_PARTITIONS; ++p) {
        if (owned_partition_ids[p].empty()) {
            continue;
        }

        HnswPartitionIndex part;
        part.partition_id = static_cast<uint32_t>(p);
        part.start = 0;
        part.size = owned_partition_ids[p].size();
        part.index = new hnswlib::HierarchicalNSW<float>(&data_space, part.size, M, ef_construction);

        for (uint32_t global_id : owned_partition_ids[p]) {
            part.index->addPoint(base + static_cast<size_t>(global_id) * vecdim, global_id);
        }
        part.index->setEf(ef_search);

        out.partition_to_local[p] = static_cast<int>(out.local_partitions.size());
        out.local_partitions.push_back(part);
    }

    return out;
}

inline size_t local_hnsw_on_hnsw_partition_points(const HnswOnHnswIndex& index) {
    size_t total = 0;
    for (const auto& part : index.local_partitions) {
        total += part.size;
    }
    return total;
}
