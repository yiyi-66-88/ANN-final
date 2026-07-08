#pragma once
#include "HNSW_MPI_SHARD.h"
#include <algorithm>
#include <cstdint>
#include <limits>
#include <queue>
#include <vector>

#ifndef HNSW_PARTITIONS
#define HNSW_PARTITIONS 8
#endif

#ifndef HNSW_ROUTE_TOPP
#define HNSW_ROUTE_TOPP 2
#endif

#ifndef HNSW_ROUTER_M
#define HNSW_ROUTER_M 8
#endif

#ifndef HNSW_ROUTER_EF_CONSTRUCTION
#define HNSW_ROUTER_EF_CONSTRUCTION 100
#endif

#ifndef HNSW_ROUTER_EF_SEARCH
#define HNSW_ROUTER_EF_SEARCH 16
#endif

struct HnswPartitionIndex {
    uint32_t partition_id = 0;
    size_t start = 0;
    size_t size = 0;
    hnswlib::HierarchicalNSW<float>* index = nullptr;
};

struct HnswOnHnswIndex {
    size_t partitions = 0;
    size_t vecdim = 0;
    std::vector<float> centroids;
    hnswlib::HierarchicalNSW<float>* router = nullptr;
    std::vector<int> partition_to_local;
    std::vector<HnswPartitionIndex> local_partitions;
};

inline void compute_contiguous_partition_centroids(
    const float* base,
    size_t base_number,
    size_t vecdim,
    size_t partitions,
    std::vector<float>& centroids)
{
    centroids.assign(partitions * vecdim, 0.0f);
    for (size_t p = 0; p < partitions; ++p) {
        const size_t start = p * base_number / partitions;
        const size_t end = (p + 1) * base_number / partitions;
        const size_t count = end - start;
        if (count == 0) {
            continue;
        }

        float* centroid = centroids.data() + p * vecdim;
        for (size_t id = start; id < end; ++id) {
            const float* vec = base + id * vecdim;
            for (size_t d = 0; d < vecdim; ++d) {
                centroid[d] += vec[d];
            }
        }
        const float inv_count = 1.0f / static_cast<float>(count);
        for (size_t d = 0; d < vecdim; ++d) {
            centroid[d] *= inv_count;
        }
    }
}

inline HnswOnHnswIndex build_mpi_hnsw_on_hnsw_index(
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

    compute_contiguous_partition_centroids(base, base_number, vecdim, HNSW_PARTITIONS, out.centroids);

    out.router = new hnswlib::HierarchicalNSW<float>(
        &router_space, HNSW_PARTITIONS, HNSW_ROUTER_M, HNSW_ROUTER_EF_CONSTRUCTION);
    for (size_t p = 0; p < HNSW_PARTITIONS; ++p) {
        out.router->addPoint(out.centroids.data() + p * vecdim, p);
    }
    out.router->setEf(HNSW_ROUTER_EF_SEARCH);

    for (size_t p = 0; p < HNSW_PARTITIONS; ++p) {
        if ((p % static_cast<size_t>(num_procs)) != static_cast<size_t>(rank)) {
            continue;
        }

        HnswPartitionIndex part;
        part.partition_id = static_cast<uint32_t>(p);
        part.start = p * base_number / HNSW_PARTITIONS;
        const size_t end = (p + 1) * base_number / HNSW_PARTITIONS;
        part.size = end - part.start;
        if (part.size == 0) {
            continue;
        }

        part.index = new hnswlib::HierarchicalNSW<float>(&data_space, part.size, M, ef_construction);
        for (size_t local = 0; local < part.size; ++local) {
            const size_t global_id = part.start + local;
            part.index->addPoint(base + global_id * vecdim, global_id);
        }
        part.index->setEf(ef_search);

        out.partition_to_local[p] = static_cast<int>(out.local_partitions.size());
        out.local_partitions.push_back(part);
    }

    return out;
}

inline void free_mpi_hnsw_on_hnsw_index(HnswOnHnswIndex& index) {
    delete index.router;
    index.router = nullptr;
    for (auto& part : index.local_partitions) {
        delete part.index;
        part.index = nullptr;
    }
    index.local_partitions.clear();
}

inline std::vector<HnswMPIResult> search_hnsw_on_hnsw_batch_omp(
    const HnswOnHnswIndex& index,
    const float* queries,
    size_t batch_start,
    size_t batch_count,
    size_t vecdim,
    size_t k)
{
    std::vector<HnswMPIResult> local_results(batch_count * k, {std::numeric_limits<float>::max(), 0});

    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t i = 0; i < batch_count; ++i) {
        const float* query = queries + (batch_start + i) * vecdim;
        auto route_heap = index.router->searchKnn(query, HNSW_ROUTE_TOPP);

        std::priority_queue<HnswMPIResult> query_heap;
        while (!route_heap.empty()) {
            const uint32_t partition_id = static_cast<uint32_t>(route_heap.top().second);
            route_heap.pop();

            const int local_partition_id = index.partition_to_local[partition_id];
            if (local_partition_id < 0) {
                continue;
            }

            auto hnsw_heap = index.local_partitions[local_partition_id].index->searchKnn(query, k);
            while (!hnsw_heap.empty()) {
                query_heap.push({hnsw_heap.top().first, static_cast<uint32_t>(hnsw_heap.top().second)});
                if (query_heap.size() > k) {
                    query_heap.pop();
                }
                hnsw_heap.pop();
            }
        }

        size_t count = 0;
        while (!query_heap.empty() && count < k) {
            local_results[i * k + count] = query_heap.top();
            query_heap.pop();
            ++count;
        }
    }

    return local_results;
}
