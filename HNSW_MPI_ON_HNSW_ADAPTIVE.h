#pragma once
#include "HNSW_MPI_ON_HNSW_KMEANS.h"
#include <algorithm>
#include <cstdint>
#include <limits>
#include <queue>
#include <vector>

#ifndef HNSW_ROUTE_MINP
#define HNSW_ROUTE_MINP 2
#endif

#ifndef HNSW_ROUTE_MAXP
#define HNSW_ROUTE_MAXP 4
#endif

#ifndef HNSW_ROUTE_MARGIN
#define HNSW_ROUTE_MARGIN 1.25
#endif

struct HnswAdaptiveSearchStats {
    double searched_partitions = 0.0;
};

inline HnswOnHnswIndex build_mpi_hnsw_on_hnsw_adaptive_index(
    hnswlib::L2Space& data_space,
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
    out.router = nullptr;
    out.partition_to_local.assign(HNSW_PARTITIONS, -1);

    train_sampled_kmeans_centroids(base, base_number, vecdim, HNSW_PARTITIONS, out.centroids);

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

inline std::vector<uint32_t> adaptive_exact_route_partitions(
    const HnswOnHnswIndex& index,
    const float* query,
    size_t vecdim)
{
    std::vector<std::pair<float, uint32_t>> route;
    route.reserve(index.partitions);
    for (size_t p = 0; p < index.partitions; ++p) {
        route.push_back({
            hnsw_ivf_l2(query, index.centroids.data() + p * vecdim, vecdim),
            static_cast<uint32_t>(p)
        });
    }

    const size_t maxp = std::min<size_t>(HNSW_ROUTE_MAXP, index.partitions);
    if (maxp < route.size()) {
        std::nth_element(route.begin(), route.begin() + maxp, route.end());
    }
    std::sort(route.begin(), route.begin() + maxp);

    size_t actual_p = std::min<size_t>(HNSW_ROUTE_MINP, maxp);
    const float best = route.empty() ? 0.0f : route[0].first;
    const float threshold = best <= 1e-6f ? std::numeric_limits<float>::max()
                                          : best * static_cast<float>(HNSW_ROUTE_MARGIN);
    while (actual_p < maxp && route[actual_p].first <= threshold) {
        ++actual_p;
    }

    std::vector<uint32_t> selected(actual_p);
    for (size_t i = 0; i < actual_p; ++i) {
        selected[i] = route[i].second;
    }
    return selected;
}

inline std::vector<HnswMPIResult> search_hnsw_on_hnsw_adaptive_batch_omp(
    const HnswOnHnswIndex& index,
    const float* queries,
    size_t batch_start,
    size_t batch_count,
    size_t vecdim,
    size_t k,
    HnswAdaptiveSearchStats& stats)
{
    std::vector<HnswMPIResult> local_results(batch_count * k, {std::numeric_limits<float>::max(), 0});
    double searched_partitions = 0.0;

    #pragma omp parallel for schedule(dynamic, 1) reduction(+:searched_partitions)
    for (size_t i = 0; i < batch_count; ++i) {
        const float* query = queries + (batch_start + i) * vecdim;
        const auto selected_partitions = adaptive_exact_route_partitions(index, query, vecdim);
        searched_partitions += static_cast<double>(selected_partitions.size());

        std::priority_queue<HnswMPIResult> query_heap;
        for (uint32_t partition_id : selected_partitions) {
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

    stats.searched_partitions += searched_partitions;
    return local_results;
}
