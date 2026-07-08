#pragma once
#include "HNSW_MPI_SHARD.h"
#include "hnswlib/hnswlib/hnswlib.h"
#include <algorithm>
#include <cstdint>
#include <limits>
#include <queue>
#include <vector>

struct HnswIVFClusterIndex {
    uint32_t cluster_id = 0;
    size_t size = 0;
    hnswlib::HierarchicalNSW<float>* index = nullptr;
};

struct HnswIVFIndex {
    size_t nlist = 0;
    size_t vecdim = 0;
    std::vector<float> centroids;
    std::vector<int> cluster_to_local;
    std::vector<HnswIVFClusterIndex> clusters;
};

inline float hnsw_ivf_l2(const float* a, const float* b, size_t dim) {
    float acc = 0.0f;
    for (size_t d = 0; d < dim; ++d) {
        const float diff = a[d] - b[d];
        acc += diff * diff;
    }
    return acc;
}

inline uint32_t hnsw_ivf_nearest_centroid(
    const float* vec,
    const float* centroids,
    size_t nlist,
    size_t vecdim)
{
    float best_dist = std::numeric_limits<float>::max();
    uint32_t best_id = 0;
    for (size_t c = 0; c < nlist; ++c) {
        const float dist = hnsw_ivf_l2(vec, centroids + c * vecdim, vecdim);
        if (dist < best_dist) {
            best_dist = dist;
            best_id = static_cast<uint32_t>(c);
        }
    }
    return best_id;
}

inline std::vector<uint32_t> hnsw_ivf_top_nprobe_centroids(
    const float* query,
    const float* centroids,
    size_t nlist,
    size_t vecdim,
    size_t nprobe)
{
    std::vector<std::pair<float, uint32_t>> coarse;
    coarse.reserve(nlist);
    for (size_t c = 0; c < nlist; ++c) {
        coarse.push_back({hnsw_ivf_l2(query, centroids + c * vecdim, vecdim), static_cast<uint32_t>(c)});
    }
    const size_t actual_nprobe = std::min(nprobe, nlist);
    if (actual_nprobe < nlist) {
        std::nth_element(coarse.begin(), coarse.begin() + actual_nprobe, coarse.end());
    }

    std::vector<uint32_t> selected(actual_nprobe);
    for (size_t i = 0; i < actual_nprobe; ++i) {
        selected[i] = coarse[i].second;
    }
    return selected;
}

inline HnswIVFIndex build_mpi_ivf_hnsw_index(
    hnswlib::L2Space& space,
    const float* base,
    size_t base_number,
    size_t vecdim,
    size_t nlist,
    size_t M,
    size_t ef_construction,
    size_t ef_search,
    int rank,
    int num_procs)
{
    HnswIVFIndex ivf;
    ivf.nlist = nlist;
    ivf.vecdim = vecdim;
    ivf.centroids.resize(nlist * vecdim);
    ivf.cluster_to_local.assign(nlist, -1);

    for (size_t c = 0; c < nlist; ++c) {
        const size_t sample_id = (c * 131) % base_number;
        const float* src = base + sample_id * vecdim;
        float* dst = ivf.centroids.data() + c * vecdim;
        for (size_t d = 0; d < vecdim; ++d) {
            dst[d] = src[d];
        }
    }

    std::vector<std::vector<uint32_t>> owned_cluster_ids(nlist);
    for (size_t id = 0; id < base_number; ++id) {
        const uint32_t cluster_id = hnsw_ivf_nearest_centroid(
            base + id * vecdim, ivf.centroids.data(), nlist, vecdim);
        if ((cluster_id % static_cast<uint32_t>(num_procs)) == static_cast<uint32_t>(rank)) {
            owned_cluster_ids[cluster_id].push_back(static_cast<uint32_t>(id));
        }
    }

    for (size_t c = 0; c < nlist; ++c) {
        if (owned_cluster_ids[c].empty()) {
            continue;
        }

        HnswIVFClusterIndex cluster;
        cluster.cluster_id = static_cast<uint32_t>(c);
        cluster.size = owned_cluster_ids[c].size();
        cluster.index = new hnswlib::HierarchicalNSW<float>(&space, cluster.size, M, ef_construction);
        for (uint32_t global_id : owned_cluster_ids[c]) {
            cluster.index->addPoint(base + static_cast<size_t>(global_id) * vecdim, global_id);
        }
        cluster.index->setEf(ef_search);

        ivf.cluster_to_local[c] = static_cast<int>(ivf.clusters.size());
        ivf.clusters.push_back(cluster);
    }

    return ivf;
}

inline void free_mpi_ivf_hnsw_index(HnswIVFIndex& ivf) {
    for (auto& cluster : ivf.clusters) {
        delete cluster.index;
        cluster.index = nullptr;
    }
    ivf.clusters.clear();
}

inline std::vector<HnswMPIResult> search_mpi_ivf_hnsw_batch_omp(
    const HnswIVFIndex& ivf,
    const float* queries,
    size_t batch_start,
    size_t batch_count,
    size_t vecdim,
    size_t k,
    size_t nprobe)
{
    std::vector<HnswMPIResult> local_results(batch_count * k, {std::numeric_limits<float>::max(), 0});

    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t i = 0; i < batch_count; ++i) {
        const float* query = queries + (batch_start + i) * vecdim;
        const auto selected_clusters = hnsw_ivf_top_nprobe_centroids(
            query, ivf.centroids.data(), ivf.nlist, vecdim, nprobe);

        std::priority_queue<HnswMPIResult> query_heap;
        for (uint32_t cluster_id : selected_clusters) {
            const int local_cluster_id = ivf.cluster_to_local[cluster_id];
            if (local_cluster_id < 0) {
                continue;
            }

            const auto* cluster_index = ivf.clusters[local_cluster_id].index;
            auto hnsw_heap = cluster_index->searchKnn(query, k);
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
