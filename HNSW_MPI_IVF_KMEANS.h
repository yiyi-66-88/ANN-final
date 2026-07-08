#pragma once
#include "HNSW_MPI_IVF.h"
#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

#ifndef IVF_KMEANS_ITERS
#define IVF_KMEANS_ITERS 5
#endif

#ifndef IVF_KMEANS_TRAIN_LIMIT
#define IVF_KMEANS_TRAIN_LIMIT 30000
#endif

inline void train_sampled_kmeans_centroids(
    const float* base,
    size_t base_number,
    size_t vecdim,
    size_t nlist,
    std::vector<float>& centroids)
{
    centroids.resize(nlist * vecdim);
    const size_t train_count = std::min<size_t>(base_number, IVF_KMEANS_TRAIN_LIMIT);

    for (size_t c = 0; c < nlist; ++c) {
        const size_t sample_id = (c * 131) % train_count;
        const float* src = base + sample_id * vecdim;
        float* dst = centroids.data() + c * vecdim;
        for (size_t d = 0; d < vecdim; ++d) {
            dst[d] = src[d];
        }
    }

    std::vector<float> new_centroids(nlist * vecdim, 0.0f);
    std::vector<size_t> counts(nlist, 0);

    for (int iter = 0; iter < IVF_KMEANS_ITERS; ++iter) {
        std::fill(new_centroids.begin(), new_centroids.end(), 0.0f);
        std::fill(counts.begin(), counts.end(), 0);

        for (size_t i = 0; i < train_count; ++i) {
            const uint32_t cid = hnsw_ivf_nearest_centroid(base + i * vecdim, centroids.data(), nlist, vecdim);
            counts[cid]++;
            float* acc = new_centroids.data() + static_cast<size_t>(cid) * vecdim;
            const float* vec = base + i * vecdim;
            for (size_t d = 0; d < vecdim; ++d) {
                acc[d] += vec[d];
            }
        }

        for (size_t c = 0; c < nlist; ++c) {
            if (counts[c] == 0) {
                continue;
            }
            float* dst = centroids.data() + c * vecdim;
            const float* src = new_centroids.data() + c * vecdim;
            const float inv_count = 1.0f / static_cast<float>(counts[c]);
            for (size_t d = 0; d < vecdim; ++d) {
                dst[d] = src[d] * inv_count;
            }
        }
    }
}

inline HnswIVFIndex build_mpi_ivf_hnsw_index_kmeans(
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
    train_sampled_kmeans_centroids(base, base_number, vecdim, nlist, ivf.centroids);
    ivf.cluster_to_local.assign(nlist, -1);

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
