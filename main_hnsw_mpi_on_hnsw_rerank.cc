#include <algorithm>
#include <fstream>
#include <iostream>
#include <limits>
#include <queue>
#include <set>
#include <string>
#include <vector>
#include <mpi.h>
#include <omp.h>
#include "HNSW_MPI_ON_HNSW_RERANK.h"

using namespace std;

#ifndef QUERY_BATCH_SIZE
#define QUERY_BATCH_SIZE 64
#endif

#ifndef HNSW_M
#define HNSW_M 16
#endif

#ifndef HNSW_EF_CONSTRUCTION
#define HNSW_EF_CONSTRUCTION 200
#endif

#ifndef HNSW_EF_SEARCH
#define HNSW_EF_SEARCH 16
#endif

template<typename T>
T *LoadData(std::string data_path, size_t& n, size_t& d) {
    std::ifstream fin(data_path, std::ios::in | std::ios::binary);
    if (!fin) { cerr << "Cannot open " << data_path << endl; exit(1); }
    fin.read((char*)&n, 4);
    fin.read((char*)&d, 4);
    T* data = new T[n * d];
    fin.read((char*)data, n * d * sizeof(T));
    fin.close();
    return data;
}

int main(int argc, char *argv[]) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) {
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    int rank, num_procs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &num_procs);

    size_t test_number = 0, base_number = 0;
    size_t test_gt_d = 0, vecdim = 0;
    const size_t k = 10;

    std::string data_path = "/anndata/";
    auto test_query = LoadData<float>(data_path + "DEEP100K.query.fbin", test_number, vecdim);
    auto test_gt = LoadData<int>(data_path + "DEEP100K.gt.query.100k.top100.bin", test_number, test_gt_d);
    auto base = LoadData<float>(data_path + "DEEP100K.base.100k.fbin", base_number, vecdim);
    test_number = 2000;

    hnswlib::L2Space data_space(vecdim);

    double t_build_start = MPI_Wtime();
    HnswOnHnswIndex index = build_mpi_hnsw_on_hnsw_adaptive_index(
        data_space, base, base_number, vecdim,
        HNSW_M, HNSW_EF_CONSTRUCTION, HNSW_EF_SEARCH,
        rank, num_procs);
    double build_time = MPI_Wtime() - t_build_start;
    size_t local_points = local_hnsw_on_hnsw_partition_points(index);

    MPI_Barrier(MPI_COMM_WORLD);

    double search_time = 0.0;
    double comm_merge_time = 0.0;
    HnswAdaptiveSearchStats local_stats;
    std::vector<std::priority_queue<HnswMPIResult>> all_final_heaps(test_number);

    for (size_t batch_start = 0; batch_start < test_number; batch_start += QUERY_BATCH_SIZE) {
        const size_t batch_count = std::min<size_t>(QUERY_BATCH_SIZE, test_number - batch_start);

        double t_search_start = MPI_Wtime();
        auto local_results = search_hnsw_on_hnsw_rerank_batch_omp(
            index, base, test_query, batch_start, batch_count, vecdim, k, local_stats);
        search_time += MPI_Wtime() - t_search_start;

        std::vector<HnswMPIResult> gathered_results;
        if (rank == 0) {
            gathered_results.resize(static_cast<size_t>(num_procs) * batch_count * k);
        }

        double t_comm_start = MPI_Wtime();
        MPI_Gather(local_results.data(), batch_count * k * sizeof(HnswMPIResult), MPI_BYTE,
                   rank == 0 ? gathered_results.data() : nullptr,
                   batch_count * k * sizeof(HnswMPIResult), MPI_BYTE,
                   0, MPI_COMM_WORLD);
        if (rank == 0) {
            merge_hnsw_gathered_batch(gathered_results, all_final_heaps, batch_start, batch_count, k, num_procs);
        }
        comm_merge_time += MPI_Wtime() - t_comm_start;
    }

    double max_build_time = 0.0;
    double max_search_time = 0.0;
    double sum_search_time = 0.0;
    double max_comm_merge_time = 0.0;
    double sum_searched_partitions = 0.0;
    size_t min_local_points = 0;
    size_t max_local_points = 0;
    MPI_Reduce(&build_time, &max_build_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&search_time, &max_search_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&search_time, &sum_search_time, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&comm_merge_time, &max_comm_merge_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_stats.searched_partitions, &sum_searched_partitions, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_points, &min_local_points, 1, MPI_UNSIGNED_LONG, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_points, &max_local_points, 1, MPI_UNSIGNED_LONG, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        float avg_recall = 0.0f;
        for (size_t i = 0; i < test_number; ++i) {
            std::set<uint32_t> gtset;
            for (int j = 0; j < static_cast<int>(k); ++j) {
                gtset.insert(test_gt[j + i * test_gt_d]);
            }

            size_t acc = 0;
            auto res = all_final_heaps[i];
            while (!res.empty()) {
                if (gtset.find(res.top().id) != gtset.end()) {
                    ++acc;
                }
                res.pop();
            }
            avg_recall += static_cast<float>(acc) / k;
        }

        const double avg_rank_search_time = sum_search_time / num_procs;
        const double load_imbalance = avg_rank_search_time > 0.0 ? max_search_time / avg_rank_search_time : 0.0;
        const double total_search_latency = (max_search_time + max_comm_merge_time) * 1000000.0;
        const double avg_route_partitions = sum_searched_partitions / (static_cast<double>(test_number) * num_procs);

        std::cout << "[MPI Fast Adaptive KMeans HNSW-on-HNSW + Exact Rerank | Nodes: " << num_procs
                  << " | OMP Threads/Rank: " << omp_get_max_threads()
                  << " | Batch: " << QUERY_BATCH_SIZE
                  << " | partitions: " << HNSW_PARTITIONS
                  << " | minP: " << HNSW_ROUTE_MINP
                  << " | maxP: " << HNSW_ROUTE_MAXP
                  << " | margin: " << HNSW_ROUTE_MARGIN
                  << " | rerankC: " << HNSW_RERANK_CANDIDATES
                  << " | kmeansIters: " << IVF_KMEANS_ITERS
                  << " | trainLimit: " << IVF_KMEANS_TRAIN_LIMIT
                  << " | M: " << HNSW_M
                  << " | efC: " << HNSW_EF_CONSTRUCTION
                  << " | efS: " << HNSW_EF_SEARCH << "]\n";
        std::cout << "average recall: " << avg_recall / test_number << "\n";
        std::cout << "Index Build Max Time (s): " << max_build_time << "\n";
        std::cout << "Local Point Min/Max: " << min_local_points << " / " << max_local_points << "\n";
        std::cout << "Avg Routed Partitions: " << avg_route_partitions << "\n";
        std::cout << "Avg Search Compute (us): " << (max_search_time * 1000000.0) / test_number << "\n";
        std::cout << "Rank Search Imbalance : " << load_imbalance << "\n";
        std::cout << "Avg Comm/Merge (us)   : " << (max_comm_merge_time * 1000000.0) / test_number << "\n";
        std::cout << "Avg Total Latency (us): " << total_search_latency / test_number << "\n";
    }

    free_mpi_hnsw_on_hnsw_index(index);
    delete[] test_query;
    delete[] test_gt;
    delete[] base;
    MPI_Finalize();
    return 0;
}
