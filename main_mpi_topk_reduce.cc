#include <vector>
#include <iostream>
#include <fstream>
#include <set>
#include <limits>
#include <queue>
#include <mpi.h>
#include <omp.h>
#include "IVF_PQ_MPI_TOPK_REDUCE.h"

using namespace std;

#ifndef QUERY_BATCH_SIZE
#define QUERY_BATCH_SIZE 64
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
    if (provided < MPI_THREAD_FUNNELED) MPI_Abort(MPI_COMM_WORLD, 1);

    int rank, num_procs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &num_procs);

    size_t test_number = 0, base_number = 0;
    size_t test_gt_d = 0, vecdim = 0;
    const size_t k = 10;
    size_t nprobe = 64;

    std::string data_path = "/anndata/";
    auto test_query = LoadData<float>(data_path + "DEEP100K.query.fbin", test_number, vecdim);
    auto test_gt = LoadData<int>(data_path + "DEEP100K.gt.query.100k.top100.bin", test_number, test_gt_d);
    auto base = LoadData<float>(data_path + "DEEP100K.base.100k.fbin", base_number, vecdim);
    test_number = 2000;

    size_t chunk_size = base_number / num_procs;
    size_t my_offset = rank * chunk_size;
    size_t my_base_number = (rank == num_procs - 1) ? (base_number - my_offset) : chunk_size;
    const float* my_local_base = base + my_offset * vecdim;

    init_ivf_pq_global_omp(my_local_base, my_base_number, vecdim);
    MPI_Barrier(MPI_COMM_WORLD);

    MPI_Datatype fine_type;
    MPI_Op topk_op;
    create_fine_result_mpi_type(&fine_type);
    set_topk_reduce_k(k);
    MPI_Op_create(topk_reduce_op, 1, &topk_op);

    double t_start = MPI_Wtime();
    double local_compute_time = 0.0;
    double local_reduce_time = 0.0;
    std::vector<std::priority_queue<FineResultG>> all_final_heaps(test_number);

    for (size_t batch_start = 0; batch_start < test_number; batch_start += QUERY_BATCH_SIZE) {
        size_t batch_count = std::min<size_t>(QUERY_BATCH_SIZE, test_number - batch_start);

        double t_comp_start = MPI_Wtime();
        auto local_results = compute_local_query_batch_blocking(
            my_local_base, test_query, batch_start, batch_count, vecdim,
            my_base_number, k, nprobe, my_offset);
        local_compute_time += MPI_Wtime() - t_comp_start;

        std::vector<FineResultG> reduced_results;
        if (rank == 0) reduced_results.resize(batch_count * k);

        double t_reduce_start = MPI_Wtime();
        MPI_Reduce(local_results.data(),
                   rank == 0 ? reduced_results.data() : nullptr,
                   static_cast<int>(batch_count * k),
                   fine_type,
                   topk_op,
                   0,
                   MPI_COMM_WORLD);
        if (rank == 0) {
            store_tree_batch_at_root(reduced_results, all_final_heaps, batch_start, batch_count, k);
        }
        local_reduce_time += MPI_Wtime() - t_reduce_start;
    }

    double max_compute_time = 0.0, max_reduce_time = 0.0;
    double sum_compute_time = 0.0;
    MPI_Reduce(&local_compute_time, &max_compute_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_compute_time, &sum_compute_time, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_reduce_time, &max_reduce_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        double total_time = max_compute_time + max_reduce_time;
        double avg_rank_compute_time = sum_compute_time / num_procs;
        double load_imbalance = avg_rank_compute_time > 0.0 ? max_compute_time / avg_rank_compute_time : 0.0;
        float avg_recall = 0.0f;
        for (size_t i = 0; i < test_number; ++i) {
            std::set<uint32_t> gtset;
            for (int j = 0; j < static_cast<int>(k); ++j) gtset.insert(test_gt[j + i * test_gt_d]);
            size_t acc = 0;
            auto res = all_final_heaps[i];
            while (!res.empty()) {
                if (gtset.find(res.top().id) != gtset.end()) ++acc;
                res.pop();
            }
            avg_recall += static_cast<float>(acc) / k;
        }
        std::cout << "[Custom MPI_Reduce TopK | Nodes: " << num_procs
                  << " | Threads/Node: " << omp_get_max_threads()
                  << " | Batch: " << QUERY_BATCH_SIZE << "]\n";
        std::cout << "average recall: " << avg_recall / test_number << "\n";
        std::cout << "Avg Local Compute (us) : " << (max_compute_time * 1000000.0) / test_number << "\n";
        std::cout << "Rank Compute Imbalance : " << load_imbalance << "\n";
        std::cout << "Avg TopK Reduce (us)   : " << (max_reduce_time * 1000000.0) / test_number << "\n";
        std::cout << "Avg Total Latency (us) : " << (total_time * 1000000.0) / test_number << "\n";
    }

    MPI_Op_free(&topk_op);
    MPI_Type_free(&fine_type);
    delete[] test_query;
    delete[] test_gt;
    delete[] base;
    MPI_Finalize();
    return 0;
}
