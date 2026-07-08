#include <vector>
#include <iostream>
#include <fstream>
#include <set>
#include <limits>
#include <queue>
#include <mpi.h>
#include <omp.h>
#include "IVF_PQ_MPI_RMA_PUT.h"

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

    std::vector<FineResultG> rma_buffer;
    if (rank == 0) {
        rma_buffer.resize(static_cast<size_t>(num_procs) * QUERY_BATCH_SIZE * k,
                          {std::numeric_limits<float>::max(), 0});
    }

    MPI_Win win;
    MPI_Win_create(rank == 0 ? rma_buffer.data() : nullptr,
                   rank == 0 ? static_cast<MPI_Aint>(rma_buffer.size() * sizeof(FineResultG)) : 0,
                   1,
                   MPI_INFO_NULL,
                   MPI_COMM_WORLD,
                   &win);

    double t_start = MPI_Wtime();
    double local_compute_time = 0.0;
    double local_rma_merge_time = 0.0;
    std::vector<std::priority_queue<FineResultG>> all_final_heaps(test_number);

    for (size_t batch_start = 0; batch_start < test_number; batch_start += QUERY_BATCH_SIZE) {
        size_t batch_count = std::min<size_t>(QUERY_BATCH_SIZE, test_number - batch_start);

        double t_comp_start = MPI_Wtime();
        auto local_results = compute_local_query_batch_blocking(
            my_local_base, test_query, batch_start, batch_count, vecdim,
            my_base_number, k, nprobe, my_offset);
        local_compute_time += MPI_Wtime() - t_comp_start;

        if (rank == 0) {
            std::fill(rma_buffer.begin(), rma_buffer.end(), FineResultG{std::numeric_limits<float>::max(), 0});
            std::copy(local_results.begin(), local_results.end(), rma_buffer.begin());
        }

        double t_rma_start = MPI_Wtime();
        MPI_Win_fence(0, win);
        if (rank != 0) {
            MPI_Aint target_disp = static_cast<MPI_Aint>(
                static_cast<size_t>(rank) * QUERY_BATCH_SIZE * k * sizeof(FineResultG));
            MPI_Put(local_results.data(),
                    static_cast<int>(batch_count * k * sizeof(FineResultG)),
                    MPI_BYTE,
                    0,
                    target_disp,
                    static_cast<int>(batch_count * k * sizeof(FineResultG)),
                    MPI_BYTE,
                    win);
        }
        MPI_Win_fence(0, win);

        if (rank == 0) {
            merge_rma_window_query_batch(rma_buffer, all_final_heaps, batch_start, batch_count, k, QUERY_BATCH_SIZE, num_procs);
        }
        local_rma_merge_time += MPI_Wtime() - t_rma_start;
    }

    double max_compute_time = 0.0, max_rma_merge_time = 0.0;
    double sum_compute_time = 0.0;
    MPI_Reduce(&local_compute_time, &max_compute_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_compute_time, &sum_compute_time, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_rma_merge_time, &max_rma_merge_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        double total_time = max_compute_time + max_rma_merge_time;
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
        std::cout << "[One-sided MPI_Put RMA | Nodes: " << num_procs
                  << " | Threads/Node: " << omp_get_max_threads()
                  << " | Batch: " << QUERY_BATCH_SIZE << "]\n";
        std::cout << "average recall: " << avg_recall / test_number << "\n";
        std::cout << "Avg Local Compute (us) : " << (max_compute_time * 1000000.0) / test_number << "\n";
        std::cout << "Rank Compute Imbalance : " << load_imbalance << "\n";
        std::cout << "Avg RMA/Merge (us)     : " << (max_rma_merge_time * 1000000.0) / test_number << "\n";
        std::cout << "Avg Total Latency (us) : " << (total_time * 1000000.0) / test_number << "\n";
    }

    MPI_Win_free(&win);
    delete[] test_query;
    delete[] test_gt;
    delete[] base;
    MPI_Finalize();
    return 0;
}
