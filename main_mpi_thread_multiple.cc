#include <vector>
#include <iostream>
#include <fstream>
#include <set>
#include <limits>
#include <queue>
#include <cstdlib>
#include <mpi.h>
#include <omp.h>
#include "IVF_PQ_MPI_THREAD_MULTIPLE.h"

using namespace std;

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
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
    if (provided < MPI_THREAD_MULTIPLE) {
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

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

    int num_threads = omp_get_max_threads();
    const char* env_threads = std::getenv("NUM_THREADS");
    if (env_threads != nullptr) {
        num_threads = std::atoi(env_threads);
        if (num_threads <= 0) num_threads = omp_get_max_threads();
    }
    omp_set_num_threads(num_threads);

    double t_start = MPI_Wtime();
    double t_comp_start = MPI_Wtime();

    std::vector<ThreadRangeResults> thread_results(num_threads);
    std::vector<MPI_Request> send_requests(num_threads, MPI_REQUEST_NULL);

    #pragma omp parallel num_threads(num_threads)
    {
        int tid = omp_get_thread_num();
        thread_results[tid] = compute_thread_range_results_multiple(
            my_local_base, test_query, test_number, vecdim, my_base_number,
            k, nprobe, my_offset, tid, num_threads);

        #pragma omp barrier

        if (rank != 0 && thread_results[tid].range.count > 0) {
            MPI_Isend(thread_results[tid].results.data(),
                      static_cast<int>(thread_results[tid].results.size() * sizeof(FineResultG)),
                      MPI_BYTE,
                      0,
                      5000 + tid,
                      MPI_COMM_WORLD,
                      &send_requests[tid]);
        }
    }

    double compute_time = MPI_Wtime() - t_comp_start;

    double t_comm_start = MPI_Wtime();
    std::vector<std::priority_queue<FineResultG>> all_final_heaps(test_number);

    if (rank == 0) {
        for (int tid = 0; tid < num_threads; ++tid) {
            merge_thread_range_results_into_heaps(thread_results[tid], all_final_heaps, k);
        }

        std::vector<ThreadRangeResults> recv_results(static_cast<size_t>(std::max(0, num_procs - 1)) * num_threads);
        std::vector<MPI_Request> recv_requests(static_cast<size_t>(std::max(0, num_procs - 1)) * num_threads, MPI_REQUEST_NULL);

        size_t slot = 0;
        for (int src = 1; src < num_procs; ++src) {
            for (int tid = 0; tid < num_threads; ++tid) {
                ThreadRange range = split_query_range_for_thread(test_number, tid, num_threads);
                recv_results[slot].range = range;
                recv_results[slot].results.resize(range.count * k, {std::numeric_limits<float>::max(), 0});
                if (!recv_results[slot].results.empty()) {
                    MPI_Irecv(recv_results[slot].results.data(),
                              static_cast<int>(recv_results[slot].results.size() * sizeof(FineResultG)),
                              MPI_BYTE,
                              src,
                              5000 + tid,
                              MPI_COMM_WORLD,
                              &recv_requests[slot]);
                }
                ++slot;
            }
        }

        if (!recv_requests.empty()) {
            MPI_Waitall(static_cast<int>(recv_requests.size()), recv_requests.data(), MPI_STATUSES_IGNORE);
        }

        for (const auto& result : recv_results) {
            merge_thread_range_results_into_heaps(result, all_final_heaps, k);
        }
    } else {
        MPI_Waitall(num_threads, send_requests.data(), MPI_STATUSES_IGNORE);
    }

    double comm_merge_time = MPI_Wtime() - t_comm_start;

    double max_compute_time = 0.0, max_comm_merge_time = 0.0;
    double sum_compute_time = 0.0;
    MPI_Reduce(&compute_time, &max_compute_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&compute_time, &sum_compute_time, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&comm_merge_time, &max_comm_merge_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        double total_time = max_compute_time + max_comm_merge_time;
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
        std::cout << "[MPI_THREAD_MULTIPLE Threaded Isend | Nodes: " << num_procs
                  << " | Threads/Node: " << num_threads << "]\n";
        std::cout << "average recall: " << avg_recall / test_number << "\n";
        std::cout << "Avg Local Compute+IsendStart (us) : " << (max_compute_time * 1000000.0) / test_number << "\n";
        std::cout << "Rank Compute Imbalance            : " << load_imbalance << "\n";
        std::cout << "Avg Comm/Merge Wait (us)          : " << (max_comm_merge_time * 1000000.0) / test_number << "\n";
        std::cout << "Avg Total Latency (us)            : " << (total_time * 1000000.0) / test_number << "\n";
    }

    delete[] test_query;
    delete[] test_gt;
    delete[] base;
    MPI_Finalize();
    return 0;
}
