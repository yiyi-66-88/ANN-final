#include <vector>
#include <iostream>
#include <fstream>
#include <set>
#include <limits>
#include <queue>
#include <mpi.h>
#include <omp.h>
#include "IVF_PQ_MPI_IGATHER_PIPELINE.h"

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

    double t_start = MPI_Wtime();
    double local_compute_time = 0.0;
    double local_wait_merge_time = 0.0;
    std::vector<std::priority_queue<FineResultG>> all_final_heaps(test_number);
    IgatherBatchSlot slots[2];

    size_t batch_index = 0;
    for (size_t batch_start = 0; batch_start < test_number; batch_start += QUERY_BATCH_SIZE, ++batch_index) {
        int slot_id = static_cast<int>(batch_index % 2);
        IgatherBatchSlot& slot = slots[slot_id];

        double t_wait_start = MPI_Wtime();
        wait_and_merge_igather_slot(slot, all_final_heaps, k, rank, num_procs);
        local_wait_merge_time += MPI_Wtime() - t_wait_start;

        size_t batch_count = std::min<size_t>(QUERY_BATCH_SIZE, test_number - batch_start);

        double t_comp_start = MPI_Wtime();
        slot.sendbuf = compute_local_query_batch_blocking(
            my_local_base, test_query, batch_start, batch_count, vecdim,
            my_base_number, k, nprobe, my_offset);
        local_compute_time += MPI_Wtime() - t_comp_start;

        slot.batch_start = batch_start;
        slot.batch_count = batch_count;
        if (rank == 0) {
            slot.recvbuf.resize(static_cast<size_t>(num_procs) * batch_count * k);
        }

        MPI_Igather(slot.sendbuf.data(), batch_count * k * sizeof(FineResultG), MPI_BYTE,
                    rank == 0 ? slot.recvbuf.data() : nullptr, batch_count * k * sizeof(FineResultG), MPI_BYTE,
                    0, MPI_COMM_WORLD, &slot.request);
        slot.active = true;
    }

    double t_wait_start = MPI_Wtime();
    wait_and_merge_igather_slot(slots[0], all_final_heaps, k, rank, num_procs);
    wait_and_merge_igather_slot(slots[1], all_final_heaps, k, rank, num_procs);
    local_wait_merge_time += MPI_Wtime() - t_wait_start;

    double max_compute_time = 0.0, max_wait_merge_time = 0.0;
    double sum_compute_time = 0.0;
    MPI_Reduce(&local_compute_time, &max_compute_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_compute_time, &sum_compute_time, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_wait_merge_time, &max_wait_merge_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        double total_time = max_compute_time + max_wait_merge_time;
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
        std::cout << "[Nonblocking MPI_Igather Pipeline | Nodes: " << num_procs
                  << " | Threads/Node: " << omp_get_max_threads()
                  << " | Batch: " << QUERY_BATCH_SIZE << "]\n";
        std::cout << "average recall: " << avg_recall / test_number << "\n";
        std::cout << "Avg Local Compute (us) : " << (max_compute_time * 1000000.0) / test_number << "\n";
        std::cout << "Rank Compute Imbalance : " << load_imbalance << "\n";
        std::cout << "Avg Wait/Merge (us)    : " << (max_wait_merge_time * 1000000.0) / test_number << "\n";
        std::cout << "Avg Total Latency (us) : " << (total_time * 1000000.0) / test_number << "\n";
    }

    delete[] test_query;
    delete[] test_gt;
    delete[] base;
    MPI_Finalize();
    return 0;
}
