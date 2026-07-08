#include <vector>
#include <iostream>
#include <fstream>
#include <set>
#include <limits>
#include <mpi.h>
#include <omp.h>
#include "IVF_PQ_MPI_TASK_ADAPTIVE.h"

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
    size_t nprobe = 0; // 0 enables Query-Adaptive IVF-PQ 

    std::string data_path = "/anndata/"; 
    auto test_query = LoadData<float>(data_path + "DEEP100K.query.fbin", test_number, vecdim);
    auto test_gt = LoadData<int>(data_path + "DEEP100K.gt.query.100k.top100.bin", test_number, test_gt_d);
    auto base = LoadData<float>(data_path + "DEEP100K.base.100k.fbin", base_number, vecdim);
    
    test_number = 2000;

    size_t chunk_size = base_number / num_procs;
    size_t my_offset = rank * chunk_size;
    size_t my_base_number = (rank == num_procs - 1) ? (base_number - my_offset) : chunk_size;
    const float* my_local_base = base + my_offset * vecdim;

    init_ivf_pq_global_task(my_local_base, my_base_number, vecdim);
    reset_adaptive_ivf_pq_task_stats();

    MPI_Barrier(MPI_COMM_WORLD);

    double t_start_all = MPI_Wtime();

    std::vector<FineResultG> my_all_queries_results(test_number * k, {std::numeric_limits<float>::max(), 0});

    double t_comp_start = MPI_Wtime();

    #pragma omp parallel
    {
        #pragma omp single nowait
        {
            for (size_t q = 0; q < test_number; ++q) {
                #pragma omp task firstprivate(q)
                {
                    const float* query = test_query + q * vecdim;
                    auto local_heap = process_single_task_core(my_local_base, query, my_base_number, vecdim, k, nprobe);
                    
                    std::vector<FineResultG> res_vec(k, {std::numeric_limits<float>::max(), 0});
                    int count = 0;
                    while (!local_heap.empty() && count < k) {
                        res_vec[count] = local_heap.top();
                        res_vec[count].id += my_offset;
                        local_heap.pop();
                        count++;
                    }

                    for (size_t i = 0; i < k; ++i) {
                        my_all_queries_results[q * k + i] = res_vec[i];
                    }
                }
            }
        }
    }

    double t_comp_end = MPI_Wtime();
    double compute_time = t_comp_end - t_comp_start;
    if (rank == 0) {
        std::cout << "\n[Query-Adaptive IVF-PQ statistics on rank 0]" << std::endl;
        print_adaptive_ivf_pq_task_stats();
    }

    double max_compute_time = 0.0;
    double sum_compute_time = 0.0;

    double t_comm_start = MPI_Wtime();

    std::vector<FineResultG> gathered_results;
    if (rank == 0) {
        gathered_results.resize(num_procs * test_number * k);
    }

    MPI_Gather(my_all_queries_results.data(), test_number * k * sizeof(FineResultG), MPI_BYTE,
               rank == 0 ? gathered_results.data() : nullptr, test_number * k * sizeof(FineResultG), MPI_BYTE,
               0, MPI_COMM_WORLD);

    std::vector<std::priority_queue<FineResultG>> all_final_heaps(test_number);

    if (rank == 0) {
        #pragma omp parallel for schedule(dynamic, 32)
        for (size_t q = 0; q < test_number; ++q) {
            std::priority_queue<FineResultG> global_heap;
            for (int p = 0; p < num_procs; ++p) {
                for (size_t i = 0; i < k; ++i) {
                    FineResultG item = gathered_results[p * (test_number * k) + q * k + i];
                    if (item.dist != std::numeric_limits<float>::max()) {
                        global_heap.push(item);
                        if (global_heap.size() > k) global_heap.pop();
                    }
                }
            }
            all_final_heaps[q] = global_heap;
        }
    }

    double t_comm_end = MPI_Wtime();
    double comm_merge_time = t_comm_end - t_comm_start;
    double max_comm_merge_time = 0.0;
    MPI_Reduce(&compute_time, &max_compute_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&compute_time, &sum_compute_time, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&comm_merge_time, &max_comm_merge_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        double total_latency = (max_compute_time + max_comm_merge_time) * 1000000.0;
        double avg_rank_compute_time = sum_compute_time / num_procs;
        double load_imbalance = avg_rank_compute_time > 0.0 ? max_compute_time / avg_rank_compute_time : 0.0;

        float avg_recall = 0;
        for (size_t i = 0; i < test_number; ++i) {
            std::set<uint32_t> gtset;
            for(int j = 0; j < k; ++j) { 
                gtset.insert(test_gt[j + i * test_gt_d]);
            }
            size_t acc = 0;
            auto& res = all_final_heaps[i];
            while (!res.empty()) {   
                if(gtset.find(res.top().id) != gtset.end()) {
                    ++acc;
                }
                res.pop();
            }
            avg_recall += (float)acc / k;
        }

        std::cout << "[Task-Pool MPI+OMP | Nodes: " << num_procs << " | Threads/Node: " << omp_get_max_threads() << "]\n";
        std::cout << "average recall: " << avg_recall / test_number << "\n";
        std::cout << "Avg Local Compute (us) : " << (max_compute_time * 1000000.0) / test_number << "\n";
        std::cout << "Rank Compute Imbalance : " << load_imbalance << "\n";
        std::cout << "Avg Comm/Merge (us)    : " << (max_comm_merge_time * 1000000.0) / test_number << "\n";
        std::cout << "Avg Total Latency (us) : " << total_latency / test_number << "\n";
        std::cout << "---------------------------------------\n";
    }

    MPI_Finalize();
    return 0;
}
