#include <vector>
#include <iostream>
#include <fstream>
#include <set>
#include <limits>
#include <mpi.h>
#include "IVF_PQ_MPI.h"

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
    MPI_Init(&argc, &argv);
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

    init_ivf_pq_global(my_local_base, my_base_number, vecdim);

    MPI_Barrier(MPI_COMM_WORLD);

    double total_compute_time = 0.0;
    double total_merge_time = 0.0;
    double t_start_all = MPI_Wtime();

    std::vector<std::priority_queue<FineResultG>> all_final_heaps(test_number);

    for (size_t q = 0; q < test_number; ++q) {
        const float* query = test_query + q * vecdim;

        double t_compute_start = MPI_Wtime();
        
        auto local_heap = search_ivf_pq_global_st(my_local_base, query, my_base_number, vecdim, k, nprobe);
        std::vector<FineResultG> local_results = drain_and_offset_heap(local_heap, k, my_offset);
        
        double t_compute_end = MPI_Wtime();
        total_compute_time += (t_compute_end - t_compute_start);

        double t_merge_start = MPI_Wtime();

        std::vector<FineResultG> gathered_results;
        if (rank == 0) gathered_results.resize(k * num_procs);

        MPI_Gather(local_results.data(), k * sizeof(FineResultG), MPI_BYTE,
                   gathered_results.data(), k * sizeof(FineResultG), MPI_BYTE,
                   0, MPI_COMM_WORLD);

        if (rank == 0) {
            std::priority_queue<FineResultG> global_heap;
            for (size_t i = 0; i < gathered_results.size(); ++i) {
                if (gathered_results[i].dist != std::numeric_limits<float>::max()) {
                    global_heap.push(gathered_results[i]);
                    if (global_heap.size() > k) global_heap.pop();
                }
            }
            all_final_heaps[q] = global_heap;
        }
        
        double t_merge_end = MPI_Wtime();
        total_merge_time += (t_merge_end - t_merge_start);
    }

    if (rank == 0) {
        double t_end_all = MPI_Wtime();
        double total_latency = (t_end_all - t_start_all) * 1000000.0;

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

        std::cout << "[MPI Nodes: " << num_procs << "] -----------------------" << "\n";
        std::cout << "average recall: " << avg_recall / test_number << "\n";
        std::cout << "Avg Local Compute (us) : " << (total_compute_time * 1000000.0) / test_number << "\n";
        std::cout << "Avg Merge/Gather (us)  : " << (total_merge_time * 1000000.0) / test_number << "\n";
        std::cout << "Avg Total Latency (us) : " << total_latency / test_number << "\n";
        std::cout << "---------------------------------------" << "\n";
    }

    MPI_Finalize();
    return 0;
}