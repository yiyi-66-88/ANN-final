#include <vector>
#include <iostream>
#include <fstream>
#include <set>
#include <limits>
#include <mpi.h>
#include <omp.h>
#include "IVF_PQ_MPI_ONLINE.h"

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
    size_t nprobe = 64; 

    std::string data_path = "/anndata/"; 
    float* test_query = nullptr;
    int* test_gt = nullptr;

    if (rank == 0) {
        test_query = LoadData<float>(data_path + "DEEP100K.query.fbin", test_number, vecdim);
        test_gt = LoadData<int>(data_path + "DEEP100K.gt.query.100k.top100.bin", test_number, test_gt_d);
    }
    
    MPI_Bcast(&test_number, sizeof(size_t), MPI_BYTE, 0, MPI_COMM_WORLD);
    MPI_Bcast(&vecdim, sizeof(size_t), MPI_BYTE, 0, MPI_COMM_WORLD);
    
    test_number = 2000;

    auto base = LoadData<float>(data_path + "DEEP100K.base.100k.fbin", base_number, vecdim);
    size_t chunk_size = base_number / num_procs;
    size_t my_offset = rank * chunk_size;
    size_t my_base_number = (rank == num_procs - 1) ? (base_number - my_offset) : chunk_size;
    const float* my_local_base = base + my_offset * vecdim;

    init_ivf_pq_global_online(my_local_base, my_base_number, vecdim);

    MPI_Barrier(MPI_COMM_WORLD);

    double total_online_latency = 0.0;
    std::vector<std::priority_queue<FineResultG>> all_final_heaps(test_number);
    std::vector<float> single_query_buffer(vecdim);

    for (size_t q = 0; q < test_number; ++q) {
        if (rank == 0) {
            for (size_t d = 0; d < vecdim; ++d) {
                single_query_buffer[d] = test_query[q * vecdim + d];
            }
        }

        double t_req_start = MPI_Wtime();

        MPI_Bcast(single_query_buffer.data(), vecdim, MPI_FLOAT, 0, MPI_COMM_WORLD);

        auto local_heap = search_ivf_pq_cluster_parallel(my_local_base, single_query_buffer.data(), my_base_number, vecdim, k, nprobe);
        std::vector<FineResultG> local_results = drain_and_offset_heap_online(local_heap, k, my_offset);

        std::vector<FineResultG> gathered_results;
        if (rank == 0) gathered_results.resize(k * num_procs);

        MPI_Gather(local_results.data(), k * sizeof(FineResultG), MPI_BYTE,
                   rank == 0 ? gathered_results.data() : nullptr, k * sizeof(FineResultG), MPI_BYTE,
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
            
            double t_req_end = MPI_Wtime();
            total_online_latency += (t_req_end - t_req_start);
        }
    }

    if (rank == 0) {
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

        std::cout << "[Online Serving (Bcast) | Nodes: " << num_procs << " | Threads/Node: " << omp_get_max_threads() << "]\n";
        std::cout << "average recall: " << avg_recall / test_number << "\n";
        std::cout << "Avg Single-Query Online Latency (us): " << (total_online_latency * 1000000.0) / test_number << "\n";
        std::cout << "---------------------------------------\n";
    }

    if (rank == 0) {
        delete[] test_query;
        delete[] test_gt;
    }
    delete[] base;
    MPI_Finalize();
    return 0;
}
