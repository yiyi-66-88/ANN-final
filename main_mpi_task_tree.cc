#include <vector>
#include <iostream>
#include <fstream>
#include <set>
#include <limits>
#include <mpi.h>
#include <omp.h>
#include "IVF_PQ_MPI_TASK_TREE.h"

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

    init_ivf_pq_global_tree(my_local_base, my_base_number, vecdim);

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
                    auto local_heap = process_single_task_tree(my_local_base, query, my_base_number, vecdim, k, nprobe);
                    
                    std::vector<FineResultG> res_vec(k, {std::numeric_limits<float>::max(), 0});
                    int count = k - 1;
                    while (!local_heap.empty() && count >= 0) {
                        res_vec[count] = local_heap.top();
                        res_vec[count].id += my_offset;
                        local_heap.pop();
                        count--;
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

    double t_comm_start = MPI_Wtime();

    int step = 1;
    while (step < num_procs) {
        if (rank % (2 * step) == step) {
            int target = rank - step;
            MPI_Send(my_all_queries_results.data(), test_number * k * sizeof(FineResultG), MPI_BYTE, target, 0, MPI_COMM_WORLD);
            break; 
        } else if (rank % (2 * step) == 0) {
            int source = rank + step;
            if (source < num_procs) {
                std::vector<FineResultG> recv_buffer(test_number * k);
                MPI_Recv(recv_buffer.data(), test_number * k * sizeof(FineResultG), MPI_BYTE, source, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

                #pragma omp parallel
                {
                    std::vector<FineResultG> thread_local_temp(k);
                    
                    #pragma omp for schedule(static)
                    for (size_t q = 0; q < test_number; ++q) {
                        int p1 = 0;
                        int p2 = 0;
                        size_t base_idx = q * k;
                        
                        for (size_t i = 0; i < k; ++i) {
                            if (my_all_queries_results[base_idx + p1].dist <= recv_buffer[base_idx + p2].dist) {
                                thread_local_temp[i] = my_all_queries_results[base_idx + p1];
                                p1++;
                            } else {
                                thread_local_temp[i] = recv_buffer[base_idx + p2];
                                p2++;
                            }
                        }

                        for (size_t i = 0; i < k; ++i) {
                            my_all_queries_results[base_idx + i] = thread_local_temp[i];
                        }
                    }
                }
            }
        }
        step *= 2;
    }

    double t_comm_end = MPI_Wtime();
    double comm_merge_time = t_comm_end - t_comm_start;

    if (rank == 0) {
        double t_end_all = MPI_Wtime();
        double total_latency = (t_end_all - t_start_all) * 1000000.0;

        float avg_recall = 0;
        for (size_t q = 0; q < test_number; ++q) {
            std::set<uint32_t> gtset;
            for(int j = 0; j < k; ++j) { 
                gtset.insert(test_gt[j + q * test_gt_d]);
            }
            size_t acc = 0;
            for (size_t i = 0; i < k; ++i) {
                if (gtset.find(my_all_queries_results[q * k + i].id) != gtset.end()) {
                    ++acc;
                }
            }
            avg_recall += (float)acc / k;
        }

        std::cout << "[Step 1: OMP Task + Fixed Tree-Reduce | Nodes: " << num_procs << "]\n";
        std::cout << "average recall: " << avg_recall / test_number << "\n";
        std::cout << "Avg Local Compute (us) : " << (compute_time * 1000000.0) / test_number << "\n";
        std::cout << "Avg Comm/Merge (us)    : " << (comm_merge_time * 1000000.0) / test_number << "\n";
        std::cout << "Avg Total Latency (us) : " << total_latency / test_number << "\n";
        std::cout << "---------------------------------------\n";
    }

    MPI_Finalize();
    return 0;
}