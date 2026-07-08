#include <vector>
#include <iostream>
#include <fstream>
#include <set>
#include <limits>
#include <queue>
#include <pthread.h>
#include <cstdlib>
#include <mpi.h>
#include "IVF_PQ_MPI_PT.h"

using namespace std;

#ifndef BATCH_SIZE
#define BATCH_SIZE 128
#endif

struct ThreadContext {
    const float* local_base;
    const float* test_query;
    size_t base_number;
    size_t vecdim;
    size_t k;
    size_t nprobe;
    size_t my_offset;
    FineResultG* results;
};

std::queue<size_t> task_queue;
pthread_mutex_t queue_mutex = PTHREAD_MUTEX_INITIALIZER;
pthread_cond_t queue_cond = PTHREAD_COND_INITIALIZER;
pthread_cond_t done_cond = PTHREAD_COND_INITIALIZER;
int active_tasks = 0;
bool stop_pool = false;
ThreadContext* ctx = nullptr;

void* worker_thread(void* arg) {
    while (true) {
        std::vector<size_t> my_tasks;

        pthread_mutex_lock(&queue_mutex);
        while (task_queue.empty() && !stop_pool) {
            pthread_cond_wait(&queue_cond, &queue_mutex);
        }
        if (stop_pool && task_queue.empty()) {
            pthread_mutex_unlock(&queue_mutex);
            break;
        }
        for (int i = 0; i < BATCH_SIZE && !task_queue.empty(); ++i) {
            my_tasks.push_back(task_queue.front());
            task_queue.pop();
        }
        pthread_mutex_unlock(&queue_mutex);

        for (size_t q : my_tasks) {
            const float* query = ctx->test_query + q * ctx->vecdim;
            auto local_heap = process_single_task_core_pt(ctx->local_base, query, ctx->base_number, ctx->vecdim, ctx->k, ctx->nprobe);

            std::vector<FineResultG> res_vec(ctx->k, {std::numeric_limits<float>::max(), 0});
            int count = 0;
            while (!local_heap.empty() && count < ctx->k) {
                res_vec[count] = local_heap.top();
                res_vec[count].id += ctx->my_offset;
                local_heap.pop();
                count++;
            }

            for (size_t i = 0; i < ctx->k; ++i) {
                ctx->results[q * ctx->k + i] = res_vec[i];
            }
        }

        pthread_mutex_lock(&queue_mutex);
        active_tasks -= static_cast<int>(my_tasks.size());
        if (active_tasks == 0 && task_queue.empty()) {
            pthread_cond_signal(&done_cond);
        }
        pthread_mutex_unlock(&queue_mutex);
    }
    return nullptr;
}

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
    auto test_query = LoadData<float>(data_path + "DEEP100K.query.fbin", test_number, vecdim);
    auto test_gt = LoadData<int>(data_path + "DEEP100K.gt.query.100k.top100.bin", test_number, test_gt_d);
    auto base = LoadData<float>(data_path + "DEEP100K.base.100k.fbin", base_number, vecdim);

    test_number = 2000;
    size_t chunk_size = base_number / num_procs;
    size_t my_offset = rank * chunk_size;
    size_t my_base_number = (rank == num_procs - 1) ? (base_number - my_offset) : chunk_size;
    const float* my_local_base = base + my_offset * vecdim;

    init_ivf_pq_global_pt(my_local_base, my_base_number, vecdim);
    MPI_Barrier(MPI_COMM_WORLD);

    double t_start_all = MPI_Wtime();
    std::vector<FineResultG> my_all_queries_results(test_number * k, {std::numeric_limits<float>::max(), 0});
    ThreadContext t_ctx = {my_local_base, test_query, my_base_number, vecdim, k, nprobe, my_offset, my_all_queries_results.data()};
    ctx = &t_ctx;

    int num_threads = 8;
    const char* env_threads = std::getenv("NUM_THREADS");
    if (env_threads != nullptr) {
        num_threads = std::atoi(env_threads);
        if (num_threads <= 0) num_threads = 8;
    }

    std::vector<pthread_t> threads(num_threads);
    for (int i = 0; i < num_threads; ++i) {
        if (pthread_create(&threads[i], nullptr, worker_thread, nullptr) != 0) {
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    double t_comp_start = MPI_Wtime();

    pthread_mutex_lock(&queue_mutex);
    for (size_t q = 0; q < test_number; ++q) {
        task_queue.push(q);
        active_tasks++;
    }
    pthread_cond_broadcast(&queue_cond);
    while (active_tasks > 0) {
        pthread_cond_wait(&done_cond, &queue_mutex);
    }
    pthread_mutex_unlock(&queue_mutex);

    double t_comp_end = MPI_Wtime();
    double compute_time = t_comp_end - t_comp_start;
    double max_compute_time = 0.0;
    double sum_compute_time = 0.0;

    pthread_mutex_lock(&queue_mutex);
    stop_pool = true;
    pthread_cond_broadcast(&queue_cond);
    pthread_mutex_unlock(&queue_mutex);

    for (int i = 0; i < num_threads; ++i) {
        pthread_join(threads[i], nullptr);
    }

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
            for (int j = 0; j < static_cast<int>(k); ++j) {
                gtset.insert(test_gt[j + i * test_gt_d]);
            }
            size_t acc = 0;
            auto& res = all_final_heaps[i];
            while (!res.empty()) {
                if (gtset.find(res.top().id) != gtset.end()) {
                    ++acc;
                }
                res.pop();
            }
            avg_recall += static_cast<float>(acc) / k;
        }
        std::cout << "[Batch-Task MPI+Pthreads | Nodes: " << num_procs
                  << " | Threads/Node: " << num_threads
                  << " | Batch: " << BATCH_SIZE << "]\n";
        std::cout << "average recall: " << avg_recall / test_number << "\n";
        std::cout << "Avg Local Compute (us) : " << (max_compute_time * 1000000.0) / test_number << "\n";
        std::cout << "Rank Compute Imbalance : " << load_imbalance << "\n";
        std::cout << "Avg Comm/Gather (us)   : " << (max_comm_merge_time * 1000000.0) / test_number << "\n";
        std::cout << "Avg Total Latency (us) : " << total_latency / test_number << "\n";
    }

    delete[] test_query;
    delete[] test_gt;
    delete[] base;
    MPI_Finalize();
    return 0;
}
