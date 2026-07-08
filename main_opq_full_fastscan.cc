#include <iostream>
#include <fstream>
#include <vector>
#include <unordered_set>
#include <chrono>
#include <cstdlib>
#include <algorithm>

#include "OPQ_full_fastscan.h"

using namespace std;

template<typename T>
T* LoadData(const string& data_path, size_t& n, size_t& d) {
    ifstream fin(data_path, ios::in | ios::binary);

    if (!fin) {
        cerr << "Cannot open " << data_path << endl;
        exit(1);
    }

    fin.read((char*)&n, 4);
    fin.read((char*)&d, 4);

    T* data = new T[n * d];
    fin.read((char*)data, n * d * sizeof(T));
    fin.close();

    return data;
}

double compute_recall_at_k(
    const vector<vector<uint32_t>>& results,
    const int* gt,
    size_t query_number,
    size_t gt_dim,
    size_t k
) {
    size_t hit = 0;

    for (size_t q = 0; q < query_number; ++q) {
        unordered_set<int> gt_set;
        gt_set.reserve(k * 2);

        for (size_t i = 0; i < k; ++i) {
            gt_set.insert(gt[q * gt_dim + i]);
        }

        for (uint32_t id : results[q]) {
            if (gt_set.find(static_cast<int>(id)) != gt_set.end()) {
                hit++;
            }
        }
    }

    return static_cast<double>(hit) /
           static_cast<double>(query_number * k);
}

int main(int argc, char** argv) {
    string data_path = "/anndata/";

    size_t test_number_limit = 1000;
    size_t p = 1000;
    size_t train_limit = 8000;
    size_t opq_iters = 2;
    size_t pq_iters = 2;
    size_t k = 10;

    if (argc >= 2) {
        test_number_limit = static_cast<size_t>(atoi(argv[1]));
    }

    if (argc >= 3) {
        p = static_cast<size_t>(atoi(argv[2]));
    }

    if (argc >= 4) {
        train_limit = static_cast<size_t>(atoi(argv[3]));
    }

    if (argc >= 5) {
        opq_iters = static_cast<size_t>(atoi(argv[4]));
    }

    if (argc >= 6) {
        pq_iters = static_cast<size_t>(atoi(argv[5]));
    }

    size_t base_number = 0, vecdim = 0;
    size_t query_number = 0, query_dim = 0;
    size_t gt_number = 0, gt_dim = 0;

    cout << "[OPQ-Full + PQ FastScan Test]" << endl;
    cout << "Loading data..." << endl;

    float* base = LoadData<float>(
        data_path + "DEEP100K.base.100k.fbin",
        base_number,
        vecdim
    );

    float* query = LoadData<float>(
        data_path + "DEEP100K.query.fbin",
        query_number,
        query_dim
    );

    int* gt = LoadData<int>(
        data_path + "DEEP100K.gt.query.100k.top100.bin",
        gt_number,
        gt_dim
    );

    if (vecdim != query_dim) {
        cerr << "Dimension mismatch." << endl;
        return 1;
    }

    size_t test_number = min(query_number, test_number_limit);

    cout << "Base number     : " << base_number << endl;
    cout << "Query number    : " << test_number << endl;
    cout << "Vector dim      : " << vecdim << endl;
    cout << "Top-k           : " << k << endl;
    cout << "Candidate p     : " << p << endl;
    cout << "Train limit     : " << train_limit << endl;
    cout << "OPQ iters       : " << opq_iters << endl;
    cout << "PQ iters        : " << pq_iters << endl;

    OPQFullFastScanIndex index;

    cout << "\nTraining OPQ-Full index..." << endl;

    auto build_start = chrono::high_resolution_clock::now();

    index.train(
        base,
        base_number,
        vecdim,
        train_limit,
        opq_iters,
        pq_iters
    );

    auto build_end = chrono::high_resolution_clock::now();

    double build_ms =
        chrono::duration<double, milli>(build_end - build_start).count();

    cout << "Total OPQ-Full build time(ms): " << build_ms << endl;

    vector<vector<uint32_t>> results(test_number);

    cout << "\nSearching..." << endl;

    auto search_start = chrono::high_resolution_clock::now();

    for (size_t q = 0; q < test_number; ++q) {
        results[q] = index.search(
            base,
            query + q * vecdim,
            k,
            p
        );
    }

    auto search_end = chrono::high_resolution_clock::now();

    double search_ms =
        chrono::duration<double, milli>(search_end - search_start).count();

    double latency_us =
        search_ms * 1000.0 / static_cast<double>(test_number);

    double qps = 1000000.0 / latency_us;

    double recall = compute_recall_at_k(
        results,
        gt,
        test_number,
        gt_dim,
        k
    );

    cout << "\n[OPQ-Full + PQ FastScan Result]" << endl;
    cout << "Recall@10              : " << recall << endl;
    cout << "Search time(ms)        : " << search_ms << endl;
    cout << "Avg latency(us/q)      : " << latency_us << endl;
    cout << "QPS                    : " << qps << endl;
    cout << "Build time(ms)         : " << build_ms << endl;
    cout << "Candidate p            : " << p << endl;
    cout << "Train limit            : " << train_limit << endl;
    cout << "OPQ iters              : " << opq_iters << endl;
    cout << "PQ iters               : " << pq_iters << endl;
    cout << "---------------------------------------" << endl;

    delete[] base;
    delete[] query;
    delete[] gt;

    return 0;
}
