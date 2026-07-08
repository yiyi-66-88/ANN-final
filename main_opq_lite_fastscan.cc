#include <iostream>
#include <fstream>
#include <vector>
#include <unordered_set>
#include <chrono>
#include <cstdlib>
#include <limits>
#include <algorithm>
#include <numeric>
#include <cmath>

#include "PQ_fastscan.h"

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

        for (size_t i = 0; i < results[q].size(); ++i) {
            if (gt_set.find((int)results[q][i]) != gt_set.end()) {
                hit++;
            }
        }
    }

    return static_cast<double>(hit) / static_cast<double>(query_number * k);
}

// Build an OPQ-lite dimension permutation.
// This is not full iterative OPQ. It balances high-variance dimensions across PQ subspaces.
vector<size_t> build_variance_balanced_permutation(
    const float* base,
    size_t base_number,
    size_t vecdim,
    size_t M
) {
    const size_t sub_dim = vecdim / M;

    vector<double> mean(vecdim, 0.0);
    vector<double> var(vecdim, 0.0);

    for (size_t i = 0; i < base_number; ++i) {
        const float* x = base + i * vecdim;
        for (size_t d = 0; d < vecdim; ++d) {
            mean[d] += x[d];
        }
    }

    for (size_t d = 0; d < vecdim; ++d) {
        mean[d] /= static_cast<double>(base_number);
    }

    for (size_t i = 0; i < base_number; ++i) {
        const float* x = base + i * vecdim;
        for (size_t d = 0; d < vecdim; ++d) {
            double diff = static_cast<double>(x[d]) - mean[d];
            var[d] += diff * diff;
        }
    }

    for (size_t d = 0; d < vecdim; ++d) {
        var[d] /= static_cast<double>(base_number);
    }

    vector<size_t> dims(vecdim);
    iota(dims.begin(), dims.end(), 0);

    sort(dims.begin(), dims.end(), [&](size_t a, size_t b) {
        return var[a] > var[b];
    });

    vector<vector<size_t>> groups(M);
    for (size_t m = 0; m < M; ++m) {
        groups[m].reserve(sub_dim);
    }

    // Greedy round-robin: distribute high-variance dimensions to different subspaces.
    for (size_t i = 0; i < dims.size(); ++i) {
        size_t m = i % M;
        groups[m].push_back(dims[i]);
    }

    vector<size_t> perm;
    perm.reserve(vecdim);

    for (size_t m = 0; m < M; ++m) {
        for (size_t j = 0; j < groups[m].size(); ++j) {
            perm.push_back(groups[m][j]);
        }
    }

    return perm;
}

float* apply_permutation(
    const float* src,
    size_t n,
    size_t vecdim,
    const vector<size_t>& perm
) {
    float* dst = new float[n * vecdim];

    #pragma omp parallel for
    for (size_t i = 0; i < n; ++i) {
        const float* x = src + i * vecdim;
        float* y = dst + i * vecdim;

        for (size_t d = 0; d < vecdim; ++d) {
            y[d] = x[perm[d]];
        }
    }

    return dst;
}

int main(int argc, char** argv) {
    string data_path = "/anndata/";
    size_t test_number_limit = 1000;
    size_t k = 10;
    size_t p = 1000;

    if (argc >= 2) {
        test_number_limit = static_cast<size_t>(atoi(argv[1]));
    }

    if (argc >= 3) {
        p = static_cast<size_t>(atoi(argv[2]));
    }

    size_t base_number = 0, vecdim = 0;
    size_t query_number = 0, query_dim = 0;
    size_t gt_number = 0, gt_dim = 0;

    cout << "[OPQ-lite + PQ FastScan Test]" << endl;
    cout << "Loading data..." << endl;

    float* base = LoadData<float>(data_path + "DEEP100K.base.100k.fbin", base_number, vecdim);
    float* query = LoadData<float>(data_path + "DEEP100K.query.fbin", query_number, query_dim);
    int* gt = LoadData<int>(data_path + "DEEP100K.gt.query.100k.top100.bin", gt_number, gt_dim);

    if (query_dim != vecdim) {
        cerr << "Dimension mismatch: base dim = " << vecdim
             << ", query dim = " << query_dim << endl;
        return 1;
    }

    const size_t M = 8;
    size_t test_number = min(query_number, test_number_limit);

    cout << "Base number  : " << base_number << endl;
    cout << "Query number : " << test_number << endl;
    cout << "Vector dim   : " << vecdim << endl;
    cout << "Top-k        : " << k << endl;
    cout << "Candidate p  : " << p << endl;

    cout << "\nBuilding OPQ-lite permutation..." << endl;
    auto perm_start = chrono::high_resolution_clock::now();
    vector<size_t> perm = build_variance_balanced_permutation(base, base_number, vecdim, M);
    auto perm_end = chrono::high_resolution_clock::now();

    double perm_ms = chrono::duration<double, milli>(perm_end - perm_start).count();
    cout << "Permutation build time(ms): " << perm_ms << endl;

    cout << "\nApplying OPQ-lite permutation..." << endl;
    auto trans_start = chrono::high_resolution_clock::now();
    float* opq_base = apply_permutation(base, base_number, vecdim, perm);
    float* opq_query = apply_permutation(query, test_number, vecdim, perm);
    auto trans_end = chrono::high_resolution_clock::now();

    double transform_ms = chrono::duration<double, milli>(trans_end - trans_start).count();
    cout << "Transform time(ms): " << transform_ms << endl;

    cout << "\nBuilding PQ FastScan index on OPQ-lite vectors..." << endl;
    auto init_start = chrono::high_resolution_clock::now();
    lazy_init_pq(opq_base, base_number, vecdim);
    auto init_end = chrono::high_resolution_clock::now();

    double init_ms = chrono::duration<double, milli>(init_end - init_start).count();
    cout << "Index build time(ms): " << init_ms << endl;

    vector<vector<uint32_t>> all_results(test_number);

    cout << "\nSearching..." << endl;
    auto search_start = chrono::high_resolution_clock::now();

    for (size_t q = 0; q < test_number; ++q) {
        const float* qptr = opq_query + q * vecdim;

        auto heap = pq_search_two_stage(
            opq_base,
            qptr,
            base_number,
            vecdim,
            k,
            p
        );

        vector<uint32_t> ids;
        ids.reserve(k);

        while (!heap.empty() && ids.size() < k) {
            ids.push_back(heap.top().id);
            heap.pop();
        }

        all_results[q] = ids;
    }

    auto search_end = chrono::high_resolution_clock::now();

    double search_ms = chrono::duration<double, milli>(search_end - search_start).count();
    double latency_us = search_ms * 1000.0 / static_cast<double>(test_number);
    double qps = 1000000.0 / latency_us;

    double recall = compute_recall_at_k(
        all_results,
        gt,
        test_number,
        gt_dim,
        k
    );

    cout << "\n[OPQ-lite + PQ FastScan Result]" << endl;
    cout << "Recall@10              : " << recall << endl;
    cout << "Search time(ms)        : " << search_ms << endl;
    cout << "Avg latency(us/q)      : " << latency_us << endl;
    cout << "QPS                    : " << qps << endl;
    cout << "Permutation time(ms)   : " << perm_ms << endl;
    cout << "Transform time(ms)     : " << transform_ms << endl;
    cout << "Index build time(ms)   : " << init_ms << endl;
    cout << "---------------------------------------" << endl;

    delete[] base;
    delete[] query;
    delete[] gt;
    delete[] opq_base;
    delete[] opq_query;

    return 0;
}
