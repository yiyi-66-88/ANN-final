#include <iostream>
#include <fstream>
#include <vector>
#include <unordered_set>
#include <chrono>
#include <cstdlib>
#include <algorithm>
#include <queue>
#include <limits>

#include "hnswlib/hnswlib.h"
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

        for (uint32_t id : results[q]) {
            if (gt_set.find((int)id) != gt_set.end()) {
                hit++;
            }
        }
    }

    return static_cast<double>(hit) / static_cast<double>(query_number * k);
}

vector<uint32_t> drain_hnsw_heap(
    priority_queue<pair<float, hnswlib::labeltype>>& heap,
    size_t limit
) {
    vector<pair<float, uint32_t>> tmp;
    tmp.reserve(heap.size());

    while (!heap.empty()) {
        tmp.push_back({
            heap.top().first,
            static_cast<uint32_t>(heap.top().second)
        });
        heap.pop();
    }

    sort(tmp.begin(), tmp.end(), [](const auto& a, const auto& b) {
        return a.first < b.first;
    });

    vector<uint32_t> ids;
    ids.reserve(limit);

    for (size_t i = 0; i < tmp.size() && ids.size() < limit; ++i) {
        ids.push_back(tmp[i].second);
    }

    return ids;
}

float pq_approx_score_for_id(
    const float* query,
    uint32_t id,
    size_t base_number,
    size_t vecdim
) {
    const size_t M = 8;
    const size_t K = 256;
    const size_t sub_dim = vecdim / M;

    float score = 0.0f;

    for (size_t m = 0; m < M; ++m) {
        uint8_t code = g_pq_base[m * base_number + id];
        const float* centroid = g_codebooks + (m * K + code) * sub_dim;
        const float* q_sub = query + m * sub_dim;

        float dot = 0.0f;
        for (size_t d = 0; d < sub_dim; ++d) {
            dot += q_sub[d] * centroid[d];
        }

        // PQ_fastscan 中使用 -dot 作为距离，越小越好
        score += -dot;
    }

    return score;
}

vector<uint32_t> pq_rerank_candidates(
    const float* query,
    const vector<uint32_t>& candidates,
    size_t base_number,
    size_t vecdim,
    size_t k
) {
    vector<pair<float, uint32_t>> scored;
    scored.reserve(candidates.size());

    for (uint32_t id : candidates) {
        float dist = pq_approx_score_for_id(query, id, base_number, vecdim);
        scored.push_back({dist, id});
    }

    sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
        return a.first < b.first;
    });

    vector<uint32_t> result;
    result.reserve(k);

    for (size_t i = 0; i < scored.size() && result.size() < k; ++i) {
        result.push_back(scored[i].second);
    }

    return result;
}

int main(int argc, char** argv) {
    string data_path = "/anndata/";

    size_t test_number_limit = 200;
    size_t candidate_c = 100;
    size_t ef_search = 100;
    size_t k = 10;

    if (argc >= 2) {
        test_number_limit = static_cast<size_t>(atoi(argv[1]));
    }

    if (argc >= 3) {
        candidate_c = static_cast<size_t>(atoi(argv[2]));
    }

    if (argc >= 4) {
        ef_search = static_cast<size_t>(atoi(argv[3]));
    }

    if (ef_search < candidate_c) {
        ef_search = candidate_c;
    }

    size_t base_number = 0, vecdim = 0;
    size_t query_number = 0, query_dim = 0;
    size_t gt_number = 0, gt_dim = 0;

    cout << "[HNSW-PQ-Lite Test]" << endl;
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

    if (query_dim != vecdim) {
        cerr << "Dimension mismatch: base dim = " << vecdim
             << ", query dim = " << query_dim << endl;
        return 1;
    }

    size_t test_number = min(query_number, test_number_limit);

    cout << "Base number    : " << base_number << endl;
    cout << "Query number   : " << test_number << endl;
    cout << "Vector dim     : " << vecdim << endl;
    cout << "Top-k          : " << k << endl;
    cout << "Candidate C    : " << candidate_c << endl;
    cout << "HNSW ef_search : " << ef_search << endl;

    const size_t hnsw_M = 16;
    const size_t ef_construction = 200;

    cout << "\nBuilding HNSW index..." << endl;

    auto hnsw_build_start = chrono::high_resolution_clock::now();

    hnswlib::InnerProductSpace space(vecdim);
    hnswlib::HierarchicalNSW<float> hnsw(
        &space,
        base_number,
        hnsw_M,
        ef_construction
    );

    for (size_t i = 0; i < base_number; ++i) {
        hnsw.addPoint(base + i * vecdim, i);
    }

    hnsw.setEf(ef_search);

    auto hnsw_build_end = chrono::high_resolution_clock::now();

    double hnsw_build_ms =
        chrono::duration<double, milli>(hnsw_build_end - hnsw_build_start).count();

    cout << "HNSW build time(ms): " << hnsw_build_ms << endl;

    cout << "\nBuilding PQ codebooks and codes..." << endl;

    auto pq_build_start = chrono::high_resolution_clock::now();
    lazy_init_pq(base, base_number, vecdim);
    auto pq_build_end = chrono::high_resolution_clock::now();

    double pq_build_ms =
        chrono::duration<double, milli>(pq_build_end - pq_build_start).count();

    cout << "PQ build time(ms): " << pq_build_ms << endl;

    vector<vector<uint32_t>> hnsw_results(test_number);
    vector<vector<uint32_t>> hnsw_pq_results(test_number);

    cout << "\nRunning HNSW baseline..." << endl;

    auto hnsw_search_start = chrono::high_resolution_clock::now();

    for (size_t q = 0; q < test_number; ++q) {
        auto heap = hnsw.searchKnn(query + q * vecdim, k);
        hnsw_results[q] = drain_hnsw_heap(heap, k);
    }

    auto hnsw_search_end = chrono::high_resolution_clock::now();

    double hnsw_search_ms =
        chrono::duration<double, milli>(hnsw_search_end - hnsw_search_start).count();

    cout << "\nRunning HNSW-PQ-Lite..." << endl;

    auto hnsw_pq_search_start = chrono::high_resolution_clock::now();

    for (size_t q = 0; q < test_number; ++q) {
        const float* qptr = query + q * vecdim;

        auto cand_heap = hnsw.searchKnn(qptr, candidate_c);
        vector<uint32_t> candidates = drain_hnsw_heap(cand_heap, candidate_c);

        hnsw_pq_results[q] = pq_rerank_candidates(
            qptr,
            candidates,
            base_number,
            vecdim,
            k
        );
    }

    auto hnsw_pq_search_end = chrono::high_resolution_clock::now();

    double hnsw_pq_search_ms =
        chrono::duration<double, milli>(hnsw_pq_search_end - hnsw_pq_search_start).count();

    double hnsw_latency_us =
        hnsw_search_ms * 1000.0 / static_cast<double>(test_number);

    double hnsw_pq_latency_us =
        hnsw_pq_search_ms * 1000.0 / static_cast<double>(test_number);

    double hnsw_qps = 1000000.0 / hnsw_latency_us;
    double hnsw_pq_qps = 1000000.0 / hnsw_pq_latency_us;

    double hnsw_recall = compute_recall_at_k(
        hnsw_results,
        gt,
        test_number,
        gt_dim,
        k
    );

    double hnsw_pq_recall = compute_recall_at_k(
        hnsw_pq_results,
        gt,
        test_number,
        gt_dim,
        k
    );

    cout << "\n[HNSW Baseline Result]" << endl;
    cout << "Recall@10           : " << hnsw_recall << endl;
    cout << "Search time(ms)     : " << hnsw_search_ms << endl;
    cout << "Avg latency(us/q)   : " << hnsw_latency_us << endl;
    cout << "QPS                 : " << hnsw_qps << endl;

    cout << "\n[HNSW-PQ-Lite Result]" << endl;
    cout << "Recall@10           : " << hnsw_pq_recall << endl;
    cout << "Search time(ms)     : " << hnsw_pq_search_ms << endl;
    cout << "Avg latency(us/q)   : " << hnsw_pq_latency_us << endl;
    cout << "QPS                 : " << hnsw_pq_qps << endl;
    cout << "Candidate C         : " << candidate_c << endl;
    cout << "HNSW ef_search      : " << ef_search << endl;
    cout << "HNSW build time(ms) : " << hnsw_build_ms << endl;
    cout << "PQ build time(ms)   : " << pq_build_ms << endl;
    cout << "---------------------------------------" << endl;

    delete[] base;
    delete[] query;
    delete[] gt;

    return 0;
}
