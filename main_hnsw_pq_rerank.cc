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

        // 与 PQ_fastscan 保持一致：使用 -dot 作为距离，越小越好
        score += -dot;
    }

    return score;
}

float exact_score_for_id(
    const float* base,
    const float* query,
    uint32_t id,
    size_t vecdim
) {
    const float* x = base + static_cast<size_t>(id) * vecdim;

    float dot = 0.0f;
    for (size_t d = 0; d < vecdim; ++d) {
        dot += query[d] * x[d];
    }

    // InnerProduct 检索中 dot 越大越好，这里转成距离，越小越好
    return -dot;
}

vector<uint32_t> pq_only_rerank(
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

vector<uint32_t> pq_then_exact_rerank(
    const float* base,
    const float* query,
    const vector<uint32_t>& candidates,
    size_t base_number,
    size_t vecdim,
    size_t k,
    size_t rerank_R
) {
    if (rerank_R < k) {
        rerank_R = k;
    }

    if (rerank_R > candidates.size()) {
        rerank_R = candidates.size();
    }

    vector<pair<float, uint32_t>> pq_scored;
    pq_scored.reserve(candidates.size());

    for (uint32_t id : candidates) {
        float dist = pq_approx_score_for_id(query, id, base_number, vecdim);
        pq_scored.push_back({dist, id});
    }

    nth_element(
        pq_scored.begin(),
        pq_scored.begin() + rerank_R,
        pq_scored.end(),
        [](const auto& a, const auto& b) {
            return a.first < b.first;
        }
    );

    pq_scored.resize(rerank_R);

    vector<pair<float, uint32_t>> exact_scored;
    exact_scored.reserve(rerank_R);

    for (const auto& item : pq_scored) {
        uint32_t id = item.second;
        float dist = exact_score_for_id(base, query, id, vecdim);
        exact_scored.push_back({dist, id});
    }

    sort(exact_scored.begin(), exact_scored.end(), [](const auto& a, const auto& b) {
        return a.first < b.first;
    });

    vector<uint32_t> result;
    result.reserve(k);

    for (size_t i = 0; i < exact_scored.size() && result.size() < k; ++i) {
        result.push_back(exact_scored[i].second);
    }

    return result;
}

int main(int argc, char** argv) {
    string data_path = "/anndata/";

    size_t test_number_limit = 200;
    size_t candidate_C = 200;
    size_t ef_search = 200;
    size_t rerank_R = 100;
    size_t k = 10;

    if (argc >= 2) {
        test_number_limit = static_cast<size_t>(atoi(argv[1]));
    }

    if (argc >= 3) {
        candidate_C = static_cast<size_t>(atoi(argv[2]));
    }

    if (argc >= 4) {
        ef_search = static_cast<size_t>(atoi(argv[3]));
    }

    if (argc >= 5) {
        rerank_R = static_cast<size_t>(atoi(argv[4]));
    }

    if (ef_search < candidate_C) {
        ef_search = candidate_C;
    }

    if (rerank_R > candidate_C) {
        rerank_R = candidate_C;
    }

    size_t base_number = 0, vecdim = 0;
    size_t query_number = 0, query_dim = 0;
    size_t gt_number = 0, gt_dim = 0;

    cout << "[HNSW-PQ-ExactRerank Test]" << endl;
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
        cerr << "Dimension mismatch." << endl;
        return 1;
    }

    size_t test_number = min(query_number, test_number_limit);

    cout << "Base number    : " << base_number << endl;
    cout << "Query number   : " << test_number << endl;
    cout << "Vector dim     : " << vecdim << endl;
    cout << "Top-k          : " << k << endl;
    cout << "Candidate C    : " << candidate_C << endl;
    cout << "HNSW ef_search : " << ef_search << endl;
    cout << "PQ rerank_R    : " << rerank_R << endl;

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
    vector<vector<uint32_t>> pq_only_results(test_number);
    vector<vector<uint32_t>> pq_exact_results(test_number);

    cout << "\nRunning HNSW baseline..." << endl;

    auto hnsw_search_start = chrono::high_resolution_clock::now();

    for (size_t q = 0; q < test_number; ++q) {
        auto heap = hnsw.searchKnn(query + q * vecdim, k);
        hnsw_results[q] = drain_hnsw_heap(heap, k);
    }

    auto hnsw_search_end = chrono::high_resolution_clock::now();

    cout << "\nRunning HNSW-PQ-only..." << endl;

    auto pq_only_start = chrono::high_resolution_clock::now();

    for (size_t q = 0; q < test_number; ++q) {
        const float* qptr = query + q * vecdim;

        auto cand_heap = hnsw.searchKnn(qptr, candidate_C);
        vector<uint32_t> candidates = drain_hnsw_heap(cand_heap, candidate_C);

        pq_only_results[q] = pq_only_rerank(
            qptr,
            candidates,
            base_number,
            vecdim,
            k
        );
    }

    auto pq_only_end = chrono::high_resolution_clock::now();

    cout << "\nRunning HNSW-PQ-ExactRerank..." << endl;

    auto pq_exact_start = chrono::high_resolution_clock::now();

    for (size_t q = 0; q < test_number; ++q) {
        const float* qptr = query + q * vecdim;

        auto cand_heap = hnsw.searchKnn(qptr, candidate_C);
        vector<uint32_t> candidates = drain_hnsw_heap(cand_heap, candidate_C);

        pq_exact_results[q] = pq_then_exact_rerank(
            base,
            qptr,
            candidates,
            base_number,
            vecdim,
            k,
            rerank_R
        );
    }

    auto pq_exact_end = chrono::high_resolution_clock::now();

    double hnsw_ms =
        chrono::duration<double, milli>(hnsw_search_end - hnsw_search_start).count();

    double pq_only_ms =
        chrono::duration<double, milli>(pq_only_end - pq_only_start).count();

    double pq_exact_ms =
        chrono::duration<double, milli>(pq_exact_end - pq_exact_start).count();

    double hnsw_latency_us = hnsw_ms * 1000.0 / static_cast<double>(test_number);
    double pq_only_latency_us = pq_only_ms * 1000.0 / static_cast<double>(test_number);
    double pq_exact_latency_us = pq_exact_ms * 1000.0 / static_cast<double>(test_number);

    double hnsw_recall = compute_recall_at_k(
        hnsw_results,
        gt,
        test_number,
        gt_dim,
        k
    );

    double pq_only_recall = compute_recall_at_k(
        pq_only_results,
        gt,
        test_number,
        gt_dim,
        k
    );

    double pq_exact_recall = compute_recall_at_k(
        pq_exact_results,
        gt,
        test_number,
        gt_dim,
        k
    );

    cout << "\n[HNSW Baseline Result]" << endl;
    cout << "Recall@10           : " << hnsw_recall << endl;
    cout << "Search time(ms)     : " << hnsw_ms << endl;
    cout << "Avg latency(us/q)   : " << hnsw_latency_us << endl;
    cout << "QPS                 : " << 1000000.0 / hnsw_latency_us << endl;

    cout << "\n[HNSW-PQ-only Result]" << endl;
    cout << "Recall@10           : " << pq_only_recall << endl;
    cout << "Search time(ms)     : " << pq_only_ms << endl;
    cout << "Avg latency(us/q)   : " << pq_only_latency_us << endl;
    cout << "QPS                 : " << 1000000.0 / pq_only_latency_us << endl;

    cout << "\n[HNSW-PQ-ExactRerank Result]" << endl;
    cout << "Recall@10           : " << pq_exact_recall << endl;
    cout << "Search time(ms)     : " << pq_exact_ms << endl;
    cout << "Avg latency(us/q)   : " << pq_exact_latency_us << endl;
    cout << "QPS                 : " << 1000000.0 / pq_exact_latency_us << endl;
    cout << "Candidate C         : " << candidate_C << endl;
    cout << "PQ rerank_R         : " << rerank_R << endl;
    cout << "HNSW ef_search      : " << ef_search << endl;
    cout << "HNSW build time(ms) : " << hnsw_build_ms << endl;
    cout << "PQ build time(ms)   : " << pq_build_ms << endl;
    cout << "---------------------------------------" << endl;

    delete[] base;
    delete[] query;
    delete[] gt;

    return 0;
}
