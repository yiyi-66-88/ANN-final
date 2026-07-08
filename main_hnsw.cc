#include <vector>
#include <cstring>
#include <string>
#include <iostream>
#include <fstream>
#include <set>
#include <sys/time.h>
#include <omp.h>
#include "hnswlib/hnswlib/hnswlib.h"

using namespace hnswlib;

template<typename T>
T *LoadData(std::string data_path, size_t& n, size_t& d) {
    std::ifstream fin;
    fin.open(data_path, std::ios::in | std::ios::binary);
    fin.read((char*)&n, 4);
    fin.read((char*)&d, 4);
    T* data = new T[n * d];
    int sz = sizeof(T);
    for(int i = 0; i < n; ++i){
        fin.read(((char*)data + i * d * sz), d * sz);
    }
    fin.close();
    return data;
}

int main(int argc, char *argv[]) {
    size_t test_number = 0, base_number = 0;
    size_t test_gt_d = 0, vecdim = 0;

    std::string data_path = "/anndata/"; 
    auto test_query = LoadData<float>(data_path + "DEEP100K.query.fbin", test_number, vecdim);
    auto test_gt = LoadData<int>(data_path + "DEEP100K.gt.query.100k.top100.bin", test_number, test_gt_d);
    auto base = LoadData<float>(data_path + "DEEP100K.base.100k.fbin", base_number, vecdim);
    
    test_number = 2000;
    size_t k = 10;
    unsigned long Converter = 1000 * 1000;
    
    size_t M = 16;
    size_t ef_construction = 200;
    size_t ef_search = 50;

    hnswlib::L2Space space(vecdim);
    hnswlib::HierarchicalNSW<float>* alg_hnsw = new hnswlib::HierarchicalNSW<float>(&space, base_number, M, ef_construction);

    for (size_t i = 0; i < base_number; i++) {
        alg_hnsw->addPoint(base + i * vecdim, i);
    }

    alg_hnsw->setEf(ef_search);

    std::vector<std::priority_queue<std::pair<float, labeltype>>> batch_results(test_number);

    struct timeval val, newVal;
    gettimeofday(&val, NULL);

    for (size_t i = 0; i < test_number; ++i) {
        batch_results[i] = alg_hnsw->searchKnn(test_query + i * vecdim, k);
    }

    gettimeofday(&newVal, NULL);
    int64_t total_latency = (newVal.tv_sec * Converter + newVal.tv_usec) - (val.tv_sec * Converter + val.tv_usec);

    float avg_recall = 0;
    for(int i = 0; i < test_number; ++i) {
        std::set<uint32_t> gtset;
        for(int j = 0; j < k; ++j) { 
            gtset.insert(test_gt[j + i * test_gt_d]);
        }
        
        size_t acc = 0;
        auto& res = batch_results[i];
        while (!res.empty()) {   
            if(gtset.find(res.top().second) != gtset.end()) {
                ++acc;
            }
            res.pop();
        }
        avg_recall += (float)acc / k;
    }

    std::cout << "average recall: " << avg_recall / test_number << "\n";
    std::cout << "average latency (us): " << (float)total_latency / test_number << "\n";

    delete[] test_query;
    delete[] test_gt;
    delete[] base;
    delete alg_hnsw;

    return 0;
}