#pragma once
#include "hnswlib/hnswlib/hnswlib.h"
#include <cmath>
#include <cstdint>

// 对称距离计算 (SDC)：两个输入都是 uint8_t
float sq_distance(const void* pVect1v, const void* pVect2v, const void* qty_ptr) {
    uint8_t* pVect1 = (uint8_t*)pVect1v;
    uint8_t* pVect2 = (uint8_t*)pVect2v;
    size_t qty = *((size_t*)qty_ptr);

    int32_t res = 0;
    for (size_t i = 0; i < qty; i++) {
        int32_t t = (int32_t)pVect1[i] - (int32_t)pVect2[i];
        res += t * t;
    }
    return (float)res;
}

class SQ8Space : public hnswlib::SpaceInterface<float> {
    hnswlib::DISTFUNC<float> fstdistfunc_;
    size_t data_size_;
    size_t dim_;

public:
    SQ8Space(size_t dim) {
        fstdistfunc_ = sq_distance;
        dim_ = dim;
        data_size_ = dim * sizeof(uint8_t);
    }

    size_t get_data_size() override {
        return data_size_;
    }

    hnswlib::DISTFUNC<float> get_dist_func() override {
        return fstdistfunc_;
    }

    void* get_dist_func_param() override {
        return &dim_;
    }
};