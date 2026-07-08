#pragma once
#include <queue>
#include "wrapper.h"

std::priority_queue<std::pair<float, uint32_t>>flat_simd_fast(float* base, float* query, size_t base_number, size_t vecdim, size_t k) {
    std::priority_queue<std::pair<float, uint32_t>> res_queue;

    const float* __restrict q_ptr = query;

    for (size_t i = 0; i < base_number; i++) {
        simd8float32 vec_sum; 
        vec_sum.zero();

        const float* __restrict base_vec = base + i * vecdim;
        size_t dim_idx = 0;

        while (dim_idx + 8 <= vecdim) {
            simd8float32 vec_base(base_vec + dim_idx);
            simd8float32 vec_query(q_ptr + dim_idx);
            vec_sum = vec_sum + vec_base * vec_query;
            dim_idx += 8;
        }

        float distance = vec_sum.horizontal_sum();

        for (; dim_idx < vecdim; dim_idx++) {
            distance += base_vec[dim_idx] * q_ptr[dim_idx];
        }

        distance = 1.0f - distance;

        if (res_queue.size() < k) {
           
            res_queue.emplace(distance, (uint32_t)i);
        } else {
            if (distance < res_queue.top().first) {
               
                res_queue.pop();
                res_queue.emplace(distance, (uint32_t)i);
            }
        }
    }

    return res_queue;
}