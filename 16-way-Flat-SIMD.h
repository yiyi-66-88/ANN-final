#pragma once
#include <queue>
#include "wrapper.h"

std::priority_queue<std::pair<float, uint32_t>> flat_search_16(float* base, float* query, size_t base_number, size_t vecdim, size_t k) {
    std::priority_queue<std::pair<float, uint32_t>> res_queue;

    const float* q_ptr = query;

    for (size_t i = 0; i < base_number; i++) {
        simd8float32 vec_sum0, vec_sum1;
        vec_sum0.zero();
        vec_sum1.zero();

        const float* base_vec = base + i * vecdim;
        size_t dim_idx = 0;

        while (dim_idx + 16 <= vecdim) {
            simd8float32 b0(base_vec + dim_idx);
            simd8float32 q0(q_ptr + dim_idx);
            vec_sum0 = vec_sum0 + b0 * q0;

            simd8float32 b1(base_vec + dim_idx + 8);
            simd8float32 q1(q_ptr + dim_idx + 8);
            vec_sum1 = vec_sum1 + b1 * q1;

            dim_idx += 16;
        }

        simd8float32 vec_sum = vec_sum0 + vec_sum1;

        if (dim_idx + 8 <= vecdim) {
            simd8float32 b(base_vec + dim_idx);
            simd8float32 q(q_ptr + dim_idx);
            vec_sum = vec_sum + b * q;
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