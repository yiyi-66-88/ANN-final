#pragma once
#include <queue>
#include "wrapper.h"

std::priority_queue<std::pair<float, uint32_t>> flat_search_8_cache(float* base, float* query, size_t base_num, size_t vec_dim, size_t k) {
    std::priority_queue<std::pair<float, uint32_t>> res;

    for (size_t i = 0; i < base_num; i++) {
        simd8float32 sum_vec;
        sum_vec.zero();

        float const* base_ptr = base + i * vec_dim;
        float const* query_ptr = query;

        size_t idx = 0;

        while (idx + 8 <= vec_dim) {
            simd8float32 vb(base_ptr + idx);
            simd8float32 vq(query_ptr + idx);

            sum_vec = sum_vec + vb * vq;

            idx += 8;
        }

        float dist = sum_vec.horizontal_sum();


        for (; idx < vec_dim; idx++) {
            dist += *(base_ptr + idx) * *(query_ptr + idx);
        }

        dist = 1.0f - dist;

        if (res.size() < k) {
            res.push(std::make_pair(dist, (uint32_t)i));
        } else {
            if (dist < res.top().first) {
                res.pop();
                res.push(std::make_pair(dist, (uint32_t)i));
            }
        }
    }

    return res;
}