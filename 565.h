#pragma once
#include <queue>
#include <vector>
#include <limits>
#include <omp.h>
#include "wrapper.h"

struct FastResult {
    float dist;
    uint32_t id;
};


inline std::priority_queue<std::pair<float, uint32_t>> flat_search_omp_base(
    const float* __restrict base, 
    const float* __restrict query, 
    size_t base_number, 
    size_t vecdim, 
    size_t k,
    size_t p) 
{
    int max_threads = omp_get_max_threads();
    
    std::vector<std::priority_queue<std::pair<float, uint32_t>>> local_queues(max_threads);

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        FastResult heap[128]; 
        size_t heap_sz = 0;
        float threshold = std::numeric_limits<float>::max();

        auto sift_down = [&](uint32_t idx) {
            FastResult tmp = heap[idx];
            uint32_t half = heap_sz >> 1;
            while (idx < half) {
                uint32_t child = (idx << 1) + 1;
                uint32_t right = child + 1;
                if (right < heap_sz && heap[right].dist > heap[child].dist) {
                    child = right;
                }
                if (tmp.dist >= heap[child].dist) break;
                heap[idx] = heap[child];
                idx = child;
            }
            heap[idx] = tmp;
        };

        if (vecdim == 96) {
            const simd8float32 q0(query + 0);   const simd8float32 q1(query + 8);
            const simd8float32 q2(query + 16);  const simd8float32 q3(query + 24);
            const simd8float32 q4(query + 32);  const simd8float32 q5(query + 40);
            const simd8float32 q6(query + 48);  const simd8float32 q7(query + 56);
            const simd8float32 q8(query + 64);  const simd8float32 q9(query + 72);
            const simd8float32 q10(query + 80); const simd8float32 q11(query + 88);

            #pragma omp for nowait
            for (size_t i = 0; i < base_number; i++) {
                const float* __restrict b = base + i * 96;
                simd8float32 s0, s1, s2, s3;
                s0.zero(); s1.zero(); s2.zero(); s3.zero();

                s0 = s0 + simd8float32(b + 0)  * q0; s1 = s1 + simd8float32(b + 8)  * q1;
                s2 = s2 + simd8float32(b + 16) * q2; s3 = s3 + simd8float32(b + 24) * q3;
                s0 = s0 + simd8float32(b + 32) * q4; s1 = s1 + simd8float32(b + 40) * q5;
                s2 = s2 + simd8float32(b + 48) * q6; s3 = s3 + simd8float32(b + 56) * q7;
                s0 = s0 + simd8float32(b + 64) * q8; s1 = s1 + simd8float32(b + 72) * q9;
                s2 = s2 + simd8float32(b + 80) * q10;s3 = s3 + simd8float32(b + 88) * q11;

                float distance = 1.0f - (s0 + s1 + s2 + s3).horizontal_sum();

                if (distance < threshold) {
                    if (heap_sz < p) {
                        heap[heap_sz] = {distance, (uint32_t)i};
                        heap_sz++;
                        if (heap_sz == p) {
                            for (int j = (p >> 1) - 1; j >= 0; --j) sift_down(j);
                            threshold = heap[0].dist;
                        }
                    } else {
                        heap[0] = {distance, (uint32_t)i};
                        sift_down(0);
                        threshold = heap[0].dist;
                    }
                }
            }
        } else {
  
            size_t simd_chunks = vecdim / 8;
            std::vector<simd8float32> query_simd(simd_chunks);
            for (size_t j = 0; j < simd_chunks; ++j) {
                query_simd[j] = simd8float32(query + j * 8);
            }

            #pragma omp for nowait
            for (size_t i = 0; i < base_number; i++) {
                simd8float32 vec_sum;
                vec_sum.zero();
                const float* __restrict b = base + i * vecdim;
                
                for (size_t j = 0; j < simd_chunks; ++j) {
                    vec_sum = vec_sum + simd8float32(b + j * 8) * query_simd[j];
                }

                float distance = vec_sum.horizontal_sum();

                for (size_t j = simd_chunks * 8; j < vecdim; ++j) {
                    distance += b[j] * query[j];
                }

                distance = 1.0f - distance;

                if (distance < threshold) {
                    if (heap_sz < p) {
                        heap[heap_sz] = {distance, (uint32_t)i};
                        heap_sz++;
                        if (heap_sz == p) {
                            for (int j = (p >> 1) - 1; j >= 0; --j) sift_down(j);
                            threshold = heap[0].dist;
                        }
                    } else {
                        heap[0] = {distance, (uint32_t)i};
                        sift_down(0);
                        threshold = heap[0].dist;
                    }
                }
            }
        }

        for (size_t i = 0; i < heap_sz; i++) {
            local_queues[tid].emplace(heap[i].dist, heap[i].id);
        }
    } 

    std::priority_queue<std::pair<float, uint32_t>> global_queue;
    for (int i = 0; i < max_threads; ++i) {
        while (!local_queues[i].empty()) {
            global_queue.push(local_queues[i].top());
            local_queues[i].pop();

            if (global_queue.size() > k) {
                global_queue.pop();
            }
        }
    }

    return global_queue;
}