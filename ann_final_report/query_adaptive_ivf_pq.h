#ifndef QUERY_ADAPTIVE_IVF_PQ_H
#define QUERY_ADAPTIVE_IVF_PQ_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

/*
 * Query-Adaptive IVF-PQ 参数选择模块
 *
 * 核心思想：
 * 1. 对每条 query 计算其到 IVF centroid 的距离；
 * 2. 取最近 centroid 距离 d1 和第二近 centroid 距离 d2；
 * 3. 用 gap_ratio = (d2 - d1) / (|d1| + eps) 判断 query 难度；
 * 4. 简单 query 使用较小 nprobe / rerank_R；
 * 5. 困难 query 使用较大 nprobe / rerank_R。
 */

struct AdaptiveIVFPQParam {
    int nprobe;
    int rerank_R;
    int level;              // 0 easy, 1 medium, 2 hard
    float gap_ratio;
    const char* level_name;
};

inline AdaptiveIVFPQParam choose_adaptive_ivf_pq_param(
    float d1,
    float d2,
    float easy_threshold = 0.25f,
    float medium_threshold = 0.10f
) {
    const float eps = 1e-6f;
    float gap_ratio = (d2 - d1) / (std::fabs(d1) + eps);

    AdaptiveIVFPQParam param;

    if (gap_ratio >= easy_threshold) {
        // 最近簇明显更近，query 容易，只查较少簇
        param.nprobe = 8;
        param.rerank_R = 50;
        param.level = 0;
        param.level_name = "easy";
    } else if (gap_ratio >= medium_threshold) {
        // query 难度中等，使用原先折中配置
        param.nprobe = 10;
        param.rerank_R = 50;
        param.level = 1;
        param.level_name = "medium";
    } else {
        // query 靠近簇边界，需要扩大搜索范围
        param.nprobe = 16;
        param.rerank_R = 100;
        param.level = 2;
        param.level_name = "hard";
    }

    param.gap_ratio = gap_ratio;
    return param;
}

inline float l2_dist_ptr(
    const float* a,
    const float* b,
    int dim
) {
    float sum = 0.0f;

    for (int i = 0; i < dim; ++i) {
        float diff = a[i] - b[i];
        sum += diff * diff;
    }

    return sum;
}

inline AdaptiveIVFPQParam choose_adaptive_ivf_pq_param_from_centroids(
    const float* query,
    const float* centroids,
    int nlist,
    int dim,
    float easy_threshold = 0.25f,
    float medium_threshold = 0.10f
) {
    std::vector<std::pair<float, int>> dist;
    dist.reserve(nlist);

    for (int c = 0; c < nlist; ++c) {
        const float* centroid = centroids + static_cast<size_t>(c) * dim;
        float d = l2_dist_ptr(query, centroid, dim);
        dist.push_back({d, c});
    }

    std::nth_element(
        dist.begin(),
        dist.begin() + 1,
        dist.end(),
        [](const auto& x, const auto& y) {
            return x.first < y.first;
        }
    );

    float d1 = dist[0].first;
    float d2 = dist[1].first;

    if (d2 < d1) {
        std::swap(d1, d2);
    }

    return choose_adaptive_ivf_pq_param(
        d1,
        d2,
        easy_threshold,
        medium_threshold
    );
}

struct AdaptiveIVFPQStats {
    int total = 0;
    int easy = 0;
    int medium = 0;
    int hard = 0;

    long long sum_nprobe = 0;
    long long sum_rerank_R = 0;

    void add(const AdaptiveIVFPQParam& p) {
        total++;
        sum_nprobe += p.nprobe;
        sum_rerank_R += p.rerank_R;

        if (p.level == 0) {
            easy++;
        } else if (p.level == 1) {
            medium++;
        } else {
            hard++;
        }
    }

    void print() const {
        std::cout << "Adaptive IVF-PQ statistics" << std::endl;
        std::cout << "Total queries : " << total << std::endl;
        std::cout << "Easy queries  : " << easy << std::endl;
        std::cout << "Medium queries: " << medium << std::endl;
        std::cout << "Hard queries  : " << hard << std::endl;

        if (total > 0) {
            std::cout << "Avg nprobe   : "
                      << static_cast<double>(sum_nprobe) / total
                      << std::endl;

            std::cout << "Avg rerank_R : "
                      << static_cast<double>(sum_rerank_R) / total
                      << std::endl;
        }
    }
};

#endif
