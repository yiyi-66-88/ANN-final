#include <iostream>
#include <iomanip>
#include <cmath>
#include <algorithm>
#include <vector>

struct AdaptiveIVFPQParam {
    int nprobe;
    int rerank_R;
    int level;              // 0 easy, 1 medium, 2 hard
    float gap_ratio;
    const char* level_name;
};

AdaptiveIVFPQParam choose_adaptive_ivf_pq_param(
    float d1,
    float d2,
    float easy_threshold = 0.25f,
    float medium_threshold = 0.10f
) {
    const float eps = 1e-6f;
    float gap_ratio = (d2 - d1) / (std::fabs(d1) + eps);

    AdaptiveIVFPQParam param;

    if (gap_ratio >= easy_threshold) {
        param.nprobe = 8;
        param.rerank_R = 50;
        param.level = 0;
        param.level_name = "easy";
    } else if (gap_ratio >= medium_threshold) {
        param.nprobe = 10;
        param.rerank_R = 50;
        param.level = 1;
        param.level_name = "medium";
    } else {
        param.nprobe = 16;
        param.rerank_R = 100;
        param.level = 2;
        param.level_name = "hard";
    }

    param.gap_ratio = gap_ratio;
    return param;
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

        if (p.level == 0) easy++;
        else if (p.level == 1) medium++;
        else hard++;
    }

    void print() const {
        std::cout << "\nAdaptive IVF-PQ statistics" << std::endl;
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

int main() {
    std::cout << "Query-Adaptive IVF-PQ parameter selector test" << std::endl;
    std::cout << "================================================" << std::endl;

    AdaptiveIVFPQStats stats;

    struct Case {
        const char* name;
        float d1;
        float d2;
    };

    Case cases[] = {
        {"easy query",   1.0f, 1.45f},
        {"medium query", 1.0f, 1.16f},
        {"hard query",   1.0f, 1.04f},
        {"easy query",   2.0f, 2.80f},
        {"medium query", 2.0f, 2.25f},
        {"hard query",   2.0f, 2.08f}
    };

    std::cout << std::fixed << std::setprecision(6);

    for (const auto& c : cases) {
        AdaptiveIVFPQParam p =
            choose_adaptive_ivf_pq_param(c.d1, c.d2);

        stats.add(p);

        std::cout << c.name
                  << " | d1=" << c.d1
                  << ", d2=" << c.d2
                  << ", gap_ratio=" << p.gap_ratio
                  << ", level=" << p.level_name
                  << ", nprobe=" << p.nprobe
                  << ", rerank_R=" << p.rerank_R
                  << std::endl;
    }

    stats.print();

    return 0;
}
