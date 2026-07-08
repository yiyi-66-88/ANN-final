from pathlib import Path
import re

hpath = Path("IVF_PQ_MPI_TASK_ADAPTIVE.h")
mpath = Path("main_mpi_task_adaptive.cc")

h = hpath.read_text()
m = mpath.read_text()

# 1. 添加头文件
if "#include <atomic>" not in h:
    h = h.replace("#include <omp.h>", "#include <omp.h>\n#include <atomic>\n#include <iostream>")

# 2. 添加自适应统计变量和打印函数
marker = "static bool g_ivf_pq_g_init = false;\n"

stats_code = r'''
// Query-Adaptive IVF-PQ statistics.
// nprobe == 0 means adaptive mode is enabled.
static std::atomic<size_t> g_adaptive_total_task{0};
static std::atomic<size_t> g_adaptive_easy_task{0};
static std::atomic<size_t> g_adaptive_medium_task{0};
static std::atomic<size_t> g_adaptive_hard_task{0};
static std::atomic<size_t> g_adaptive_sum_nprobe_task{0};
static std::atomic<size_t> g_adaptive_sum_rerank_task{0};

inline void reset_adaptive_ivf_pq_task_stats() {
    g_adaptive_total_task.store(0);
    g_adaptive_easy_task.store(0);
    g_adaptive_medium_task.store(0);
    g_adaptive_hard_task.store(0);
    g_adaptive_sum_nprobe_task.store(0);
    g_adaptive_sum_rerank_task.store(0);
}

inline void print_adaptive_ivf_pq_task_stats() {
    size_t total = g_adaptive_total_task.load();
    size_t easy = g_adaptive_easy_task.load();
    size_t medium = g_adaptive_medium_task.load();
    size_t hard = g_adaptive_hard_task.load();
    size_t sum_nprobe = g_adaptive_sum_nprobe_task.load();
    size_t sum_rerank = g_adaptive_sum_rerank_task.load();

    std::cout << "Adaptive IVF-PQ statistics" << std::endl;
    std::cout << "Total queries : " << total << std::endl;
    std::cout << "Easy queries  : " << easy << std::endl;
    std::cout << "Medium queries: " << medium << std::endl;
    std::cout << "Hard queries  : " << hard << std::endl;

    if (total > 0) {
        std::cout << "Avg nprobe   : "
                  << static_cast<double>(sum_nprobe) / total
                  << std::endl;
        std::cout << "Avg rerank_k : "
                  << static_cast<double>(sum_rerank) / total
                  << std::endl;
    }
}

'''

if "g_adaptive_total_task" not in h:
    if marker not in h:
        raise RuntimeError("没有找到 g_ivf_pq_g_init 位置，无法插入统计代码")
    h = h.replace(marker, marker + stats_code)

# 3. 把固定 actual_nprobe 改成 Query-Adaptive 动态选择
old_line = "    size_t actual_nprobe = (nprobe < nlist) ? nprobe : nlist;"

adaptive_block = r'''    size_t selected_nprobe = nprobe;
    size_t selected_rerank = 400;

    // Query-Adaptive IVF-PQ:
    // If nprobe == 0, select nprobe and rerank_k according to query difficulty.
    if (nprobe == 0) {
        std::nth_element(
            coarse_res.begin(),
            coarse_res.begin() + 1,
            coarse_res.end()
        );

        float d1 = coarse_res[0].dist;
        float d2 = coarse_res[1].dist;

        if (d2 < d1) {
            std::swap(d1, d2);
        }

        float gap_ratio = (d2 - d1) / (std::fabs(d1) + 1e-6f);

        if (gap_ratio >= 0.25f) {
            // easy query: nearest centroid is much closer
            selected_nprobe = 32;
            selected_rerank = 300;
            g_adaptive_easy_task.fetch_add(1, std::memory_order_relaxed);
        } else if (gap_ratio >= 0.10f) {
            // medium query: use original balanced setting
            selected_nprobe = 64;
            selected_rerank = 400;
            g_adaptive_medium_task.fetch_add(1, std::memory_order_relaxed);
        } else {
            // hard query: near cluster boundary, search more clusters
            selected_nprobe = 96;
            selected_rerank = 600;
            g_adaptive_hard_task.fetch_add(1, std::memory_order_relaxed);
        }

        g_adaptive_total_task.fetch_add(1, std::memory_order_relaxed);
        g_adaptive_sum_nprobe_task.fetch_add(selected_nprobe, std::memory_order_relaxed);
        g_adaptive_sum_rerank_task.fetch_add(selected_rerank, std::memory_order_relaxed);
    }

    size_t actual_nprobe = (selected_nprobe < nlist) ? selected_nprobe : nlist;'''

if old_line not in h:
    raise RuntimeError("没有找到 actual_nprobe 原始代码行，无法修改")
h = h.replace(old_line, adaptive_block, 1)

# 4. rerank_k 由固定 400 改成 selected_rerank
old_rerank = "    size_t rerank_k = std::max<size_t>(400, k);"
new_rerank = "    size_t rerank_k = std::max<size_t>(selected_rerank, k);"

if old_rerank not in h:
    raise RuntimeError("没有找到 rerank_k 原始代码行，无法修改")
h = h.replace(old_rerank, new_rerank, 1)

# 5. main 文件改 include
m = m.replace('#include "IVF_PQ_MPI_TASK.h"', '#include "IVF_PQ_MPI_TASK_ADAPTIVE.h"')

# 6. nprobe=0 表示启用自适应模式
m = re.sub(
    r"size_t\s+nprobe\s*=\s*64\s*;",
    "size_t nprobe = 0; // 0 enables Query-Adaptive IVF-PQ",
    m,
    count=1
)

# 7. 初始化后清空统计
init_line = "    init_ivf_pq_global_task(my_local_base, my_base_number, vecdim);\n"
if "reset_adaptive_ivf_pq_task_stats();" not in m:
    if init_line not in m:
        raise RuntimeError("没有找到 init_ivf_pq_global_task 调用位置")
    m = m.replace(init_line, init_line + "    reset_adaptive_ivf_pq_task_stats();\n", 1)

# 8. 计算结束后打印统计
comp_line = "    double compute_time = t_comp_end - t_comp_start;\n"

print_code = r'''    if (rank == 0) {
        std::cout << "\n[Query-Adaptive IVF-PQ statistics on rank 0]" << std::endl;
        print_adaptive_ivf_pq_task_stats();
    }

'''

if "print_adaptive_ivf_pq_task_stats();" not in m:
    if comp_line not in m:
        raise RuntimeError("没有找到 compute_time 位置")
    m = m.replace(comp_line, comp_line + print_code, 1)

hpath.write_text(h)
mpath.write_text(m)

print("Adaptive patch applied successfully.")
