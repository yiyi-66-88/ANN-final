import csv

# ANN 跨架构综合并行实验结果汇总
# 说明：
# 1. latency_us 统一换算为 us/query
# 2. speedup_vs_serial 以串行 Flat Baseline = 16322.5 us 为参考
# 3. 不同架构平台不同，因此 speedup 主要用于报告中的趋势分析，不作为绝对公平硬件对比

results = [
    {
        "category": "Serial Baseline",
        "method": "Flat Serial Baseline",
        "arch": "Scalar CPU",
        "recall": 0.99995,
        "latency_us": 16322.5,
        "source": "SIMD报告正文5.2表1",
        "note": "纯标量Flat暴力检索，无并行优化"
    },
    {
        "category": "SIMD",
        "method": "Flat-SIMD",
        "arch": "ARM NEON SIMD",
        "recall": 0.99995,
        "latency_us": 3886.86,
        "source": "SIMD报告正文5.2表1",
        "note": "8路SIMD + FMA + 纯数组本地堆"
    },
    {
        "category": "SIMD",
        "method": "SQ-SIMD",
        "arch": "ARM NEON SIMD",
        "recall": 0.99995,
        "latency_us": 2885.77,
        "source": "SIMD报告正文5.2表1",
        "note": "uint8量化 + 双路交织 + 懒加载"
    },
    {
        "category": "SIMD",
        "method": "PQ-SIMD",
        "arch": "ARM NEON SIMD",
        "recall": 0.95260,
        "latency_us": 1497.74,
        "source": "SIMD报告正文5.2表1",
        "note": "跨质心并行 + 8-bit LUT + 精排"
    },
    {
        "category": "Multithreading",
        "method": "IVF-SIMD OpenMP",
        "arch": "OpenMP Multi-core",
        "recall": 0.959802,
        "latency_us": 98.1605,
        "source": "多线程报告正文4.2.1",
        "note": "IVF粗排Query级 + 精排Query级并行"
    },
    {
        "category": "Multithreading",
        "method": "IVF-SIMD Pthread",
        "arch": "Pthread Multi-core",
        "recall": 0.959802,
        "latency_us": 94.0085,
        "source": "多线程报告正文4.2.1",
        "note": "Pthread实现IVF查询级并行"
    },
    {
        "category": "Multithreading",
        "method": "IVF-PQ-SIMD OpenMP",
        "arch": "OpenMP + SIMD",
        "recall": 0.963753,
        "latency_us": 40.359,
        "source": "多线程报告正文5.3.1",
        "note": "OpenMP多核并发 + 循环展开x4 + 软件预取"
    },
    {
        "category": "MPI",
        "method": "MPI IVF-PQ Baseline",
        "arch": "MPI Distributed",
        "recall": 0.989501,
        "latency_us": 225.639,
        "source": "MPI报告正文3.4",
        "note": "4进程数据分片 + 全局Top-k合并"
    },
    {
        "category": "MPI Hybrid",
        "method": "MPI + OpenMP Task IVF-PQ",
        "arch": "MPI + OpenMP",
        "recall": 0.989501,
        "latency_us": 130.439,
        "source": "MPI报告正文4.2",
        "note": "4进程 + 每Rank 8线程 + OpenMP Task动态调度"
    },
    {
        "category": "MPI Hybrid",
        "method": "MPI + Pthread IVF-PQ",
        "arch": "MPI + Pthread",
        "recall": 0.989501,
        "latency_us": 135.425,
        "source": "MPI报告正文4.3",
        "note": "4进程 + 每Rank 8线程 + Pthread线程池"
    },
    {
        "category": "CUDA",
        "method": "GPU GEMM + GPU Top-k",
        "arch": "CUDA GPU",
        "recall": 1.00000,
        "latency_us": 3.30614,
        "source": "GPU报告正文3.4",
        "note": "batch_size=1024, local_p=3"
    },
    {
        "category": "CUDA",
        "method": "GPU IVF Top2 Grouping",
        "arch": "CUDA GPU",
        "recall": 0.95290,
        "latency_us": 69.8845,
        "source": "GPU报告正文4.4",
        "note": "nlist=128, nprobe=10, Top2 Query Grouping"
    },
    {
        "category": "CUDA",
        "method": "GPU IVF-PQ + Rerank",
        "arch": "CUDA GPU",
        "recall": 0.95137,
        "latency_us": 418.401,
        "source": "GPU报告正文5.4",
        "note": "Residual PQ + ADC + Exact Rerank, R=50"
    }
]

baseline_latency = 16322.5

for item in results:
    item["qps"] = 1_000_000.0 / item["latency_us"]
    item["speedup_vs_serial"] = baseline_latency / item["latency_us"]

csv_name = "ann_arch_comparison.csv"
md_name = "ann_arch_comparison.md"

with open(csv_name, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "category",
            "method",
            "arch",
            "recall",
            "latency_us",
            "qps",
            "speedup_vs_serial",
            "source",
            "note"
        ]
    )
    writer.writeheader()
    writer.writerows(results)

with open(md_name, "w", encoding="utf-8") as f:
    f.write("| 类别 | 方法 | 架构 | Recall | 平均延迟(us/query) | QPS | 相对串行加速比 | 说明 |\n")
    f.write("|---|---|---|---:|---:|---:|---:|---|\n")
    for item in results:
        f.write(
            f"| {item['category']} "
            f"| {item['method']} "
            f"| {item['arch']} "
            f"| {item['recall']:.6f} "
            f"| {item['latency_us']:.6f} "
            f"| {item['qps']:.2f} "
            f"| {item['speedup_vs_serial']:.2f}x "
            f"| {item['note']} |\n"
        )

print(f"Generated: {csv_name}")
print(f"Generated: {md_name}")
print()

print("{:<28} {:<20} {:>10} {:>16} {:>12}".format(
    "Method", "Architecture", "Recall", "Latency(us)", "Speedup"
))
print("-" * 92)

for item in results:
    print("{:<28} {:<20} {:>10.6f} {:>16.6f} {:>11.2f}x".format(
        item["method"],
        item["arch"],
        item["recall"],
        item["latency_us"],
        item["speedup_vs_serial"]
    ))
