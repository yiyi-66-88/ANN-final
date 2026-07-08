| 类别 | 方法 | 架构 | Recall | 平均延迟(us/query) | QPS | 相对串行加速比 | 说明 |
|---|---|---|---:|---:|---:|---:|---|
| Serial Baseline | Flat Serial Baseline | Scalar CPU | 0.999950 | 16322.500000 | 61.27 | 1.00x | 纯标量Flat暴力检索，无并行优化 |
| SIMD | Flat-SIMD | ARM NEON SIMD | 0.999950 | 3886.860000 | 257.28 | 4.20x | 8路SIMD + FMA + 纯数组本地堆 |
| SIMD | SQ-SIMD | ARM NEON SIMD | 0.999950 | 2885.770000 | 346.53 | 5.66x | uint8量化 + 双路交织 + 懒加载 |
| SIMD | PQ-SIMD | ARM NEON SIMD | 0.952600 | 1497.740000 | 667.67 | 10.90x | 跨质心并行 + 8-bit LUT + 精排 |
| Multithreading | IVF-SIMD OpenMP | OpenMP Multi-core | 0.959802 | 98.160500 | 10187.40 | 166.28x | IVF粗排Query级 + 精排Query级并行 |
| Multithreading | IVF-SIMD Pthread | Pthread Multi-core | 0.959802 | 94.008500 | 10637.34 | 173.63x | Pthread实现IVF查询级并行 |
| Multithreading | IVF-PQ-SIMD OpenMP | OpenMP + SIMD | 0.963753 | 40.359000 | 24777.62 | 404.43x | OpenMP多核并发 + 循环展开x4 + 软件预取 |
| MPI | MPI IVF-PQ Baseline | MPI Distributed | 0.989501 | 225.639000 | 4431.86 | 72.34x | 4进程数据分片 + 全局Top-k合并 |
| MPI Hybrid | MPI + OpenMP Task IVF-PQ | MPI + OpenMP | 0.989501 | 130.439000 | 7666.42 | 125.14x | 4进程 + 每Rank 8线程 + OpenMP Task动态调度 |
| MPI Hybrid | MPI + Pthread IVF-PQ | MPI + Pthread | 0.989501 | 135.425000 | 7384.16 | 120.53x | 4进程 + 每Rank 8线程 + Pthread线程池 |
| CUDA | GPU GEMM + GPU Top-k | CUDA GPU | 1.000000 | 3.306140 | 302467.53 | 4937.03x | batch_size=1024, local_p=3 |
| CUDA | GPU IVF Top2 Grouping | CUDA GPU | 0.952900 | 69.884500 | 14309.32 | 233.56x | nlist=128, nprobe=10, Top2 Query Grouping |
| CUDA | GPU IVF-PQ + Rerank | CUDA GPU | 0.951370 | 418.401000 | 2390.05 | 39.01x | Residual PQ + ADC + Exact Rerank, R=50 |
