# Adaptive ANN Router 实验结果

## 1. Pareto 前沿方案

| 方法 | 架构 | Recall | Latency(us/query) | QPS | 说明 |
|---|---|---:|---:|---:|---|
| GPU GEMM + GPU Top-k | CUDA GPU | 1.000000 | 3.306140 | 302467.53 | batch_size=1024, local_p=3 |

## 2. 典型应用场景推荐

| 场景 | Recall 下限 | 延迟预算(us) | 硬件约束 | 推荐方案 | Recall | Latency(us) |
|---|---:|---:|---|---|---:|---:|
| 高精度 GPU 批量检索 | 0.9999 | 10.00 | CUDA | GPU GEMM + GPU Top-k | 1.000000 | 3.306140 |
| 多核 CPU 低延迟近似检索 | 0.9500 | 100.00 | OpenMP | IVF-PQ-SIMD OpenMP | 0.963753 | 40.359000 |
| 分布式高召回检索 | 0.9800 | 200.00 | MPI | MPI + OpenMP Task IVF-PQ | 0.989501 | 130.439000 |
| 硬件不限的最低延迟方案 | 0.9500 | 200.00 | any | GPU GEMM + GPU Top-k | 1.000000 | 3.306140 |
