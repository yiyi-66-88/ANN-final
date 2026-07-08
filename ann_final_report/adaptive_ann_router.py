import csv
import argparse

CSV_FILE = "ann_arch_comparison.csv"
BASELINE_LATENCY_US = 16322.5

def load_results(csv_file):
    results = []

    with open(csv_file, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)

        for row in reader:
            row["recall"] = float(row["recall"])
            row["latency_us"] = float(row["latency_us"])
            row["qps"] = float(row["qps"])
            row["speedup_vs_serial"] = float(row["speedup_vs_serial"])
            results.append(row)

    return results


def hardware_match(item, hardware):
    if hardware is None or hardware.lower() == "any":
        return True

    text = (item["category"] + " " + item["arch"] + " " + item["method"]).lower()
    return hardware.lower() in text


def is_dominated(a, b):
    """
    判断方案 a 是否被方案 b 支配：
    b 的 recall 不低于 a，latency 不高于 a，并且至少一个指标严格更优。
    """
    better_or_equal_recall = b["recall"] >= a["recall"]
    better_or_equal_latency = b["latency_us"] <= a["latency_us"]

    strictly_better = (
        b["recall"] > a["recall"] or
        b["latency_us"] < a["latency_us"]
    )

    return better_or_equal_recall and better_or_equal_latency and strictly_better


def pareto_frontier(results):
    frontier = []

    for a in results:
        dominated = False

        for b in results:
            if a is b:
                continue

            if is_dominated(a, b):
                dominated = True
                break

        if not dominated:
            frontier.append(a)

    frontier.sort(key=lambda x: (x["latency_us"], -x["recall"]))
    return frontier


def select_best(results, min_recall, max_latency, hardware, mode):
    """
    mode:
    - latency: 在满足约束的方案中选择 latency 最低
    - qps: 在满足约束的方案中选择 qps 最高
    - balanced: 在满足约束的方案中选择综合得分最高
    """

    filtered = []

    for item in results:
        if item["recall"] < min_recall:
            continue

        if item["latency_us"] > max_latency:
            continue

        if not hardware_match(item, hardware):
            continue

        filtered.append(item)

    # 如果没有严格满足约束的方案，则启用退化策略
    if not filtered:
        fallback = []

        for item in results:
            if not hardware_match(item, hardware):
                continue
            fallback.append(item)

        if not fallback:
            return None, [], True

        for item in fallback:
            # 综合得分：精度越高越好，延迟越低越好
            # 这里延迟用串行 baseline 归一化，避免数值尺度差异过大
            item["score"] = 0.75 * item["recall"] - 0.25 * (item["latency_us"] / BASELINE_LATENCY_US)

        fallback.sort(key=lambda x: x["score"], reverse=True)
        return fallback[0], fallback, True

    if mode == "qps":
        filtered.sort(key=lambda x: x["qps"], reverse=True)
    elif mode == "balanced":
        for item in filtered:
            item["score"] = 0.75 * item["recall"] - 0.25 * (item["latency_us"] / BASELINE_LATENCY_US)
        filtered.sort(key=lambda x: x["score"], reverse=True)
    else:
        filtered.sort(key=lambda x: x["latency_us"])

    return filtered[0], filtered, False


def print_method(item):
    print(f"Method      : {item['method']}")
    print(f"Category    : {item['category']}")
    print(f"Architecture: {item['arch']}")
    print(f"Recall      : {item['recall']:.6f}")
    print(f"Latency     : {item['latency_us']:.6f} us/query")
    print(f"QPS         : {item['qps']:.2f}")
    print(f"Speedup     : {item['speedup_vs_serial']:.2f}x")
    print(f"Note        : {item['note']}")


def write_summary_md(results, frontier):
    with open("adaptive_router_summary.md", "w", encoding="utf-8") as f:
        f.write("# Adaptive ANN Router 实验结果\n\n")

        f.write("## 1. Pareto 前沿方案\n\n")
        f.write("| 方法 | 架构 | Recall | Latency(us/query) | QPS | 说明 |\n")
        f.write("|---|---|---:|---:|---:|---|\n")

        for item in frontier:
            f.write(
                f"| {item['method']} "
                f"| {item['arch']} "
                f"| {item['recall']:.6f} "
                f"| {item['latency_us']:.6f} "
                f"| {item['qps']:.2f} "
                f"| {item['note']} |\n"
            )

        f.write("\n## 2. 典型应用场景推荐\n\n")

        scenarios = [
            {
                "name": "高精度 GPU 批量检索",
                "min_recall": 0.9999,
                "max_latency": 10.0,
                "hardware": "CUDA",
                "mode": "latency"
            },
            {
                "name": "多核 CPU 低延迟近似检索",
                "min_recall": 0.95,
                "max_latency": 100.0,
                "hardware": "OpenMP",
                "mode": "latency"
            },
            {
                "name": "分布式高召回检索",
                "min_recall": 0.98,
                "max_latency": 200.0,
                "hardware": "MPI",
                "mode": "latency"
            },
            {
                "name": "硬件不限的最低延迟方案",
                "min_recall": 0.95,
                "max_latency": 200.0,
                "hardware": "any",
                "mode": "latency"
            }
        ]

        f.write("| 场景 | Recall 下限 | 延迟预算(us) | 硬件约束 | 推荐方案 | Recall | Latency(us) |\n")
        f.write("|---|---:|---:|---|---|---:|---:|\n")

        for s in scenarios:
            best, _, fallback = select_best(
                results,
                s["min_recall"],
                s["max_latency"],
                s["hardware"],
                s["mode"]
            )

            if best is None:
                continue

            suffix = "（退化选择）" if fallback else ""
            f.write(
                f"| {s['name']} "
                f"| {s['min_recall']:.4f} "
                f"| {s['max_latency']:.2f} "
                f"| {s['hardware']} "
                f"| {best['method']}{suffix} "
                f"| {best['recall']:.6f} "
                f"| {best['latency_us']:.6f} |\n"
            )


def main():
    parser = argparse.ArgumentParser(description="Adaptive ANN Router")
    parser.add_argument("--recall", type=float, default=0.95, help="minimum Recall requirement")
    parser.add_argument("--latency", type=float, default=200.0, help="maximum latency budget in us/query")
    parser.add_argument("--hardware", type=str, default="any", help="hardware filter: any, SIMD, OpenMP, Pthread, MPI, CUDA")
    parser.add_argument("--mode", type=str, default="latency", choices=["latency", "qps", "balanced"], help="selection mode")

    args = parser.parse_args()

    results = load_results(CSV_FILE)
    frontier = pareto_frontier(results)

    print("Adaptive ANN Router")
    print("=" * 60)
    print(f"Minimum Recall : {args.recall}")
    print(f"Latency Budget : {args.latency} us/query")
    print(f"Hardware Filter: {args.hardware}")
    print(f"Selection Mode : {args.mode}")
    print()

    best, candidates, fallback = select_best(
        results,
        args.recall,
        args.latency,
        args.hardware,
        args.mode
    )

    if best is None:
        print("No available method found.")
        return

    if fallback:
        print("No method strictly satisfies all constraints.")
        print("Fallback strategy is used.")
        print()

    print("Recommended Method")
    print("-" * 60)
    print_method(best)

    print()
    print("Pareto Frontier")
    print("-" * 60)

    for item in frontier:
        print(
            f"{item['method']:<28} "
            f"Recall={item['recall']:.6f}, "
            f"Latency={item['latency_us']:.6f} us, "
            f"QPS={item['qps']:.2f}"
        )

    write_summary_md(results, frontier)
    print()
    print("Generated: adaptive_router_summary.md")


if __name__ == "__main__":
    main()
