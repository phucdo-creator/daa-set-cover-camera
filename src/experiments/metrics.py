# Phụ trách: Đỗ Thành Phúc (Thành viên 2).
# Ghi nguồn: tệp này được viết với sự hỗ trợ của công cụ AI Claude (Anthropic).
"""Tính các chỉ số đánh giá từ kết quả nhiều lần chạy."""
import statistics
from typing import Dict, List


def gap_percent(value: float, reference: float) -> float:
    return (value - reference) / reference * 100.0


def summarize(runs: List[Dict], references: Dict[str, Dict]) -> List[Dict]:
    """Gom các lần chạy theo (instance, thuật toán) và tính Best, Average, StdDev, Gap, Runtime."""
    groups: Dict[tuple, List[Dict]] = {}
    for run in runs:
        groups.setdefault((run["instance"], run["algorithm"]), []).append(run)

    rows = []
    for (instance, algorithm), items in groups.items():
        costs = [r["cost"] for r in items]
        ref = references[instance]
        rows.append({
            "instance": instance,
            "algorithm": algorithm,
            "runs": len(items),
            "best": min(costs),
            "average": round(statistics.mean(costs), 3),
            "stddev": round(statistics.stdev(costs), 3) if len(costs) > 1 else 0.0,
            "worst": max(costs),
            "reference": ref["reference"],
            "reference_type": ref["reference_type"],
            "gap_best_pct": round(gap_percent(min(costs), ref["reference"]), 3),
            "gap_avg_pct": round(gap_percent(statistics.mean(costs), ref["reference"]), 3),
            "hit_reference": sum(c <= ref["reference"] for c in costs),
            "avg_runtime_s": round(statistics.mean(r["runtime_s"] for r in items), 4),
        })
    return rows
