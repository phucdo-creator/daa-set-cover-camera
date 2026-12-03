"""Xuất CSV, file nghiệm và biểu đồ."""
import csv
from pathlib import Path
from typing import Dict, List


def write_csv(path: Path, rows: List[Dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig để Excel mở đúng tiếng Việt
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> List[Dict]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_solution(path: Path, instance: str, algorithm: str, seed, cost: int, selected: List[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"instance: {instance}\nalgorithm: {algorithm}\nseed: {seed}\ncost: {cost}\n"
        f"cameras (1-based): {' '.join(str(c + 1) for c in selected)}\n",
        encoding="utf-8",
    )


def _best_at(points: List[tuple], x: int):
    best = None
    for evaluation, cost in points:
        if evaluation > x:
            break
        best = cost
    return best


def plot_results(out_dir: str = "results") -> List[Path]:
    """Vẽ convergence curve (trung bình các seed), biểu đồ Gap và Runtime từ file CSV."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out_dir)
    summary = read_csv(out / "raw" / "summary.csv")
    trace = read_csv(out / "raw" / "trace.csv")
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved = []

    curves: Dict[str, Dict[str, Dict[str, List[tuple]]]] = {}
    budgets: Dict[str, int] = {}
    for row in trace:
        inst, algo, seed = row["instance"], row["algorithm"], row["seed"]
        curves.setdefault(inst, {}).setdefault(algo, {}).setdefault(seed, []).append(
            (int(row["evaluations"]), int(row["cost"]))
        )
        budgets[inst] = int(row["budget"])

    for inst, by_algo in curves.items():
        budget = budgets[inst]
        xs = sorted({max(1, round(budget * i / 200)) for i in range(201)})
        plt.figure(figsize=(8, 5))
        for algo, by_seed in sorted(by_algo.items()):
            px, py = [], []
            for x in xs:
                values = [_best_at(points, x) for points in by_seed.values()]
                if all(v is not None for v in values):
                    px.append(x)
                    py.append(sum(values) / len(values))
            plt.step(px, py, where="post", label=algo)
        plt.xlabel("Số nghiệm được đánh giá")
        plt.ylabel("Chi phí tốt nhất (trung bình các seed)")
        plt.title(f"Đường hội tụ - {inst}")
        plt.legend()
        plt.grid(alpha=0.3)
        path = fig_dir / f"convergence_{inst}.png"
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        saved.append(path)

    instances = list(dict.fromkeys(r["instance"] for r in summary))
    for column, label, filename, log in [
        ("gap_avg_pct", "Gap trung bình (%)", "gap_average.png", False),
        ("avg_runtime_s", "Thời gian trung bình (giây, thang log)", "runtime.png", True),
    ]:
        algos = ["Greedy", "SA", "TS", "GA"]
        width = 0.8 / len(algos)
        plt.figure(figsize=(12, 5))
        for i, algo in enumerate(algos):
            values = {r["instance"]: float(r[column]) for r in summary if r["algorithm"] == algo}
            plt.bar([k + i * width for k in range(len(instances))],
                    [values.get(name, 0) for name in instances], width, label=algo)
        plt.xticks([k + 1.5 * width for k in range(len(instances))], instances, rotation=45, ha="right")
        plt.ylabel(label)
        if log:
            plt.yscale("log")
        plt.legend()
        plt.grid(axis="y", alpha=0.3)
        path = fig_dir / filename
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        saved.append(path)
    return saved
