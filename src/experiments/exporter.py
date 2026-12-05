# Phụ trách: Đỗ Thành Phúc (Thành viên 2).
# Ghi nguồn: tệp này được viết với sự hỗ trợ của công cụ AI Claude (Anthropic).
"""Xuất CSV, file nghiệm và biểu đồ."""
import csv
import statistics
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


def write_solution(path: Path, cost: int, selected: List[int]) -> None:
    """Định dạng lời giải của đề: dòng 1 tổng chi phí, dòng 2 các vị trí được chọn (tăng dần, từ 1)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{cost}\n{' '.join(str(c + 1) for c in sorted(selected))}\n", encoding="utf-8")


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
    refs = {r["instance"]: float(r["reference"]) for r in summary}
    styles = {"SA": ("tab:orange", "-"), "TS": ("tab:green", "--"), "GA": ("tab:blue", "-.")}

    for inst, by_algo in curves.items():
        budget, ref = budgets[inst], refs[inst]
        xs = sorted({max(1, round(budget * i / 200)) for i in range(201)})
        plt.figure(figsize=(8, 5))
        for algo, by_seed in sorted(by_algo.items()):
            px, low, mid, high = [], [], [], []
            for x in xs:
                values = [_best_at(points, x) for points in by_seed.values()]
                if all(v is not None for v in values):
                    gaps = [(v - ref) / ref * 100 for v in values]
                    q1, q2, q3 = statistics.quantiles(gaps, n=4, method="inclusive")
                    px.append(x)
                    low.append(q1)
                    mid.append(q2)
                    high.append(q3)
            color, line = styles[algo]
            plt.plot(px, mid, line, color=color, label=f"{algo} (trung vị)")
            plt.fill_between(px, low, high, color=color, alpha=0.18)
        plt.xlabel("Số lần đánh giá nghiệm")
        plt.ylabel("Gap của nghiệm tốt nhất so với mốc (%)")
        runs_per = len(next(iter(by_algo.values())))
        plt.title(f"Hội tụ trên {inst} ({runs_per} lần chạy, dải 25%-75%)")
        plt.legend()
        plt.grid(alpha=0.3)
        path = fig_dir / f"convergence_{inst}.png"
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        saved.append(path)

    runs = read_csv(out / "raw" / "runs.csv")
    names = list(curves)
    columns = 3
    lines = (len(names) + columns - 1) // columns
    figure, axes = plt.subplots(lines, columns, figsize=(10, 2.3 * lines), squeeze=False)
    for index, ax in enumerate(axes.flat):
        if index >= len(names):
            ax.axis("off")
            continue
        data = [[int(r["cost"]) for r in runs if r["instance"] == names[index] and r["algorithm"] == a]
                for a in ("SA", "TS", "GA")]
        ax.boxplot(data)
        ax.set_xticks([1, 2, 3], ["SA", "TS", "GA"])
        ax.set_title(names[index], fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    figure.suptitle("Phân bố chi phí cuối cùng của các lần chạy")
    figure.tight_layout()
    path = fig_dir / "boxplot.png"
    figure.savefig(path, dpi=150)
    plt.close(figure)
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
