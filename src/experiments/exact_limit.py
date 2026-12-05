# Phụ trách: Đỗ Thành Phúc (Thành viên 2).
# Ghi nguồn: tệp này được viết với sự hỗ trợ của công cụ AI Claude (Anthropic).
"""Đo kích thước lớn nhất Branch and Bound giải tối ưu được trong 10 phút.
Chạy: python -m src.experiments.exact_limit"""
from pathlib import Path

from src.algorithms.exact_solver import BranchAndBoundSolver
from src.data.generator import generate_problem
from src.experiments.exporter import write_csv
from src.experiments.runner import check

# (m, n): cùng mật độ 0.08 và seed 900 + n
SIZES = [(15, 30), (25, 50), (35, 70), (40, 80), (50, 100), (55, 110), (60, 120), (70, 140)]
LIMIT = 600.0


def main() -> None:
    rows = []
    for m, n in SIZES:
        problem = generate_problem(m, n, 0.08, 900 + n, f"exact_{n}")
        res = BranchAndBoundSolver(problem, time_limit=LIMIT).solve()
        check(problem, res)
        rows.append({"m": m, "n": n, "density": 0.08, "seed": 900 + n, "cost": res.best_cost,
                     "is_optimal": res.is_optimal, "nodes": res.nodes_visited,
                     "runtime_s": round(res.runtime_s, 3)})
        write_csv(Path("results/raw/exact_limit.csv"), rows)
        print(rows[-1], flush=True)
        if not res.is_optimal:
            break


if __name__ == "__main__":
    main()
