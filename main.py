"""Điểm chạy chung của đồ án. Xem hướng dẫn: python main.py --help"""
import argparse
import sys

from src.algorithms.exact_solver import BranchAndBoundSolver
from src.algorithms.greedy import ChvatalGreedySolver
from src.algorithms.local_search import LocalSearchSolver
from src.data.generator import generate_all
from src.data.reader import ORLibraryReader
from src.experiments.exporter import plot_results
from src.experiments.runner import METAHEURISTICS, check, run_experiment, run_metaheuristic, run_sensitivity
from src.validation.validator import SolutionValidator

ALGORITHMS = ["greedy", "ls", "exact", "sa", "ts", "ga"]


def solve(args) -> None:
    problem = ORLibraryReader.read(args.file)
    print(problem.summary())
    chosen = ALGORITHMS if args.algo == "all" else [args.algo]
    for name in chosen:
        if name == "greedy":
            res = ChvatalGreedySolver(problem).solve()
        elif name == "ls":
            res = LocalSearchSolver(problem).solve()
        elif name == "exact":
            res = BranchAndBoundSolver(problem, time_limit=args.time_limit).solve()
        else:
            res, _ = run_metaheuristic(name.upper(), problem, args.seed, args.budget)
        check(problem, res)
        note = ""
        if name == "exact":
            note = " (tối ưu)" if res.is_optimal else " (hết giờ, chưa chứng minh tối ưu)"
        print(f"\n--- {name.upper()}{note} | thời gian {res.runtime_s * 1000:.1f} ms ---")
        SolutionValidator.validate(problem, res.selected).print_report(problem.m)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Weighted Set Cover - đặt camera giao thông")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("solve", help="giải một instance (demo)")
    p.add_argument("file", nargs="?", default="data/vidu/vidu.txt")
    p.add_argument("--algo", choices=ALGORITHMS + ["all"], default="all")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--budget", type=int, default=5000)
    p.add_argument("--time-limit", type=float, default=30.0)

    sub.add_parser("generate", help="sinh bộ dữ liệu vào data/tusinh")

    p = sub.add_parser("experiment", help="chạy thực nghiệm chính và vẽ biểu đồ")
    p.add_argument("--quick", action="store_true", help="chạy thử nhanh")

    p = sub.add_parser("sensitivity", help="phân tích độ nhạy tham số")
    p.add_argument("--algo", choices=["sa", "ts", "ga", "all"], default="ga")
    p.add_argument("--quick", action="store_true")

    p = sub.add_parser("plot", help="vẽ lại biểu đồ từ CSV")
    p.add_argument("--dir", default="results")

    args = parser.parse_args()
    if args.command == "solve":
        solve(args)
    elif args.command == "generate":
        for path in generate_all():
            print("Đã tạo", path)
    elif args.command == "experiment":
        out = run_experiment(quick=args.quick)
        print("\nĐã lưu CSV tại", out)
        for path in plot_results(out):
            print("Biểu đồ:", path)
    elif args.command == "sensitivity":
        algos = METAHEURISTICS if args.algo == "all" else (args.algo.upper(),)
        print("Đã lưu tại", run_sensitivity(algos, quick=args.quick))
    elif args.command == "plot":
        for path in plot_results(args.dir):
            print("Biểu đồ:", path)


if __name__ == "__main__":
    main()
