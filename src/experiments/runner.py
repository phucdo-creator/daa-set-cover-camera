"""Chạy thực nghiệm chính và phân tích độ nhạy tham số."""
import platform
import statistics
from pathlib import Path
from typing import Dict, List

from src.algorithms.exact_solver import BranchAndBoundSolver
from src.algorithms.genetic_algorithm import GeneticAlgorithmSolver
from src.algorithms.greedy import ChvatalGreedySolver
from src.algorithms.local_search import LocalSearchSolver
from src.algorithms.simulated_annealing import SimulatedAnnealingSolver
from src.algorithms.tabu_search import TabuSearchSolver
from src.data.generator import generate_all
from src.data.reader import ORLibraryReader
from src.experiments.exporter import write_csv, write_solution
from src.experiments.metrics import gap_percent, summarize
from src.models.problem import Problem
from src.utils import config
from src.validation.validator import SolutionValidator

METAHEURISTICS = ("SA", "TS", "GA")


def run_metaheuristic(algorithm: str, problem: Problem, seed: int, budget: int, **overrides):
    """Giao diện chung: trả về (kết quả của solver, danh sách (số lần đánh giá, best))."""
    if algorithm == "SA":
        params = {**config.SA_PARAMS, "max_evaluations": budget, **overrides}
        res = SimulatedAnnealingSolver(problem, seed=seed, **params).solve()
        return res, res.trace
    if algorithm == "TS":
        params = {**config.TS_PARAMS, "max_evaluations": budget,
                  "max_iter": 10**9, "max_no_improve": 0, **overrides}
        res = TabuSearchSolver(problem, seed=seed, **params).solve()
        return res, res.trace
    if algorithm == "GA":
        params = {**config.GA_PARAMS, "max_evaluations": budget, **overrides}
        res = GeneticAlgorithmSolver(problem, seed=seed, **params).solve()
        return res, list(zip(res.eval_history, res.history))
    raise ValueError(f"Thuật toán không hỗ trợ: {algorithm}")


def check(problem: Problem, res) -> None:
    """Mọi nghiệm đều phải qua Validator độc lập, sai thì dừng ngay."""
    val = SolutionValidator.validate(problem, res.selected)
    if not val.is_valid or val.total_cost != res.best_cost:
        raise RuntimeError(f"Nghiệm không hợp lệ trên {problem.name}: {val.reasons}, "
                           f"báo cáo {res.best_cost}, thực tế {val.total_cost}")


def load_instances(quick: bool) -> List[tuple]:
    data_dir = Path("data/tusinh")
    if not all((data_dir / f"{s[0]}.txt").exists() for s in config.INSTANCE_SPECS):
        generate_all(str(data_dir))
    items = [(s[0], data_dir / f"{s[0]}.txt", s[5]) for s in config.INSTANCE_SPECS]
    # File OR-Library chép thêm vào data/chuan cũng được chạy
    for path in sorted(Path("data/chuan").glob("*.txt")):
        items.append((path.stem, path, "large"))
    if quick:
        items = [i for i in items if i[0] in ("small_1", "medium_1", "large_1")]
    return [(name, ORLibraryReader.read(str(path)), level) for name, path, level in items]


def run_experiment(quick: bool = False, out_dir: str = None) -> str:
    out = Path(out_dir or ("results/quick" if quick else "results"))
    seeds = config.SEEDS[:2] if quick else config.SEEDS
    runs, traces, refs, exact_rows, baselines = [], [], {}, [], []

    for name, problem, level in load_instances(quick):
        budget = 2000 if quick else config.BUDGETS[level]
        print(f"\n== {name} (m={problem.m}, n={problem.n}, ngân sách={budget})", flush=True)

        optimum = None
        limit = config.EXACT_TIME_LIMIT[level]
        if limit is not None:
            exact = BranchAndBoundSolver(problem, time_limit=5.0 if quick else limit).solve()
            check(problem, exact)
            optimum = exact.best_cost if exact.is_optimal else None
            exact_rows.append({"instance": name, "cost": exact.best_cost, "is_optimal": exact.is_optimal,
                               "nodes": exact.nodes_visited, "runtime_s": round(exact.runtime_s, 4)})
            print(f"  Exact : {exact.best_cost} ({'tối ưu' if exact.is_optimal else 'hết giờ'})", flush=True)

        greedy = ChvatalGreedySolver(problem).solve()
        check(problem, greedy)
        runs.append({"instance": name, "level": level, "algorithm": "Greedy", "seed": "",
                     "budget": "", "cost": greedy.best_cost, "runtime_s": greedy.runtime_s,
                     "selected": " ".join(str(c + 1) for c in greedy.selected)})

        for strategy in ("first", "best"):
            for nb in ("swap", "remove_repair", "both"):
                ls = LocalSearchSolver(problem, strategy=strategy, neighborhood=nb).solve()
                check(problem, ls)
                baselines.append({"instance": name, "strategy": strategy, "neighborhood": nb,
                                  "initial_cost": ls.initial_cost, "cost": ls.best_cost,
                                  "improvements": ls.improvements, "runtime_s": round(ls.runtime_s, 5)})

        for algorithm in METAHEURISTICS:
            best_run = None
            for seed in seeds:
                res, trace = run_metaheuristic(algorithm, problem, seed, budget)
                check(problem, res)
                runs.append({"instance": name, "level": level, "algorithm": algorithm, "seed": seed,
                             "budget": budget, "cost": res.best_cost, "runtime_s": res.runtime_s,
                             "selected": " ".join(str(c + 1) for c in res.selected)})
                previous = None
                for i, (evaluation, cost) in enumerate(trace):
                    if cost != previous or i == len(trace) - 1:
                        traces.append({"instance": name, "algorithm": algorithm, "seed": seed,
                                       "budget": budget, "evaluations": evaluation, "cost": cost})
                        previous = cost
                if best_run is None or res.best_cost < best_run[1].best_cost:
                    best_run = (seed, res)
            costs = [r["cost"] for r in runs if r["instance"] == name and r["algorithm"] == algorithm]
            print(f"  {algorithm:6s}: best={min(costs)} avg={statistics.mean(costs):.1f}", flush=True)
            write_solution(out / "solutions" / f"{name}_{algorithm}.txt", name, algorithm,
                           best_run[0], best_run[1].best_cost, best_run[1].selected)

        # Mốc tính Gap: nghiệm tối ưu nếu chứng minh được, nếu không là nghiệm tốt nhất đã biết
        known = min(r["cost"] for r in runs if r["instance"] == name)
        known = min([known] + [b["cost"] for b in baselines if b["instance"] == name]
                    + [e["cost"] for e in exact_rows if e["instance"] == name])
        refs[name] = {"reference": optimum if optimum is not None else known,
                      "reference_type": "optimal" if optimum is not None else "best_known"}

        # Ghi sau mỗi instance để không mất kết quả nếu bị ngắt giữa chừng
        raw = out / "raw"
        done = [r for r in runs if r["instance"] in refs]
        write_csv(raw / "runs.csv", done)
        write_csv(raw / "summary.csv", summarize(done, refs))
        write_csv(raw / "trace.csv", traces)
        write_csv(raw / "exact.csv", exact_rows)
        write_csv(raw / "local_search.csv", baselines)

    (out / "raw" / "environment.txt").write_text(
        f"python: {platform.python_version()}\nos: {platform.platform()}\ncpu: {platform.processor()}\n"
        f"seeds: {seeds}\nbudgets: {config.BUDGETS if not quick else 2000}\n"
        f"SA: {config.SA_PARAMS}\nTS: {config.TS_PARAMS}\nGA: {config.GA_PARAMS}\n", encoding="utf-8")
    return str(out)


def run_sensitivity(algorithms=METAHEURISTICS, quick: bool = False) -> str:
    out = Path("results/quick" if quick else "results") / "raw"
    seeds = config.SEEDS[:2] if quick else config.SEEDS
    wanted = config.SENSITIVITY_INSTANCES[:1] if quick else config.SENSITIVITY_INSTANCES
    problems = [(n, p) for n, p, _ in load_instances(False) if n in wanted]

    for algorithm in algorithms:
        rows = []
        for name, problem in problems:
            for parameter, values in config.SENSITIVITY_GRID[algorithm].items():
                for value in values:
                    budget = 2000 if quick else config.SENSITIVITY_BUDGET
                    overrides = {parameter: value}
                    if parameter == "max_evaluations":
                        budget = value // 10 if quick else value
                        overrides = {}
                    costs, times = [], []
                    for seed in seeds:
                        res, _ = run_metaheuristic(algorithm, problem, seed, budget, **overrides)
                        check(problem, res)
                        costs.append(res.best_cost)
                        times.append(res.runtime_s)
                    rows.append({"algorithm": algorithm, "instance": name, "parameter": parameter,
                                 "value": value, "budget": budget, "runs": len(costs),
                                 "best": min(costs), "average": round(statistics.mean(costs), 3),
                                 "stddev": round(statistics.stdev(costs), 3),
                                 "avg_runtime_s": round(statistics.mean(times), 4)})
                    print(f"{algorithm} {name} {parameter}={value}: "
                          f"best={min(costs)} avg={rows[-1]['average']}", flush=True)
                    write_csv(out / f"sensitivity_{algorithm}.csv", rows)

        best_known = {n: min(r["best"] for r in rows if r["instance"] == n) for n, _ in problems}
        for r in rows:
            r["gap_avg_pct"] = round(gap_percent(r["average"], best_known[r["instance"]]), 3)
        write_csv(out / f"sensitivity_{algorithm}.csv", rows)
    return str(out)
