# Phụ trách: Đỗ Thành Phúc (Thành viên 2).
# Ghi nguồn: tệp này được viết với sự hỗ trợ của công cụ AI Claude (Anthropic).
"""Chạy thực nghiệm chính và phân tích độ nhạy tham số."""
import csv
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


def _solve(solver, on_improve):
    solver.on_improve = on_improve
    return solver.solve()


def run_metaheuristic(algorithm: str, problem: Problem, seed: int, budget: int, on_improve=None, **overrides):
    """Giao diện chung: trả về (kết quả của solver, danh sách (số lần đánh giá, best))."""
    if algorithm == "SA":
        params = {**config.SA_PARAMS, "max_evaluations": budget, **overrides}
        res = _solve(SimulatedAnnealingSolver(problem, seed=seed, **params), on_improve)
        return res, res.trace
    if algorithm == "TS":
        params = {**config.TS_PARAMS, "max_evaluations": budget,
                  "max_iter": 10**9, "max_no_improve": 0, **overrides}
        res = _solve(TabuSearchSolver(problem, seed=seed, **params), on_improve)
        return res, res.trace
    if algorithm == "GA":
        params = {**config.GA_PARAMS, "max_evaluations": budget, **overrides}
        res = _solve(GeneticAlgorithmSolver(problem, seed=seed, **params), on_improve)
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
        if path.stem.upper() == "LINKS":
            continue
        items.append((path.stem, path, "chuan"))
    if quick:
        items = [i for i in items if i[0] in ("small_1", "medium_1", "large_1")]
    return [(name, ORLibraryReader.read(str(path)), level) for name, path, level in items]


def params_text(algorithm: str) -> str:
    params = {"SA": config.SA_PARAMS, "TS": config.TS_PARAMS, "GA": config.GA_PARAMS}.get(algorithm, {})
    return ";".join(f"{k}={v}" for k, v in params.items())


def raw_row(instance, n, algorithm, params, seed, run, cost, time_s, best_s, evaluations):
    return {"instance": instance, "n": n, "algorithm": algorithm, "params": params, "seed": seed,
            "run": run, "best_value": cost, "time_s": round(time_s, 6),
            "time_to_best_s": round(best_s, 6), "evaluations": evaluations, "feasible": 1}


def write_raw(folder: Path, rows: List[Dict]) -> None:
    """results/raw/<THUẬT_TOÁN>.csv, mỗi dòng là một lần chạy."""
    folder.mkdir(parents=True, exist_ok=True)
    for algorithm in sorted({r["algorithm"] for r in rows}):
        selected = [r for r in rows if r["algorithm"] == algorithm]
        with (folder / f"{algorithm}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(selected[0].keys()))
            writer.writeheader()
            writer.writerows(selected)


def run_experiment(quick: bool = False, out_dir: str = None) -> str:
    out = Path(out_dir or ("results/quick" if quick else "results"))
    seeds = config.SEEDS[:2] if quick else config.SEEDS
    runs, traces, refs, exact_rows, baselines, raw_rows = [], [], {}, [], [], []

    for name, problem, level in load_instances(quick):
        budget = 2000 if quick else config.BUDGETS[level]
        print(f"\n== {name} (m={problem.m}, n={problem.n}, ngân sách={budget})", flush=True)

        optimum = None
        limit = config.EXACT_TIME_LIMIT[level]
        if limit is not None:
            exact = BranchAndBoundSolver(problem, time_limit=5.0 if quick else limit).solve()
            check(problem, exact)
            optimum = exact.best_cost if exact.is_optimal else None
            raw_rows.append(raw_row(name, problem.n, "EXACT", f"time_limit={limit};optimal={exact.is_optimal}", 0, 1,
                                    exact.best_cost, exact.runtime_s, exact.runtime_s, exact.nodes_visited))
            write_solution(out / "solutions" / f"{name}_EXACT_s0.sol", exact.best_cost, exact.selected)
            exact_rows.append({"instance": name, "cost": exact.best_cost, "is_optimal": exact.is_optimal,
                               "nodes": exact.nodes_visited, "runtime_s": round(exact.runtime_s, 4)})
            print(f"  Exact : {exact.best_cost} ({'tối ưu' if exact.is_optimal else 'hết giờ'})", flush=True)

        optimum = config.OPTIMA.get(name, optimum)
        greedy = ChvatalGreedySolver(problem).solve()
        check(problem, greedy)
        raw_rows.append(raw_row(name, problem.n, "GREEDY", "prune=True", 0, 1, greedy.best_cost,
                                greedy.runtime_s, greedy.runtime_s, 1))
        write_solution(out / "solutions" / f"{name}_GREEDY_s0.sol", greedy.best_cost, greedy.selected)
        runs.append({"instance": name, "level": level, "algorithm": "Greedy", "seed": "",
                     "budget": "", "cost": greedy.best_cost, "runtime_s": greedy.runtime_s,
                     "selected": " ".join(str(c + 1) for c in greedy.selected)})

        for strategy in ("first", "best"):
            for nb in ("swap", "remove_repair", "both"):
                ls = LocalSearchSolver(problem, strategy=strategy, neighborhood=nb).solve()
                check(problem, ls)
                label = "HC_FI" if strategy == "first" else "HC_BI"
                raw_rows.append(raw_row(name, problem.n, label, f"neighborhood={nb}", 0, 1, ls.best_cost,
                                        ls.runtime_s, ls.runtime_s, ls.iterations))
                baselines.append({"instance": name, "strategy": strategy, "neighborhood": nb,
                                  "initial_cost": ls.initial_cost, "cost": ls.best_cost,
                                  "improvements": ls.improvements, "runtime_s": round(ls.runtime_s, 5)})

        for algorithm in METAHEURISTICS:
            best_run = None
            for number, seed in enumerate(seeds, 1):
                log = []
                res, trace = run_metaheuristic(algorithm, problem, seed, budget,
                                               on_improve=lambda *row: log.append(row))
                check(problem, res)
                conv = out / "conv" / f"{name}_{algorithm}_s{seed}_conv.csv"
                conv.parent.mkdir(parents=True, exist_ok=True)
                conv.write_text("time_s,iter,evals,best\n" + "".join(
                    f"{t:.6f},{i},{e},{b}\n" for t, i, e, b in log), encoding="utf-8")
                raw_rows.append(raw_row(name, problem.n, algorithm, params_text(algorithm), seed, number,
                                        res.best_cost, res.runtime_s, log[-1][0], budget))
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
            write_solution(out / "solutions" / f"{name}_{algorithm}_s{best_run[0]}.sol",
                           best_run[1].best_cost, best_run[1].selected)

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
        write_csv(raw / "exact_summary.csv", exact_rows)
        write_csv(raw / "local_search.csv", baselines)
        write_raw(raw, raw_rows)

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
