# Phụ trách: Đỗ Thành Phúc (Thành viên 2).
# Ghi nguồn: tệp này được viết với sự hỗ trợ của công cụ AI Claude (Anthropic).
import tempfile
import unittest
from pathlib import Path

from src.data.generator import generate_problem, write_problem
from src.data.reader import ORLibraryReader
from src.experiments.metrics import summarize
from src.experiments.runner import METAHEURISTICS, check, run_metaheuristic


class TestExperiments(unittest.TestCase):
    def setUp(self):
        self.problem = generate_problem(30, 60, 0.12, seed=1)

    def test_generator_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "a.txt"
            write_problem(self.problem, path)
            loaded = ORLibraryReader.read(str(path))
        self.assertEqual(loaded.costs, self.problem.costs)
        self.assertEqual(loaded.sets, self.problem.sets)

    def test_budget_validity_and_reproducibility(self):
        for algo in METAHEURISTICS:
            a, trace_a = run_metaheuristic(algo, self.problem, 3, 800)
            b, trace_b = run_metaheuristic(algo, self.problem, 3, 800)
            check(self.problem, a)
            self.assertEqual(a.selected, b.selected, algo)
            self.assertEqual(list(trace_a), list(trace_b), algo)
            self.assertLessEqual(trace_a[-1][0], 800, algo)
            self.assertEqual(trace_a[-1][1], a.best_cost, algo)

    def test_summary(self):
        runs = [{"instance": "x", "algorithm": "GA", "cost": c, "runtime_s": 1.0} for c in (10, 12)]
        row = summarize(runs, {"x": {"reference": 10, "reference_type": "optimal"}})[0]
        self.assertEqual((row["best"], row["average"], row["gap_avg_pct"]), (10, 11, 10.0))

    def test_solution_file_and_checker(self):
        import subprocess, sys
        from src.experiments.exporter import write_solution
        with tempfile.TemporaryDirectory() as d:
            good, bad = Path(d) / "a.sol", Path(d) / "b.sol"
            write_solution(good, 16, [0, 1, 3])
            bad.write_text("12\n1 4\n", encoding="utf-8")
            for path, code in ((good, 0), (bad, 1)):
                run = subprocess.run([sys.executable, "kiemtra.py", "data/vidu/vidu.txt", str(path)],
                                     capture_output=True)
                self.assertEqual(run.returncode, code)

    def test_callback_does_not_change_result(self):
        for algo in METAHEURISTICS:
            log = []
            a, _ = run_metaheuristic(algo, self.problem, 5, 600, on_improve=lambda *r: log.append(r))
            b, _ = run_metaheuristic(algo, self.problem, 5, 600)
            self.assertEqual(a.selected, b.selected)
            self.assertEqual(log[-1][3], a.best_cost)


if __name__ == "__main__":
    unittest.main()
