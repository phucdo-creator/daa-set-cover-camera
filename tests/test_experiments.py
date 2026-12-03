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


if __name__ == "__main__":
    unittest.main()
