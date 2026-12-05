# Phụ trách: Đỗ Thành Phúc (Thành viên 2).
# Ghi nguồn: tệp này được viết với sự hỗ trợ của công cụ AI Claude (Anthropic).
import unittest
from src.algorithms.genetic_algorithm import GeneticAlgorithmSolver
from src.data.reader import ORLibraryReader
from src.models.problem import Problem
from src.validation.validator import SolutionValidator


class TestGeneticAlgorithm(unittest.TestCase):
    def setUp(self):
        self.problem = ORLibraryReader.read("data/vidu/vidu.txt")

    def test_reaches_optimum_on_vidu(self):
        res = GeneticAlgorithmSolver(self.problem, seed=42).solve()
        val = SolutionValidator.validate(self.problem, res.selected)
        self.assertTrue(val.is_valid)
        self.assertEqual(val.total_cost, res.best_cost)
        self.assertEqual(res.best_cost, 16)

    def test_same_seed_same_result(self):
        a = GeneticAlgorithmSolver(self.problem, seed=7, max_evaluations=300).solve()
        b = GeneticAlgorithmSolver(self.problem, seed=7, max_evaluations=300).solve()
        self.assertEqual(a.selected, b.selected)
        self.assertEqual(a.history, b.history)

    def test_budget_and_history(self):
        res = GeneticAlgorithmSolver(self.problem, pop_size=20, max_evaluations=105).solve()
        self.assertEqual(res.evaluations, 105)
        self.assertEqual(len(res.history), len(res.eval_history))
        self.assertEqual(res.history, sorted(res.history, reverse=True))

    def test_repair_makes_empty_chromosome_feasible(self):
        solver = GeneticAlgorithmSolver(self.problem)
        chrom = solver._repair([0] * self.problem.n)
        val = SolutionValidator.validate(self.problem, solver._to_columns(chrom))
        self.assertTrue(val.is_valid)

    def test_infeasible_problem_is_rejected(self):
        p = Problem(m=2, n=1, costs=[1], sets=[{0}])
        with self.assertRaises(ValueError):
            GeneticAlgorithmSolver(p)


if __name__ == "__main__":
    unittest.main()