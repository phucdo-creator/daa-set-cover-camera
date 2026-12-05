# Phụ trách: Đỗ Thành Phúc (Thành viên 2).
# Ghi nguồn: tệp này được viết với sự hỗ trợ của công cụ AI Claude (Anthropic).
import random
import time
from dataclasses import dataclass, field
from typing import List, Optional, Set

from src.algorithms.greedy import build_cover_count, prune_redundant_columns
from src.models.problem import Problem
from src.models.solution import Solution

# Cá thể (chromosome) là danh sách n bit: bit j = 1 nghĩa là đặt camera j
Chromosome = List[int]


@dataclass
class GAResult:
    """Lưu kết quả chạy của thuật toán di truyền (Genetic Algorithm)."""
    selected: List[int]
    best_cost: int
    initial_cost: int
    runtime_s: float
    generations: int
    evaluations: int
    best_evaluation: int
    history: List[int] = field(default_factory=list)       # best cost sau mỗi thế hệ
    eval_history: List[int] = field(default_factory=list)  # số lần đánh giá tương ứng

    def to_solution(self, feasible: bool = True) -> Solution:
        """Chuyển sang đối tượng Solution chuẩn của nhóm."""
        return Solution(
            selected=self.selected,
            total_cost=self.best_cost,
            feasible=feasible,
        )


class GeneticAlgorithmSolver:
    """
    Genetic Algorithm cho Weighted Set Cover.
    - Chọn cha mẹ: tournament selection
    - Lai ghép: uniform crossover
    - Đột biến: đảo bit
    - Sửa nghiệm: thêm camera theo tỉ lệ chi phí / số nút mới phủ, rồi xóa camera thừa
    - Giữ lại cá thể tốt nhất: elitism
    Fitness = tổng chi phí (càng nhỏ càng tốt). Mọi cá thể đều khả thi sau khi sửa.
    """

    on_improve = None  # hàm (time_s, iter, evals, best), được gọi mỗi khi có nghiệm tốt hơn

    def __init__(
        self,
        problem: Problem,
        pop_size: int = 50,
        crossover_rate: float = 0.9,
        mutation_rate: float = 0.02,
        tournament_size: int = 3,
        elite_size: int = 2,
        rcl_size: int = 3,
        max_evaluations: int = 5000,
        time_limit: Optional[float] = None,
        seed: int = 42,
    ):
        if pop_size < 2:
            raise ValueError("pop_size phải >= 2")
        if not 0 <= elite_size < pop_size:
            raise ValueError("elite_size phải nằm trong [0, pop_size)")
        if not 0.0 <= crossover_rate <= 1.0 or not 0.0 <= mutation_rate <= 1.0:
            raise ValueError("crossover_rate và mutation_rate phải nằm trong [0, 1]")
        if tournament_size < 1 or rcl_size < 1:
            raise ValueError("tournament_size và rcl_size phải >= 1")
        if max_evaluations < pop_size:
            raise ValueError("max_evaluations phải >= pop_size")
        if any(not cols for cols in problem.row_covers):
            raise ValueError("Dữ liệu không khả thi: có nút không camera nào phủ được")

        self.problem = problem
        self.pop_size = pop_size
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.tournament_size = tournament_size
        self.elite_size = elite_size
        self.rcl_size = rcl_size
        self.max_evaluations = max_evaluations
        self.time_limit = time_limit
        self.seed = seed
        self.rng = random.Random(seed)

    def _to_columns(self, chrom: Chromosome) -> Set[int]:
        return {j for j, bit in enumerate(chrom) if bit}

    def _to_chromosome(self, cols: Set[int]) -> Chromosome:
        return [1 if j in cols else 0 for j in range(self.problem.n)]

    def _fitness(self, chrom: Chromosome) -> int:
        return sum(cost for cost, bit in zip(self.problem.costs, chrom) if bit)

    def _repair(self, chrom: Chromosome) -> Chromosome:
        """Biến một chromosome bất kỳ thành nghiệm khả thi và không có camera thừa."""
        cols = self._to_columns(chrom)
        cover_count = build_cover_count(self.problem, cols)
        uncovered = {r for r in range(self.problem.m) if cover_count[r] == 0}

        while uncovered:
            row = self.rng.choice(sorted(uncovered))
            ranked = sorted(
                self.problem.row_covers[row],
                key=lambda c: (self.problem.costs[c] / len(self.problem.sets[c] & uncovered), c),
            )
            chosen = self.rng.choice(ranked[: self.rcl_size])
            cols.add(chosen)
            uncovered -= self.problem.sets[chosen]

        cols, _, _ = prune_redundant_columns(self.problem, cols)
        return self._to_chromosome(cols)

    def _tournament(self, population: List[Chromosome], fitness: List[int]) -> Chromosome:
        k = min(self.tournament_size, len(population))
        contenders = self.rng.sample(range(len(population)), k)
        return population[min(contenders, key=lambda i: fitness[i])]

    def _crossover(self, a: Chromosome, b: Chromosome) -> Chromosome:
        if self.rng.random() >= self.crossover_rate:
            return list(a)
        return [x if self.rng.random() < 0.5 else y for x, y in zip(a, b)]

    def _mutate(self, chrom: Chromosome) -> Chromosome:
        return [1 - bit if self.rng.random() < self.mutation_rate else bit for bit in chrom]

    def solve(self) -> GAResult:
        start_time = time.perf_counter()
        self.rng = random.Random(self.seed)  # gọi solve() lại vẫn ra cùng kết quả

        def out_of_time() -> bool:
            return self.time_limit is not None and time.perf_counter() - start_time >= self.time_limit

        # Khởi tạo quần thể: từ chromosome rỗng, repair ngẫu nhiên thành nghiệm khả thi
        population: List[Chromosome] = []
        while len(population) < self.pop_size:
            population.append(self._repair([0] * self.problem.n))
            if out_of_time():
                break
        fitness = [self._fitness(ch) for ch in population]
        evaluations = len(population)

        best_i = min(range(len(population)), key=lambda i: fitness[i])
        best_chrom = list(population[best_i])
        best_cost = fitness[best_i]
        best_evaluation = best_i + 1
        initial_cost = best_cost
        history = [best_cost]
        eval_history = [evaluations]
        generations = 0
        if self.on_improve:
            self.on_improve(time.perf_counter() - start_time, 0, evaluations, best_cost)

        while evaluations < self.max_evaluations and not out_of_time():
            order = sorted(range(len(population)), key=lambda i: fitness[i])
            new_population = [population[i] for i in order[: self.elite_size]]
            new_fitness = [fitness[i] for i in order[: self.elite_size]]

            while (
                len(new_population) < self.pop_size
                and evaluations < self.max_evaluations
                and not out_of_time()
            ):
                parent_a = self._tournament(population, fitness)
                parent_b = self._tournament(population, fitness)
                child = self._repair(self._mutate(self._crossover(parent_a, parent_b)))
                cost = self._fitness(child)
                evaluations += 1
                new_population.append(child)
                new_fitness.append(cost)

                if cost < best_cost:
                    best_cost = cost
                    best_chrom = list(child)
                    best_evaluation = evaluations
                    if self.on_improve:
                        self.on_improve(time.perf_counter() - start_time, generations + 1, evaluations, best_cost)

            population, fitness = new_population, new_fitness
            generations += 1
            history.append(best_cost)
            eval_history.append(evaluations)

        return GAResult(
            selected=sorted(self._to_columns(best_chrom)),
            best_cost=best_cost,
            initial_cost=initial_cost,
            runtime_s=time.perf_counter() - start_time,
            generations=generations,
            evaluations=evaluations,
            best_evaluation=best_evaluation,
            history=history,
            eval_history=eval_history,
        )


if __name__ == "__main__":
    import sys
    from src.data.reader import ORLibraryReader
    from src.validation.validator import SolutionValidator

    path = sys.argv[1] if len(sys.argv) > 1 else "data/vidu/vidu.txt"
    problem = ORLibraryReader.read(path)
    res = GeneticAlgorithmSolver(problem, seed=42).solve()

    print(f"=== KẾT QUẢ GENETIC ALGORITHM ({problem.name}) ===")
    print(
        f"Tốt nhất ban đầu: {res.initial_cost} -> Tốt nhất cuối: {res.best_cost} | "
        f"Thế hệ: {res.generations} | Số lần đánh giá: {res.evaluations}"
    )
    print(f"Thời gian: {res.runtime_s * 1000:.3f} ms\n")
    SolutionValidator.validate(problem, res.selected).print_report(problem.m)
