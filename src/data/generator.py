# Ghi nguồn: tệp này được viết với sự hỗ trợ của công cụ AI Claude (Anthropic).
"""Sinh dữ liệu Weighted Set Cover (đặt camera giao thông) theo định dạng OR-Library."""
import random
from pathlib import Path

from src.models.problem import Problem
from src.utils.config import INSTANCE_SPECS


def generate_problem(m: int, n: int, density: float, seed: int, name: str = "random") -> Problem:
    """
    m nút giao thông, n vị trí camera. Mỗi camera phủ mỗi nút với xác suất `density`.
    Đảm bảo mỗi nút có ít nhất 2 camera phủ và mỗi camera phủ ít nhất 1 nút.
    Camera phủ càng nhiều nút thì chi phí có xu hướng càng cao.
    """
    if m < 1 or n < 2 or not 0 < density <= 1:
        raise ValueError("Cần m >= 1, n >= 2 và 0 < density <= 1")
    rng = random.Random(seed)
    sets = [{r for r in range(m) if rng.random() < density} for _ in range(n)]

    for r in range(m):
        covering = [c for c in range(n) if r in sets[c]]
        if len(covering) < 2:
            others = [c for c in range(n) if r not in sets[c]]
            for c in rng.sample(others, 2 - len(covering)):
                sets[c].add(r)
    for c in range(n):
        if not sets[c]:
            sets[c].add(rng.randrange(m))

    costs = [rng.randint(1, 50) + 3 * len(sets[c]) for c in range(n)]
    return Problem(m=m, n=n, costs=costs, sets=sets, name=name)


def write_problem(problem: Problem, path: Path) -> None:
    """Ghi file: dòng 1 'm n', dòng 2 chi phí, mỗi dòng sau: số camera phủ nút + chỉ số 1-based."""
    lines = [f"{problem.m} {problem.n}", " ".join(map(str, problem.costs))]
    for cols in problem.row_covers:
        lines.append(" ".join(map(str, [len(cols)] + [c + 1 for c in sorted(cols)])))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_all(out_dir: str = "data/tusinh") -> list:
    paths = []
    for name, m, n, density, seed, _level in INSTANCE_SPECS:
        path = Path(out_dir) / f"{name}.txt"
        write_problem(generate_problem(m, n, density, seed, name), path)
        paths.append(path)
    return paths


if __name__ == "__main__":
    for p in generate_all():
        print("Đã tạo", p)
