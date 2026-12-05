# Ghi nguồn: tệp này được viết với sự hỗ trợ của công cụ AI Claude (Anthropic).
"""Kiểm tra độc lập một lời giải. Chạy: python kiemtra.py <tệp_vào> <tệp_lời_giải>"""
import sys
from pathlib import Path

from src.data.reader import ORLibraryReader
from src.validation.validator import SolutionValidator


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    problem = ORLibraryReader.read(sys.argv[1])
    tokens = [int(t) for t in Path(sys.argv[2]).read_text(encoding="utf-8-sig").split()]
    if not tokens:
        print("SOLUTION INVALID: tệp lời giải rỗng")
        return 1
    declared, selected = tokens[0], [t - 1 for t in tokens[1:]]
    result = SolutionValidator.validate(problem, selected)
    result.print_report(problem.m)
    if declared != result.total_cost:
        print(f"SAI CHI PHÍ: tệp ghi {declared}, tính lại được {result.total_cost}")
        return 1
    return 0 if result.is_valid else 1


if __name__ == "__main__":
    sys.exit(main())
