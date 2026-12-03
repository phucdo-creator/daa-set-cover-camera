# Đề tài 10: Weighted Set Cover - Đặt camera giám sát giao thông

Chọn các vị trí camera (mỗi vị trí có chi phí) sao cho mọi nút giao thông đều được phủ
và tổng chi phí nhỏ nhất.

## Cài đặt (Windows, Python 3.13)

    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt

## Chạy

| Việc | Lệnh |
|---|---|
| Demo trên ví dụ chuẩn (tối ưu = 16) | `python main.py solve` |
| Giải một file bằng một thuật toán | `python main.py solve data/tusinh/medium_1.txt --algo ga --seed 1 --budget 20000` |
| Sinh dữ liệu | `python main.py generate` |
| Thực nghiệm chính + biểu đồ | `python main.py experiment` |
| Độ nhạy tham số | `python main.py sensitivity --algo all` |
| Vẽ lại biểu đồ | `python main.py plot` |
| Chạy test | `python -m unittest discover -s tests` |

Thêm `--quick` vào `experiment` hoặc `sensitivity` để chạy thử (lưu ở `results/quick`).

## Thuật toán

- Chính xác: Branch and Bound (có giảm cỡ dữ liệu).
- Heuristic: Greedy Chvátal + xóa camera thừa.
- Local Search: Swap, Remove + Repair; First / Best Improvement; delta evaluation.
- Metaheuristic: Simulated Annealing, Tabu Search, Genetic Algorithm.
- Validator độc lập kiểm tra mọi nghiệm trong thực nghiệm.

## Định dạng dữ liệu (OR-Library)

Dòng 1: `m n`. Dòng 2: `n` chi phí. Sau đó mỗi nút: số camera phủ nút và chỉ số camera (1-based).
Chép file chuẩn (`.txt`) vào `data/chuan` để chạy cùng thực nghiệm.

## Thiết kế thực nghiệm (cấu hình tại `src/utils/config.py`)

- 12 instance tự sinh, 3 mức kích thước; 10 seed cho mỗi instance và mỗi metaheuristic.
- Ngân sách chung: số nghiệm ứng viên được đánh giá (small 10000, medium 20000, large 30000).
  Chi phí tính toán của một lần đánh giá khác nhau giữa các thuật toán nên báo cáo kèm Runtime.
- Tabu Search khởi tạo từ nghiệm Greedy; SA và GA khởi tạo ngẫu nhiên có sửa nghiệm.
- Gap so với nghiệm tối ưu nếu Branch and Bound chứng minh được, nếu không so với nghiệm tốt nhất đã biết.

## Kết quả

- `results/raw/`: `runs.csv`, `summary.csv`, `trace.csv`, `exact.csv`, `local_search.csv`, `sensitivity_*.csv`
- `results/figures/`: đường hội tụ, Gap, Runtime
- `results/solutions/`: nghiệm tốt nhất từng instance

## Phân công

- Thành viên 1: nền tảng dữ liệu, Exact Solver, SA (OR-Library Reader, Validator, Branch and Bound, SA).
- Thành viên 2: GA và thực nghiệm (Genetic Algorithm, phân tích tham số, Experiment Runner, CSV và biểu đồ).
- Thành viên 3: Greedy, Local Search, TS (Chvátal, xóa cột thừa, hai lân cận, delta evaluation, Tabu Search).
