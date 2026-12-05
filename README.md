# Đề tài 10: Weighted Set Cover - Đặt camera giám sát giao thông

Môn: Phân tích thiết kế và giải thuật. Nhóm: Nhom7git checkout -b cap-nhat-cuoi.
Mã nguồn: https://github.com/phucdo-creator/daa-set-cover-camera

## Phân công

| Thành viên | Nội dung | Đóng góp |
|---|---|---|
| TV1: Lê Nguyễn Anh Vũ | Nền tảng dữ liệu, OR-Library Reader, Validator, Branch and Bound, Simulated Annealing | [100]% |
| TV2: Đỗ Thành Phúc | Genetic Algorithm, phân tích tham số, Experiment Runner, CSV và biểu đồ | [100]% |
| TV3: Trương Tùng Hưng | Greedy Chvátal, xóa cột thừa, hai lân cận, Delta Evaluation, Tabu Search | [100]% |

Khai báo công cụ AI: xem mục 15.4 của báo cáo và dòng "Ghi nguồn" ở đầu các tệp liên quan.

## Môi trường

- Python 3.13 (số liệu trong báo cáo: Python 3.13.18, Linux, Intel Xeon 2.30 GHz 2 nhân, RAM 7,8 GB).
- Thư viện: thư viện chuẩn; `matplotlib` >= 3.8 để vẽ biểu đồ (số liệu dùng 3.11.2).

## Cài đặt

    pip install -r requirements.txt

Mọi lệnh dưới đây chạy tại thư mục gốc (chứa `main.py`).

## Chạy một thuật toán

    python main.py solve <instance> --algo <greedy|ls|exact|sa|ts|ga|all> --seed <số> --budget <số lần đánh giá> --out <tệp.sol> --conv <tệp.csv> --time-limit <giây, cho exact>

Ví dụ:

    python main.py solve data/chuan/scp41.txt --algo sa --seed 1 --out scp41.sol --conv scp41.csv

Kết quả mong đợi: chi phí 430, SOLUTION VALID (trùng dòng scp41, seed 1 trong `results/raw/SA.csv`).
Nếu bỏ `--budget`, instance của bộ thực nghiệm tự lấy ngân sách đúng như thực nghiệm; tệp khác dùng 5000.

## Chương trình kiểm tra lời giải

    python kiemtra.py <tệp_vào> <tệp_lời_giải>
    python kiemtra.py data/vidu/vidu.txt data/vidu/vidu.sol

Tệp `.sol`: dòng 1 là tổng chi phí; dòng 2 là các vị trí được chọn (đánh số từ 1, tăng dần).
Mã thoát: 0 hợp lệ; 1 không hợp lệ hoặc sai chi phí; 2 sai cú pháp lệnh.

## Chạy lại toàn bộ thực nghiệm

| Việc | Lệnh | Thời gian ước tính (máy ở trên) |
|---|---|---|
| Sinh dữ liệu tự sinh | `python main.py generate` | vài giây |
| Thực nghiệm chính, tạo CSV, nghiệm, log, biểu đồ | `python main.py experiment` | khoảng 35-40 phút |
| Giới hạn 10 phút của Branch and Bound | `python -m src.experiments.exact_limit` | khoảng 25-30 phút |
| Độ nhạy tham số | `python main.py sensitivity --algo all` | khoảng 30 phút |
| Chỉ vẽ lại biểu đồ | `python main.py plot` | dưới 1 phút |
| Kiểm thử (23 ca) | `python -m unittest discover -s tests` | vài giây |

Thêm `--quick` vào `experiment` hoặc `sensitivity` để chạy thử (lưu ở `results/quick`).
`experiment` ghi đè các tệp trong `results/`.

- Seed: 1, 2, ..., 10 cho mọi metaheuristic.
- Ngân sách (số nghiệm ứng viên được đánh giá): small 10000, medium 20000, large 30000, chuẩn 30000.
- Với cùng mã, seed và ngân sách, chi phí tái lập được; thời gian phụ thuộc máy.
  Kết quả Branch and Bound bị hết giờ cũng phụ thuộc máy.

## Tham số mặc định (cấu hình tại `src/utils/config.py`, trùng báo cáo)

| Thuật toán | Tham số |
|---|---|
| SA | t0 = 10; t_min = 0.01; alpha = 0.9; iters_per_temp = 20 |
| TS | tabu_tenure = 7; tenure_jitter = 3; neighborhood = both |
| GA | pop_size = 100; crossover_rate = 1.0; mutation_rate = 0.01; tournament_size = 3; elite_size = 2; rcl_size = 3 |

## Dữ liệu

- `data/vidu/`: ví dụ nhỏ và lời giải tối ưu (16).
- `data/chuan/`: scp41-scp44, scp51, scp52 của OR-Library; nguồn trong `LINKS.txt`.
- `data/tusinh/`: 12 instance tự sinh (tham số và seed trong `config.py`).

Định dạng: dòng đầu `m n`; tiếp theo n chi phí; với mỗi hàng: số cột phủ hàng đó rồi danh sách cột (đánh số từ 1).

## Kết quả

- `results/raw/`: `EXACT.csv, GREEDY.csv, HC_FI.csv, HC_BI.csv, SA.csv, TS.csv, GA.csv` (mỗi lần chạy một dòng),
  `summary.csv, runs.csv, trace.csv, exact_summary.csv, exact_limit.csv, local_search.csv, sensitivity_*.csv`
- `results/conv/`: `<instance>_<thuật toán>_s<seed>_conv.csv` (cột `time_s,iter,evals,best`)
- `results/solutions/`: nghiệm (EXACT, GREEDY và lần chạy tốt nhất của từng metaheuristic)
- `results/figures/`: đường hội tụ (trung vị, dải 25-75%), biểu đồ hộp, Gap, thời gian

## Kịch bản demo

    python kiemtra.py data/vidu/vidu.txt data/vidu/vidu.sol
    python main.py solve data/vidu/vidu.txt --algo exact
    python main.py solve data/chuan/scp41.txt --algo sa --seed 1
    python main.py solve data/chuan/scp41.txt --algo ga --seed 1
