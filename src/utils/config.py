# Ghi nguồn: tệp này được viết với sự hỗ trợ của công cụ AI Claude (Anthropic).
"""Cấu hình thực nghiệm dùng chung cho cả nhóm."""

# 10 seed độc lập, dùng giống nhau cho mọi metaheuristic
SEEDS = list(range(1, 11))

# Bộ instance tự sinh: (tên, m nút, n camera, mật độ phủ, seed sinh dữ liệu, mức)
INSTANCE_SPECS = [
    ("small_1", 30, 60, 0.12, 101, "small"),
    ("small_2", 40, 80, 0.10, 102, "small"),
    ("small_3", 50, 100, 0.08, 103, "small"),
    ("small_4", 60, 120, 0.08, 104, "small"),
    ("medium_1", 100, 300, 0.05, 201, "medium"),
    ("medium_2", 120, 400, 0.05, 202, "medium"),
    ("medium_3", 150, 500, 0.04, 203, "medium"),
    ("medium_4", 180, 600, 0.04, 204, "medium"),
    ("large_1", 200, 1000, 0.03, 301, "large"),
    ("large_2", 250, 1200, 0.03, 302, "large"),
    ("large_3", 300, 1500, 0.025, 303, "large"),
    ("large_4", 400, 2000, 0.02, 304, "large"),
]

# Ngân sách công bằng: số nghiệm ứng viên được đánh giá trong MỘT lần chạy,
# giống nhau cho SA, TS và GA trên cùng một instance
BUDGETS = {"small": 10000, "medium": 20000, "large": 30000, "chuan": 30000}

# Giới hạn thời gian cho Branch and Bound (giây). None = không chạy
EXACT_TIME_LIMIT = {"small": 60.0, "medium": 30.0, "large": None, "chuan": None}

# Giá trị tối ưu đã công bố của bộ chuẩn OR-Library (xem data/chuan/LINKS.txt)
OPTIMA = {"scp41": 429, "scp42": 512, "scp43": 516, "scp44": 494, "scp51": 253, "scp52": 302}

SA_PARAMS = {"t0": 10.0, "t_min": 0.01, "alpha": 0.9, "iters_per_temp": 20}
# TS giữ bộ ban đầu: bộ ghép từ độ nhạy (3 / remove_repair / 0) dễ lặp vòng trên instance khác
TS_PARAMS = {"tabu_tenure": 7, "neighborhood": "both", "tenure_jitter": 3}
GA_PARAMS = {
    "pop_size": 100,
    "crossover_rate": 1.0,
    "mutation_rate": 0.01,
    "tournament_size": 3,
    "elite_size": 2,
}

# Các tham số trên được chọn từ phân tích độ nhạy trên medium_1 và large_1
# (bảng độ nhạy gốc đo quanh bộ SA 100/0.95/50, TS 7/3/both, GA 50/0.9/0.02)

# Phân tích độ nhạy: thay đổi từng tham số một, các tham số khác giữ theo cấu hình
SENSITIVITY_INSTANCES = ["medium_1", "large_1"]
SENSITIVITY_GRID = {
    "GA": {
        "pop_size": [20, 50, 100],
        "crossover_rate": [0.6, 0.8, 0.9, 1.0],
        "mutation_rate": [0.002, 0.005, 0.01, 0.02, 0.05],
        "max_evaluations": [5000, 10000, 20000, 40000],
    },
    "SA": {
        "t0": [10.0, 100.0, 500.0],
        "alpha": [0.90, 0.95, 0.99],
        "iters_per_temp": [20, 50, 100],
    },
    "TS": {
        "tabu_tenure": [3, 7, 15, 25],
        "tenure_jitter": [0, 3, 7],
        "neighborhood": ["swap", "remove_repair", "both"],
    },
}
SENSITIVITY_BUDGET = 20000
