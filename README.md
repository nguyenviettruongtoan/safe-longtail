# safe-longtail

**Đưa sách ít người biết vào gợi ý, mà không nhóm người đọc nào bị giảm chất lượng quá mức cho phép.**

Hệ thống gợi ý thường lặp lại sách nổi tiếng. Khi đẩy sách ít phổ biến lên, chất lượng *trung bình* có thể gần như không đổi trong khi nhóm thích sách nổi tiếng lại bị thiệt rõ. Dự án này chọn mức đẩy riêng cho từng nhóm bằng kiểm định thống kê.

![So sánh danh sách gốc và danh sách đã điều chỉnh](docs/images/app.png)

## Kết quả

Trên 10.000 người không dùng để huấn luyện hay chọn mức đẩy, với giới hạn giảm NDCG@10 là 0,01:

- Sách ít phổ biến trong 10 gợi ý tăng từ 36,9% lên **52,9%**.
- Nhóm chịu thiệt nhất giảm 0,0076 NDCG@10. Danh sách gốc đạt 0,399 (trên cả 20.000 người giữ lại).

Kiểm tra lời đảm bảo bằng 1.000 lần lấy mẫu, mỗi lần dùng 3.000 người:

| Cách chọn mức đẩy | Số lần có nhóm vượt giới hạn 0,01 | Mức giảm của nhóm thiệt nhất | Sách ít phổ biến |
|---|---:|---:|---:|
| Theo trung bình, chung một mức | 100,0% | 0,0195 | 55,4% |
| Kiểm định, chung một mức | 100,0% | 0,0155 | 53,1% |
| Theo trung bình, từng nhóm | 51,1% | 0,0108 | 55,3% |
| **Kiểm định từng nhóm (đề xuất)** | 0,0% | 0,0031 | 47,9% |

Cách đề xuất an toàn hơn nhưng thận trọng: nó thêm ít sách ít phổ biến hơn, và gần như không thay đổi danh sách nếu chỉ có 1.000 người để kiểm định.

![Biểu đồ nghiên cứu trong ứng dụng](docs/images/study.png)

Chi tiết: [báo cáo Word](docs/bao-cao.docx), [metrics.json](artifacts/metrics.json).

## Chạy thử

Cần Python 3.10 trở lên. Mô hình đã huấn luyện có sẵn trong repo.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m safe_longtail serve    # mở http://127.0.0.1:8000
```

Tìm và chọn ít nhất 3 cuốn (tên tiếng Anh), rồi so hai danh sách.

Chạy lại toàn bộ thí nghiệm (tải khoảng 75 MB, mất khoảng 4 phút trên máy 2 CPU, 7 GB RAM):

```bash
python -m safe_longtail study
python -m safe_longtail report
python -m pytest
```

Gọi API trực tiếp:

```bash
curl -X POST http://127.0.0.1:8000/api/recommend \
  -H "Content-Type: application/json" -d '{"liked": [1, 2, 10], "limit": "0.01"}'
```

## Cách hoạt động

```mermaid
flowchart LR
  A[Lượt thích sách] --> B[EASE: 200 ứng viên]
  B --> C[Trừ điểm theo độ phổ biến]
  D[Người đọc giữ lại] --> E[Đo mức giảm từng nhóm]
  E --> F[Kiểm định từ nhẹ đến mạnh]
  F --> G[Mức đẩy cho mỗi nhóm]
  G --> C
  C --> H[10 gợi ý]
```

1. Người đọc được chia ba nhóm theo tỷ lệ sách ít phổ biến họ từng thích.
2. Với mỗi mức đẩy, giả thuyết "mức giảm trung bình của nhóm lớn hơn hoặc bằng giới hạn" được kiểm định bằng martingale đặt cược.
3. Thử từ nhẹ đến mạnh và dừng ở lần đầu không đạt. Cả ba nhóm cùng nằm trong giới hạn với xác suất ít nhất 90%.

| Module | Nhiệm vụ |
|---|---|
| `data.py`, `model.py` | Chuẩn bị dữ liệu, huấn luyện EASE rút gọn |
| `rerank.py` | Ba cách xếp lại: trừ điểm, dành chỗ, xQuAD |
| `risk.py` | Kiểm định và chọn mức đẩy |
| `study.py`, `report.py` | Thí nghiệm và báo cáo |
| `service.py`, `server.py`, `web/` | API và giao diện |

## So với công trình liên quan

| Công trình | Trọng tâm | Khác biệt của dự án này |
|---|---|---|
| [xQuAD cho sách phổ biến, 2019](https://arxiv.org/abs/1901.07555) | Xếp lại danh sách bằng một tham số | Chọn tham số bằng kiểm định, có giới hạn cho từng nhóm. xQuAD là một trong ba cách được so sánh |
| [Gợi ý có đảm bảo thống kê, 2023](https://proceedings.mlr.press/v204/angelopoulos23a.html) | Kiểm soát rủi ro khi xếp hạng và đa dạng hoá | Áp dụng cho sách ít phổ biến, theo nhóm |
| [ENSUR, 2025](https://proceedings.mlr.press/v267/bisht25a.html) | Gợi ý công bằng có đảm bảo | Giới hạn mức giảm so với danh sách gốc, có ứng dụng chạy được |

Kiểm định dùng [Learn then Test](https://arxiv.org/abs/2110.01052) và [phương pháp đặt cược](https://arxiv.org/abs/2010.09686); mô hình dùng [EASE](https://arxiv.org/abs/1905.03375). Dự án tự cài đặt lại từ bài báo, không đề xuất kiểm định mới.

## Hạn chế

- Đảm bảo áp dụng cho trung bình của nhóm, không cho từng người, và chỉ khi người dùng mới giống người trong dữ liệu.
- NDCG chỉ tính sách người đọc đã tự chọn, nên có thể đánh giá thấp sách họ chưa biết.
- Mọi cuốn trong dữ liệu đều khá nổi tiếng. "Ít phổ biến" nghĩa là ngoài 817 cuốn chiếm nửa số lượt thích.
- Người dùng demo chọn ít sách hơn người trong dữ liệu, nên chất lượng thực tế có thể khác.

## Nguồn và giấy phép

- Mã nguồn: [MIT](LICENSE).
- [goodbooks-10k](https://github.com/zygmuntz/goodbooks-10k) của Zygmunt Zając, giấy phép CC BY-SA 4.0. `model.npz` và `books.csv.gz` trong `artifacts/` là dữ liệu dẫn xuất và theo cùng giấy phép này. Không có lượt đánh giá của từng người trong repo.
- Thư viện: NumPy, pandas, SciPy, FastAPI, Uvicorn, Matplotlib, python-docx.
