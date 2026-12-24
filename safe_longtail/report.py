"""Word report and figure. All numbers are read from artifacts/."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt

POLICIES = {"naive_global": "Theo trung bình, chung một mức", "certified_global": "Kiểm định, chung một mức",
            "naive_group": "Theo trung bình, từng nhóm", "certified_group": "Kiểm định từng nhóm (đề xuất)"}
METHODS = {"penalty": "Trừ điểm sách phổ biến", "slots": "Dành chỗ cho sách ít phổ biến", "xquad": "xQuAD"}


def vn(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}".replace(".", ",").replace("-", "−")


def figure(metrics: dict, path: Path) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for (name, label), color in zip(METHODS.items(), ("#0f766e", "#c2410c", "#4338ca")):
        curve = metrics["curves"][name]
        axes[0].plot([100 * t for t in curve["tail"]], curve["loss"], "o-", ms=3, color=color, label=label)
    axes[0].axhline(0, color="#78716c", lw=.8)
    axes[0].set(xlabel="Sách ít phổ biến trong 10 gợi ý (%)", ylabel="Mức giảm NDCG@10", ylim=(-.005, .06), xlim=(35, 80),
                title="Đánh đổi của ba cách xếp lại")
    axes[0].legend(frameon=False)
    sizes = metrics["simulation"]["penalty"]["0.01"]
    for (name, label), color in zip(POLICIES.items(), ("#a8a29e", "#f59e0b", "#6366f1", "#0f766e")):
        axes[1].plot(range(3), [100 * sizes[n][name]["violates_a_group"] for n in sizes], "o-", color=color, label=label)
    axes[1].axhline(10, ls="--", color="#dc2626", lw=1, label="Mức sai cho phép 10%")
    axes[1].set(xticks=range(3), xticklabels=[f"{int(n):,}".replace(",", ".") for n in sizes], xlabel="Số người dùng để chọn mức đẩy",
                ylabel="Số lần có nhóm bị giảm quá 0,01 (%)", title="Kiểm tra lời đảm bảo", ylim=(-3, 125))
    axes[1].legend(frameon=False, fontsize=8, loc="upper right", ncol=2)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def table(doc, header, rows):
    grid = doc.add_table(rows=1, cols=len(header), style="Light Grid Accent 1")
    for cell, text in zip(grid.rows[0].cells, header):
        cell.text = text
    for row in rows:
        for cell, text in zip(grid.add_row().cells, row):
            cell.text = text
    for row in grid.rows:
        for i, cell in enumerate(row.cells):
            for run in cell.paragraphs[0].runs:
                run.font.size = Pt(9.5)
            if i:
                cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph()


def build(artifacts: Path, output: Path) -> Path:
    metrics = json.loads((Path(artifacts) / "metrics.json").read_text())
    policy = json.loads((Path(artifacts) / "policy.json").read_text())
    output = Path(output)
    figure(metrics, output / "images/results.png")
    sim = metrics["simulation"]["penalty"]["0.01"]["3000"]
    chosen = policy["limits"]["0.01"]
    doc = Document()
    section = doc.sections[0]
    section.page_width, section.page_height = Cm(21), Cm(29.7)
    section.left_margin = section.right_margin = Cm(2.3)
    doc.styles["Normal"].font.name, doc.styles["Normal"].font.size = "Liberation Serif", Pt(12)
    say = doc.add_paragraph
    point = lambda text: doc.add_paragraph(text, style="List Bullet")

    doc.add_heading("Gợi ý sách ít phổ biến với giới hạn giảm chất lượng cho từng nhóm người đọc", 0)
    say("Báo cáo kỹ thuật của dự án safe-longtail")
    doc.add_heading("Tóm tắt", 1)
    say("Hệ thống gợi ý thường lặp lại sách nổi tiếng. Đẩy sách ít phổ biến lên giúp danh sách đa dạng hơn, nhưng con số trung bình "
        "có thể che mất nhóm người đọc bị thiệt. Dự án chọn mức đẩy riêng cho từng nhóm bằng kiểm định thống kê, sao cho mức giảm "
        "NDCG@10 trung bình của mỗi nhóm không vượt giới hạn đặt trước, với xác suất ít nhất 90%.")
    say(f"Trên người đọc chưa dùng để chọn mức đẩy, tỷ lệ sách ít phổ biến tăng từ {vn(100 * chosen['test_tail_before'], 1)}% lên "
        f"{vn(100 * chosen['test_tail_after'], 1)}% với giới hạn 0,01. Nhóm chịu thiệt nhất giảm {vn(max(chosen['test_loss']))}. "
        f"Trong 1.000 lần mô phỏng, cách chọn một mức chung theo trung bình làm ít nhất một nhóm vượt giới hạn ở "
        f"{vn(100 * sim['naive_global']['violates_a_group'], 1)}% số lần, còn cách đề xuất là {vn(100 * sim['certified_group']['violates_a_group'], 1)}%.")
    doc.add_heading("1. Bài toán và công trình liên quan", 1)
    say("Abdollahpouri và cộng sự (2019) xếp lại danh sách bằng xQuAD để giảm thiên lệch phổ biến. Angelopoulos và cộng sự (2023) đưa kiểm soát "
        "rủi ro có đảm bảo thống kê vào hệ thống gợi ý. Bisht và cộng sự (2025, ENSUR) xét công bằng khi kiểm soát rủi ro. Dự án này không đề xuất "
        "kiểm định mới. Nó ghép các ý trên cho một câu hỏi cụ thể: đẩy sách ít phổ biến tới đâu mà không nhóm nào giảm chất lượng quá mức.")
    doc.add_heading("2. Dữ liệu", 1)
    count = lambda n: f"{n:,}".replace(",", ".")
    say(f"goodbooks-10k có 10.000 cuốn. Điểm 4 và 5 được tính là thích. Sau khi bỏ người có dưới 10 lượt thích, còn "
        f"{count(metrics['users'])} người và {count(metrics['likes'])} lượt thích.")
    say(f"{metrics['head_books']} cuốn được thích nhiều nhất chiếm một nửa số lượt thích và được gọi là sách phổ biến. Các cuốn còn lại là sách ít phổ biến.")
    doc.add_heading("3. Phương pháp", 1)
    point("Mô hình EASE học quan hệ giữa các cuốn sách. Mỗi cuốn giữ 100 liên kết mạnh nhất. Hệ số điều chuẩn được chọn trong tập huấn luyện.")
    point("20.000 người không tham gia huấn luyện. Mỗi người bị giấu 20% số sách đã thích để kiểm tra.")
    point("Người đọc được chia ba nhóm theo tỷ lệ sách ít phổ biến trong lịch sử. Ngưỡng chia lấy từ tập huấn luyện.")
    point("Mỗi mức đẩy được kiểm tra bằng martingale đặt cược của Waudby-Smith và Ramdas. Phép thử đi từ mức nhẹ đến mức mạnh và dừng ở lần đầu không đạt.")
    point("Xác suất sai 10% được chia đều cho ba nhóm.")
    doc.add_heading("4. Kết quả", 1)
    doc.add_picture(str(output / "images/results.png"), width=Cm(16.2))
    say("Hình 1. Trái: đánh đổi giữa chất lượng và độ phổ biến. Phải: tần suất có nhóm vượt giới hạn 0,01.")
    table(doc, ("Cách chọn mức đẩy", "Có nhóm vượt giới hạn", "Mức giảm của nhóm thiệt nhất", "Sách ít phổ biến"),
          [(label, vn(100 * sim[n]["violates_a_group"], 1) + "%", vn(sim[n]["worst_group_loss"]), vn(100 * sim[n]["tail_share"], 1) + "%")
           for n, label in POLICIES.items()])
    say("Bảng 1. Giới hạn 0,01, mỗi lần dùng 3.000 người, 1.000 lần lấy mẫu có hoàn lại từ 20.000 người.")
    table(doc, ("Giới hạn", *[f"{g}: mức giảm" for g in policy["groups"]], "Sách ít phổ biến"),
          [(limit.replace(".", ","), *[vn(x) for x in v["test_loss"]], vn(100 * v["test_tail_after"], 1) + "%") for limit, v in policy["limits"].items()])
    say(f"Bảng 2. Chính sách dùng trong ứng dụng, đo trên 10.000 người không dùng để chọn mức đẩy. Danh sách gốc có {vn(100 * chosen['test_tail_before'], 1)}% sách ít phổ biến.")
    say("Cách đề xuất an toàn hơn nhưng thận trọng. Với 1.000 người và giới hạn 0,01, nó gần như không thay đổi danh sách vì chưa đủ bằng chứng. "
        "Cần nhiều người dùng hơn để đẩy mạnh hơn.")
    doc.add_heading("5. Hạn chế", 1)
    point("Đảm bảo áp dụng cho trung bình của nhóm, không áp dụng cho từng người.")
    point("Đảm bảo chỉ đúng khi người dùng mới có hành vi giống người dùng trong dữ liệu.")
    point("NDCG tính trên sách người đọc đã tự chọn, nên có thể đánh giá thấp giá trị của sách họ chưa từng biết.")
    point("Mọi cuốn trong goodbooks-10k đều khá nổi tiếng. “Ít phổ biến” chỉ có nghĩa trong bộ dữ liệu này.")
    point("Người dùng ứng dụng chọn ít sách hơn người trong dữ liệu, nên kết quả thực tế có thể khác.")
    doc.add_heading("6. Tài liệu tham khảo", 1)
    for text in ("Zajac Z. goodbooks-10k, 2017. https://github.com/zygmuntz/goodbooks-10k",
                 "Steck H. Embarrassingly shallow autoencoders for sparse data. WWW 2019. https://arxiv.org/abs/1905.03375",
                 "Abdollahpouri H và cộng sự. Managing popularity bias in recommender systems with personalized re-ranking. 2019. https://arxiv.org/abs/1901.07555",
                 "Angelopoulos A và cộng sự. Recommendation systems with distribution-free reliability guarantees. 2023. https://proceedings.mlr.press/v204/angelopoulos23a.html",
                 "Angelopoulos A và cộng sự. Learn then Test. https://arxiv.org/abs/2110.01052",
                 "Waudby-Smith I, Ramdas A. Estimating means of bounded random variables by betting. https://arxiv.org/abs/2010.09686",
                 "ENSUR: Equitable and statistically unbiased recommendation. ICML 2025. https://proceedings.mlr.press/v267/bisht25a.html"):
        doc.add_paragraph(text, style="List Number")
    path = output / "bao-cao.docx"
    doc.save(path)
    return path
