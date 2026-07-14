import argparse
import csv
import os
import sys
import tempfile
import threading
from email import policy
from email.parser import BytesParser
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from urllib.parse import parse_qs, urlparse

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

os.environ.setdefault("KERAS_BACKEND", "torch")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault(
    "MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "project_mpl_cache")
)

import pandas as pd

import live_demo
from preprocess import preprocess_text


ROOT = Path(__file__).resolve().parent
EXPORT_DIR = ROOT / "output" / "web_demo_exports"
BEST_MODEL_PATH = ROOT / "output" / "comparison" / "best_model.txt"
MODEL_COMPARISON_PATH = ROOT / "output" / "comparison" / "model_comparison.csv"
MODEL_SCORE_COLUMNS = ("absa_pair_f1", "sentiment_f1_weighted", "aspect_f1_micro")
SAMPLE_TEXT = (
    "Hướng dẫn viên nhiệt tình, lịch trình hơi vội nhưng cảnh rất đẹp "
    "và đồ ăn khá ngon."
)

TEXT_COLUMN_CANDIDATES = [
    "noi_dung_binh_luan",
    "noi_dung_goc",
    "noi_dung",
    "binh_luan",
    "review",
    "review_text",
    "comment",
    "content",
    "text",
]

SENTIMENT_META = {
    "rat_tich_cuc": ("Rất tích cực", "very-positive"),
    "tich_cuc": ("Tích cực", "positive"),
    "trung_lap": ("Trung lập", "neutral"),
    "tieu_cuc": ("Tiêu cực", "negative"),
    "none": ("Không có", "none"),
}

IMPROVEMENT_SUGGESTIONS = {
    "Nhân sự / Dịch vụ": "Rà soát thái độ phục vụ, quy trình hỗ trợ khách và chất lượng hướng dẫn viên.",
    "Lịch trình / Di chuyển / Lưu trú": "Kiểm tra lại lịch trình, phương tiện di chuyển, khách sạn và điểm dừng nghỉ.",
    "Ăn uống / Giá cả": "Đánh giá lại chất lượng bữa ăn, mức giá tour và các chi phí phát sinh.",
    "Trải nghiệm / Điểm đến": "Xem lại điểm tham quan, thời lượng trải nghiệm và mức độ phù hợp với kỳ vọng khách hàng.",
}


PREDICTOR_CACHE = {}


def choose_user_model():
    if BEST_MODEL_PATH.exists():
        model_key = BEST_MODEL_PATH.read_text(encoding="utf-8").strip()
        if model_key in live_demo.MODEL_INFO and live_demo.available(model_key):
            return model_key

    if MODEL_COMPARISON_PATH.exists():
        try:
            comparison = pd.read_csv(MODEL_COMPARISON_PATH)
        except (OSError, ValueError, pd.errors.ParserError):
            comparison = pd.DataFrame()

        if "model_key" in comparison.columns:
            ready = comparison[
                comparison["model_key"].map(
                    lambda key: key in live_demo.MODEL_INFO
                    and live_demo.available(key)
                )
            ]
            for score_column in MODEL_SCORE_COLUMNS:
                if score_column not in ready.columns:
                    continue
                scored = ready.assign(
                    _score=pd.to_numeric(ready[score_column], errors="coerce")
                ).dropna(subset=["_score"])
                if not scored.empty:
                    return str(
                        scored.sort_values("_score", ascending=False).iloc[0][
                            "model_key"
                        ]
                    )

    return live_demo.choose_model()


def selected_model_note():
    if choose_user_model() is None:
        return "Chưa có mô hình sẵn sàng để phân tích bình luận"
    return "Hệ thống đã sẵn sàng phân tích bình luận"


def get_predictor():
    model_key = choose_user_model()
    if model_key is None:
        raise FileNotFoundError(
            "Chưa có mô hình phù hợp. Hãy chạy train_lr.py hoặc train_lstm.py trước."
        )
    if model_key not in PREDICTOR_CACHE:
        predictor, threshold = live_demo.load_predictor(model_key)
        PREDICTOR_CACHE[model_key] = (predictor, threshold)
    predictor, threshold = PREDICTOR_CACHE[model_key]
    return model_key, live_demo.MODEL_INFO[model_key][0], predictor, threshold


def sentiment_label(value):
    return SENTIMENT_META.get(value, (str(value), "neutral"))[0]


def sentiment_class(value):
    return SENTIMENT_META.get(value, (str(value), "neutral"))[1]


def predict_review(text):
    _, _, predictor, _ = get_predictor()
    clean = preprocess_text(text)
    if not clean:
        return []
    return predictor(text)


def detect_text_column(data, requested_column=""):
    if requested_column and requested_column in data.columns:
        return requested_column

    lowered = {str(column).strip().lower(): column for column in data.columns}
    for candidate in TEXT_COLUMN_CANDIDATES:
        if candidate in lowered:
            return lowered[candidate]

    text_columns = [
        column
        for column in data.columns
        if data[column].dtype == "object" or pd.api.types.is_string_dtype(data[column])
    ]
    if text_columns:
        return max(
            text_columns,
            key=lambda column: data[column].fillna("").astype(str).str.len().mean(),
        )
    raise ValueError("Không tìm thấy cột bình luận dạng chữ trong file.")


def read_uploaded_table(file_name, content):
    suffix = Path(file_name).suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        try:
            return pd.read_excel(BytesIO(content))
        except ImportError as error:
            raise ValueError(
                "File Excel cần thêm thư viện openpyxl. Bạn có thể lưu file thành CSV "
                "rồi upload lại."
            ) from error
    if suffix and suffix != ".csv":
        raise ValueError("Hiện demo ưu tiên file CSV. Hãy lưu dữ liệu dạng .csv.")

    last_error = None
    for encoding in ("utf-8-sig", "utf-8", "cp1258", "latin1"):
        try:
            return pd.read_csv(BytesIO(content), encoding=encoding)
        except UnicodeDecodeError as error:
            last_error = error
    raise ValueError("Không đọc được file CSV. Hãy kiểm tra lại mã hóa file.") from last_error


def analyze_table(data, text_column):
    rows = []
    long_rows = []
    sentiment_counts = {}
    aspect_counts = {}
    negative_by_aspect = {}

    for index, value in data[text_column].fillna("").astype(str).items():
        text = value.strip()
        predictions = predict_review(text)
        readable_pairs = []
        negative_pairs = []

        for item in predictions:
            aspect_name = live_demo.ASPECT_DISPLAY.get(item["aspect"], item["aspect"])
            sentiment_name = sentiment_label(item["sentiment"])
            pair = f"{aspect_name}: {sentiment_name}"
            readable_pairs.append(pair)
            sentiment_counts[sentiment_name] = sentiment_counts.get(sentiment_name, 0) + 1
            aspect_counts[aspect_name] = aspect_counts.get(aspect_name, 0) + 1
            if item["sentiment"] == "tieu_cuc":
                negative_pairs.append(pair)
                negative_by_aspect[aspect_name] = negative_by_aspect.get(aspect_name, 0) + 1
            long_rows.append(
                {
                    "stt": len(rows) + 1,
                    "noi_dung": text,
                    "khia_canh": aspect_name,
                    "cam_xuc": sentiment_name,
                }
            )

        if not predictions:
            long_rows.append(
                {
                    "stt": len(rows) + 1,
                    "noi_dung": text,
                    "khia_canh": "Không phát hiện",
                    "cam_xuc": "Không xác định",
                }
            )

        rows.append(
            {
                "stt": len(rows) + 1,
                "noi_dung": text,
                "so_khia_canh": len(predictions),
                "ket_qua": "; ".join(readable_pairs) if readable_pairs else "Không đủ nội dung",
                "can_luu_y": "; ".join(negative_pairs),
            }
        )

    return rows, long_rows, sentiment_counts, aspect_counts, negative_by_aspect


def save_export(rows):
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = EXPORT_DIR / "ket_qua_phan_tich_binh_luan.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "stt",
                "noi_dung",
                "khia_canh",
                "cam_xuc",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    return path


def parse_multipart(body, content_type):
    message = BytesParser(policy=policy.default).parsebytes(
        (
            f"Content-Type: {content_type}\r\n"
            "MIME-Version: 1.0\r\n\r\n"
        ).encode("utf-8")
        + body
    )
    fields = {}
    files = {}
    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        payload = part.get_payload(decode=True) or b""
        filename = part.get_filename()
        if filename:
            files[name] = {"filename": filename, "content": payload}
        else:
            charset = part.get_content_charset() or "utf-8"
            fields[name] = payload.decode(charset, errors="replace")
    return fields, files


def bar_chart(items, css_class="bar"):
    if not items:
        return "<p class='muted'>Chưa có dữ liệu.</p>"
    max_value = max(value for _, value in items) or 1
    html = []
    for label, value in items:
        width = max(5, value / max_value * 100)
        html.append(
            "<div class='bar-row'>"
            f"<span>{escape(str(label))}</span>"
            f"<strong>{value}</strong>"
            f"<div class='{css_class}' style='width:{width:.1f}%'></div>"
            "</div>"
        )
    return "".join(html)


def shorten_text(value, limit=180):
    text = " ".join(str(value).split())
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def repeated_issue_html(rows, negative_by_aspect):
    negative_rows = [row for row in rows if row["can_luu_y"]]
    repeated_items = [
        item
        for item in sorted(negative_by_aspect.items(), key=lambda item: item[1], reverse=True)
        if item[1] >= 2
    ]

    if not negative_rows:
        return (
            "<section class='panel priority-panel'>"
            "<h3>Vấn đề lặp lại cần ưu tiên</h3>"
            "<p class='muted'>Chưa có phản hồi tiêu cực để xác định vấn đề cần ưu tiên cải thiện.</p>"
            "</section>"
        )

    if not repeated_items:
        return (
            "<section class='panel priority-panel'>"
            "<h3>Vấn đề lặp lại cần ưu tiên</h3>"
            "<p class='muted'>Chưa có vấn đề tiêu cực nào xuất hiện từ 2 lần trở lên. "
            "Doanh nghiệp nên tiếp tục theo dõi thêm phản hồi mới.</p>"
            "</section>"
        )

    total_negative = len(negative_rows)
    cards = []
    for priority, (aspect, count) in enumerate(repeated_items, 1):
        share = count / total_negative * 100 if total_negative else 0
        level = "Cao" if priority == 1 or share >= 40 else "Trung bình"
        examples = [
            row
            for row in negative_rows
            if aspect in row["can_luu_y"]
        ][:3]
        example_html = "".join(
            "<li>"
            f"<strong>Dòng {row['stt']}:</strong> {escape(shorten_text(row['noi_dung']))}"
            "</li>"
            for row in examples
        )
        suggestion = IMPROVEMENT_SUGGESTIONS.get(
            aspect,
            "Tổng hợp lại các bình luận thuộc nhóm này để xác định nguyên nhân chính.",
        )
        cards.append(
            "<article class='priority-card'>"
            f"<div class='priority-rank'>Ưu tiên {priority}</div>"
            f"<h4>{escape(aspect)}</h4>"
            "<div class='priority-meta'>"
            f"<span>{count} lượt tiêu cực</span>"
            f"<span>{share:.1f}% bình luận cần lưu ý</span>"
            f"<span>Mức {escape(level)}</span>"
            "</div>"
            f"<p>{escape(suggestion)}</p>"
            "<ol class='issue-examples'>"
            + example_html
            + "</ol>"
            "</article>"
        )

    return (
        "<section class='panel priority-panel'>"
        "<h3>Vấn đề lặp lại cần ưu tiên</h3>"
        "<p class='muted'>Các nhóm dưới đây xuất hiện tiêu cực nhiều lần, giúp doanh nghiệp "
        "xác định điểm cần cải thiện trước và theo dõi lại trong các phản hồi sau.</p>"
        "<div class='priority-grid'>"
        + "".join(cards)
        + "</div>"
        "</section>"
    )


def single_result_html(text, results):
    if not text.strip():
        return "<div class='notice'>Bạn hãy nhập một bình luận trước khi phân tích.</div>"
    if not results:
        return "<div class='notice'>Bình luận chưa đủ nội dung để phân tích.</div>"

    cards = []
    for item in results:
        aspect_name = live_demo.ASPECT_DISPLAY.get(item["aspect"], item["aspect"])
        sent_class = sentiment_class(item["sentiment"])
        sent_label = sentiment_label(item["sentiment"])
        cards.append(
            "<article class='result-card'>"
            f"<div class='aspect'>{escape(aspect_name)}</div>"
            f"<span class='pill {sent_class}'>{escape(sent_label)}</span>"
            "</article>"
        )
    return "<section class='result-grid'>" + "".join(cards) + "</section>"


def table_preview(rows):
    if not rows:
        return ""
    body = []
    for row in rows:
        body.append(
            "<tr>"
            f"<td>{row['stt']}</td>"
            f"<td class='comment-cell'>{escape(row['noi_dung'])}</td>"
            f"<td>{escape(row['khia_canh'])}</td>"
            f"<td>{escape(row['cam_xuc'])}</td>"
            "</tr>"
        )
    return (
        "<div class='table-wrap'><table>"
        "<thead><tr><th>STT</th><th>Bình luận đầy đủ</th><th>Khía cạnh</th>"
        "<th>Cảm xúc</th></tr></thead>"
        "<tbody>"
        + "".join(body)
        + "</tbody></table></div>"
    )


def batch_result_html(rows, long_rows, sentiment_counts, aspect_counts, negative_by_aspect):
    export_path = save_export(long_rows)
    negative_rows = [row for row in rows if row["can_luu_y"]]
    detected_count = sum(row["so_khia_canh"] for row in rows)
    sentiment_items = sorted(sentiment_counts.items(), key=lambda item: item[1], reverse=True)
    aspect_items = sorted(aspect_counts.items(), key=lambda item: item[1], reverse=True)
    negative_items = sorted(negative_by_aspect.items(), key=lambda item: item[1], reverse=True)

    top_negative = "".join(
        "<li>"
        f"<strong>Dòng {row['stt']}:</strong> {escape(row['can_luu_y'])}<br>"
        f"<span>{escape(row['noi_dung'])}</span>"
        "</li>"
        for row in negative_rows[:8]
    )
    if not top_negative:
        top_negative = "<li>Chưa có bình luận tiêu cực nổi bật.</li>"

    return (
        "<section class='summary-grid'>"
        f"<article><span>Tổng bình luận</span><strong>{len(rows)}</strong></article>"
        f"<article><span>Lượt khía cạnh phát hiện</span><strong>{detected_count}</strong></article>"
        f"<article><span>Bình luận cần lưu ý</span><strong>{len(negative_rows)}</strong></article>"
        "</section>"
        "<section class='charts'>"
        "<article><h3>Cảm xúc tổng quan</h3>"
        + bar_chart(sentiment_items, "bar sentiment")
        + "</article>"
        "<article><h3>Khía cạnh được nhắc nhiều</h3>"
        + bar_chart(aspect_items)
        + "</article>"
        "<article><h3>Khía cạnh bị chê nhiều</h3>"
        + bar_chart(negative_items, "bar negative-bar")
        + "</article>"
        "</section>"
        + repeated_issue_html(rows, negative_by_aspect)
        + "<section class='panel'><h3>Top bình luận cần xem lại</h3><ol class='negative-list'>"
        + top_negative
        + "</ol></section>"
        f"<p><a class='download' href='/download?file={escape(export_path.name)}'>Tải kết quả CSV đầy đủ</a></p>"
        + table_preview(long_rows)
    )


def page(content="", single_text=SAMPLE_TEXT):
    model_note = selected_model_note()

    return f"""<!doctype html>
<html lang="vi">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Phân tích bình luận tour du lịch</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: #f4f7fb;
      color: #172033;
      font-family: Arial, Helvetica, sans-serif;
      line-height: 1.5;
    }}
    header {{
      background: linear-gradient(135deg, #0f766e, #2563eb);
      color: white;
      padding: 34px 24px;
    }}
    .wrap {{ max-width: 1120px; margin: 0 auto; }}
    h1 {{ margin: 0 0 8px; font-size: 30px; }}
    h2 {{ margin: 0 0 14px; font-size: 22px; }}
    h3 {{ margin: 0 0 12px; font-size: 17px; }}
    .subtitle {{ max-width: 760px; margin: 0; color: #e8f2ff; }}
    .status {{
      display: inline-block;
      margin-top: 18px;
      padding: 8px 12px;
      border-radius: 999px;
      background: rgba(255, 255, 255, 0.16);
      font-size: 14px;
    }}
    main {{ padding: 24px; }}
    .grid {{
      display: grid;
      grid-template-columns: minmax(0, 1fr) minmax(320px, 0.75fr);
      gap: 18px;
      align-items: start;
    }}
    .panel, .charts article, .summary-grid article {{
      background: white;
      border: 1px solid #dde5f0;
      border-radius: 8px;
      padding: 18px;
      box-shadow: 0 8px 24px rgba(15, 23, 42, 0.06);
    }}
    label {{ display: block; font-weight: 700; margin-bottom: 8px; }}
    textarea, input[type="text"], input[type="file"] {{
      width: 100%;
      border: 1px solid #cbd5e1;
      border-radius: 8px;
      padding: 12px;
      background: white;
      font: inherit;
    }}
    textarea {{ min-height: 150px; resize: vertical; }}
    .hint {{ color: #64748b; font-size: 14px; margin: 8px 0 14px; }}
    button, .download {{
      display: inline-block;
      border: 0;
      border-radius: 8px;
      background: #0f766e;
      color: white;
      padding: 11px 16px;
      font-weight: 700;
      text-decoration: none;
      cursor: pointer;
    }}
    button.secondary {{ background: #2563eb; }}
    .notice {{
      margin: 18px 0 0;
      padding: 13px 14px;
      border-radius: 8px;
      background: #fff7ed;
      border: 1px solid #fed7aa;
      color: #9a3412;
    }}
    .result-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
      gap: 12px;
      margin-top: 18px;
    }}
    .result-card {{
      border: 1px solid #dde5f0;
      border-radius: 8px;
      padding: 14px;
      background: #f8fafc;
    }}
    .aspect {{ font-weight: 800; margin-bottom: 10px; }}
    .pill {{
      display: inline-block;
      padding: 5px 9px;
      border-radius: 999px;
      font-size: 13px;
      font-weight: 800;
    }}
    .very-positive {{ background: #dcfce7; color: #166534; }}
    .positive {{ background: #ecfdf5; color: #047857; }}
    .neutral {{ background: #e0f2fe; color: #075985; }}
    .negative {{ background: #fee2e2; color: #b91c1c; }}
    .summary-grid {{
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 12px;
      margin: 18px 0;
    }}
    .summary-grid span {{ display: block; color: #64748b; }}
    .summary-grid strong {{ font-size: 28px; }}
    .charts {{
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 12px;
      margin: 18px 0;
    }}
    .bar-row {{
      position: relative;
      display: grid;
      grid-template-columns: 1fr auto;
      gap: 10px;
      padding: 8px 0 12px;
      border-bottom: 1px solid #eef2f7;
    }}
    .bar {{
      grid-column: 1 / -1;
      height: 8px;
      border-radius: 999px;
      background: #2563eb;
    }}
    .sentiment {{ background: #0f766e; }}
    .negative-bar {{ background: #dc2626; }}
    .negative-list {{ padding-left: 22px; }}
    .negative-list li {{ margin-bottom: 12px; }}
    .negative-list span {{ color: #475569; }}
    .priority-panel {{ margin-bottom: 18px; }}
    .priority-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
      gap: 12px;
      margin-top: 12px;
    }}
    .priority-card {{
      border: 1px solid #dde5f0;
      border-radius: 8px;
      background: #f8fafc;
      padding: 14px;
    }}
    .priority-card h4 {{ margin: 8px 0 10px; font-size: 16px; }}
    .priority-rank {{
      display: inline-block;
      padding: 4px 8px;
      border-radius: 999px;
      background: #fee2e2;
      color: #b91c1c;
      font-size: 12px;
      font-weight: 800;
    }}
    .priority-meta {{
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin-bottom: 10px;
    }}
    .priority-meta span {{
      border: 1px solid #cbd5e1;
      border-radius: 999px;
      padding: 3px 7px;
      background: white;
      color: #475569;
      font-size: 12px;
      font-weight: 700;
    }}
    .issue-examples {{ padding-left: 18px; margin-bottom: 0; }}
    .issue-examples li {{ margin-bottom: 8px; color: #475569; }}
    .table-wrap {{ overflow: auto; border: 1px solid #dde5f0; border-radius: 8px; }}
    table {{ width: 100%; border-collapse: collapse; background: white; min-width: 760px; }}
    th, td {{ padding: 10px; border-bottom: 1px solid #e2e8f0; text-align: left; vertical-align: top; }}
    th {{ background: #f8fafc; font-size: 14px; }}
    .comment-cell {{ min-width: 360px; white-space: pre-wrap; }}
    .muted {{ color: #64748b; }}
    .spacer {{ height: 18px; }}
    @media (max-width: 860px) {{
      .grid, .charts, .summary-grid {{ grid-template-columns: 1fr; }}
      main {{ padding: 16px; }}
      h1 {{ font-size: 25px; }}
    }}
  </style>
</head>
<body>
  <header>
    <div class="wrap">
      <h1>Hệ thống phân tích bình luận tour du lịch</h1>
      <p class="subtitle">Nhập một bình luận hoặc tải file CSV nhiều bình luận. Hệ thống sẽ tự phát hiện khách đang nói về khía cạnh nào và cảm xúc ra sao.</p>
      <span class="status">{escape(model_note)}</span>
    </div>
  </header>
  <main class="wrap">
    <section class="grid">
      <article class="panel">
        <h2>Phân tích một bình luận</h2>
        <form method="post" action="/analyze">
          <label for="review_text">Nội dung bình luận</label>
          <textarea id="review_text" name="review_text">{escape(single_text)}</textarea>
          <p class="hint">Ví dụ: khách khen hướng dẫn viên, chê lịch trình, hoặc nhận xét về ăn uống, giá cả, điểm đến.</p>
          <button type="submit">Phân tích bình luận</button>
        </form>
      </article>
      <article class="panel">
        <h2>Phân tích nhiều bình luận</h2>
        <form method="post" action="/batch" enctype="multipart/form-data">
          <label for="file">File CSV bình luận</label>
          <input id="file" name="file" type="file" accept=".csv,.xlsx,.xls" required>
          <p class="hint">Nếu để trống tên cột, hệ thống sẽ tự tìm cột giống “noi_dung_binh_luan”, “review”, “comment” hoặc cột chữ dài nhất.</p>
          <label for="column_name">Tên cột bình luận (không bắt buộc)</label>
          <input id="column_name" name="column_name" type="text" placeholder="Ví dụ: noi_dung_binh_luan">
          <div class="spacer"></div>
          <button class="secondary" type="submit">Phân tích file</button>
        </form>
      </article>
    </section>
    {content}
  </main>
</body>
</html>"""


class DemoHandler(BaseHTTPRequestHandler):
    server_version = "TourReviewDemo/1.0"

    def send_html(self, html, status=200):
        body = html.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self.send_html(page())
            return
        if parsed.path == "/download":
            params = parse_qs(parsed.query)
            file_name = Path(params.get("file", [""])[0]).name
            path = EXPORT_DIR / file_name
            if not path.exists() or path.parent != EXPORT_DIR:
                self.send_error(404, "Không tìm thấy file tải xuống.")
                return
            data = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/csv; charset=utf-8")
            self.send_header(
                "Content-Disposition",
                f'attachment; filename="{path.name}"',
            )
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        self.send_error(404, "Không tìm thấy trang.")

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        try:
            if self.path == "/analyze":
                self.handle_single(body)
            elif self.path == "/batch":
                self.handle_batch(body)
            else:
                self.send_error(404, "Không tìm thấy trang.")
        except Exception as error:
            content = f"<div class='notice'>Không thể xử lý: {escape(str(error))}</div>"
            self.send_html(page(content=content), status=400)

    def handle_single(self, body):
        fields = parse_qs(body.decode("utf-8", errors="replace"))
        text = fields.get("review_text", [""])[0]
        results = predict_review(text)
        content = (
            "<section class='panel' style='margin-top:18px'>"
            "<h2>Kết quả phân tích</h2>"
            f"<p class='muted'>{escape(text)}</p>"
            + single_result_html(text, results)
            + "</section>"
        )
        self.send_html(page(content=content, single_text=text))

    def handle_batch(self, body):
        content_type = self.headers.get("Content-Type", "")
        fields, files = parse_multipart(body, content_type)
        upload = files.get("file")
        if not upload or not upload["content"]:
            raise ValueError("Bạn chưa chọn file dữ liệu.")

        data = read_uploaded_table(upload["filename"], upload["content"])
        requested_column = fields.get("column_name", "").strip()
        text_column = detect_text_column(data, requested_column)
        rows, long_rows, sentiment_counts, aspect_counts, negative_by_aspect = analyze_table(
            data, text_column
        )
        content = (
            "<section class='panel' style='margin-top:18px'>"
            "<h2>Kết quả phân tích file</h2>"
            f"<p class='muted'>Đã đọc file <strong>{escape(upload['filename'])}</strong> "
            f"và dùng cột bình luận <strong>{escape(str(text_column))}</strong>.</p>"
            + batch_result_html(
                rows, long_rows, sentiment_counts, aspect_counts, negative_by_aspect
            )
            + "</section>"
        )
        self.send_html(page(content=content))


def main():
    parser = argparse.ArgumentParser(
        description="Web demo local cho hệ thống phân tích bình luận tour du lịch."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8501)
    args = parser.parse_args()

    address = (args.host, args.port)
    server = ThreadingHTTPServer(address, DemoHandler)

    def wait_for_enter_to_stop():
        try:
            input()
        except EOFError:
            return
        except KeyboardInterrupt:
            return
        server.shutdown()

    print(f"Web demo đang chạy tại http://{args.host}:{args.port}")
    print("Nhấn Enter để dừng.")
    threading.Thread(target=wait_for_enter_to_stop, daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.server_close()
        print("Đã dừng web demo.")


if __name__ == "__main__":
    main()
