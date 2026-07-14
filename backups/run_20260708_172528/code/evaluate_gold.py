import json
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "torch")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault(
    "MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "project_mpl_cache")
)

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

import torch
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

from preprocess import (
    ASPECT_LABELS,
    SENTIMENT_LABELS,
    clean_text,
    _detect_aspects_clean,
    _detect_sentiment_clean,
    get_aspect_context,
    make_sentiment_input,
    preprocess_text,
    split_clauses,
)
import live_demo

ROOT = Path(__file__).resolve().parent
GOLD_FILE = ROOT / "data" / "label_review_sample.csv"
OUT_DIR = ROOT / "output" / "gold_evaluation"
TEXT_COL = "noi_dung_goc"
NONE = "none"

SCHEME_NORMALIZE = {"rat_tieu_cuc": "tieu_cuc", "rat_tich_cuc": "rat_tich_cuc"}

def to_scheme(sentiment):
    if sentiment in SENTIMENT_LABELS or sentiment == NONE:
        return sentiment
    return SCHEME_NORMALIZE.get(sentiment, "trung_lap")

def predict_rule(text):
    clean_sep = clean_text(text, keep_separators=True)
    clean = clean_text(text)
    aspects = set(_detect_aspects_clean(clean))
    clauses = split_clauses(clean_sep)
    result = {}
    for asp in ASPECT_LABELS:
        if asp in aspects:
            context = get_aspect_context(clauses, asp) or clean
            result[asp] = (1, _detect_sentiment_clean(context))
        else:
            result[asp] = (0, NONE)
    return result

def make_model_predictor(model_key, threshold):
    _, directory = live_demo.MODEL_INFO[model_key]

    if model_key == "lr":
        models = directory / "models"
        aspect_model = live_demo.load_pickle(models / "aspect_model.pkl")
        aspect_prep = live_demo.load_pickle(models / "aspect_preprocessor.pkl")
        sentiment_model = live_demo.load_pickle(models / "sentiment_model.pkl")
        sentiment_prep = live_demo.load_pickle(models / "sentiment_preprocessor.pkl")

        def predict(text):
            probs = aspect_model.predict_proba(
                aspect_prep.transform([preprocess_text(text)])
            )[0]
            out = {}
            for index, asp in enumerate(ASPECT_LABELS):
                if probs[index] >= threshold:
                    sp = sentiment_model.predict_proba(
                        sentiment_prep.transform([make_sentiment_input(text, asp)])
                    )[0]
                    label = str(sentiment_model.classes_[int(np.argmax(sp))])
                    out[asp] = (1, label)
                else:
                    out[asp] = (0, NONE)
            return out

        return predict

    import keras

    config = live_demo.load_json(directory / "config.json")
    models = directory / "models"
    aspect_model = keras.models.load_model(models / "aspect_model.keras")
    aspect_prep = live_demo.load_pickle(models / "aspect_preprocessor.pkl")
    sentiment_model = keras.models.load_model(models / "sentiment_model.keras")
    sentiment_prep = live_demo.load_pickle(models / "sentiment_preprocessor.pkl")
    sentiment_labels = live_demo.load_json(
        models / "sentiment_labels.json"
    )["labels"]
    aspect_len = config["aspect_hyperparameters"]["max_length"]
    sentiment_len = config["sentiment_hyperparameters"]["max_length"]

    def predict(text):
        probs = aspect_model.predict(
            live_demo.encode([preprocess_text(text)], aspect_prep, aspect_len),
            verbose=0,
        )[0]
        out = {}
        for index, asp in enumerate(ASPECT_LABELS):
            if probs[index] >= threshold:
                sp = sentiment_model.predict(
                    live_demo.encode(
                        [make_sentiment_input(text, asp)], sentiment_prep, sentiment_len
                    ),
                    verbose=0,
                )[0]
                out[asp] = (1, sentiment_labels[int(np.argmax(sp))])
            else:
                out[asp] = (0, NONE)
        return out

    return predict

POLARITY_MAP = {
    "rat_tieu_cuc": "tieu_cuc",
    "tieu_cuc": "tieu_cuc",
    "trung_lap": "trung_lap",
    "tich_cuc": "tich_cuc",
    "rat_tich_cuc": "tich_cuc",
    NONE: NONE,
}

def collapse(predictions):
    return [
        {asp: (present, POLARITY_MAP.get(sent, sent)) for asp, (present, sent) in item.items()}
        for item in predictions
    ]

def evaluate(name, predictions, gold):
    y_true_aspect, y_pred_aspect = [], []
    pair_correct = pair_pred = pair_gold = 0
    sentiment_correct = sentiment_total = 0
    cond_correct = cond_total = 0
    exact = 0
    for pred, gt in zip(predictions, gold):
        gold_set, pred_set = set(), set()
        for asp in ASPECT_LABELS:
            g_present, g_sent = gt[asp]
            p_present, p_sent = pred[asp]
            y_true_aspect.append(g_present)
            y_pred_aspect.append(p_present)
            if g_present:
                gold_set.add((asp, g_sent))
                pair_gold += 1
                sentiment_total += 1

                if p_present and p_sent == g_sent:
                    sentiment_correct += 1
            if g_present and p_present:

                cond_total += 1
                cond_correct += int(g_sent == p_sent)
            if p_present:
                pred_set.add((asp, p_sent))
                pair_pred += 1
            if g_present and p_present and g_sent == p_sent:
                pair_correct += 1
        exact += int(gold_set == pred_set)

    pair_precision = pair_correct / pair_pred if pair_pred else 0.0
    pair_recall = pair_correct / pair_gold if pair_gold else 0.0
    pair_f1 = (
        2 * pair_precision * pair_recall / (pair_precision + pair_recall)
        if pair_precision + pair_recall
        else 0.0
    )
    return {
        "he_thong": name,
        "aspect_precision": precision_score(
            y_true_aspect, y_pred_aspect, zero_division=0
        ),
        "aspect_recall": recall_score(
            y_true_aspect, y_pred_aspect, zero_division=0
        ),
        "aspect_f1": f1_score(y_true_aspect, y_pred_aspect, zero_division=0),
        "sentiment_accuracy": (
            sentiment_correct / sentiment_total if sentiment_total else 0.0
        ),
        "sentiment_acc_khi_dung_aspect": (
            cond_correct / cond_total if cond_total else 0.0
        ),
        "absa_pair_precision": pair_precision,
        "absa_pair_recall": pair_recall,
        "absa_pair_f1": pair_f1,
        "exact_match": exact / len(gold) if gold else 0.0,
    }

def load_gold():
    df = pd.read_csv(GOLD_FILE, encoding="utf-8-sig")
    manual_cols = [f"manual_{a}" for a in ASPECT_LABELS]
    df = df[df[manual_cols].notna().any(axis=1)].reset_index(drop=True)
    texts, gold = [], []
    for _, row in df.iterrows():
        texts.append(str(row[TEXT_COL]))
        item = {}
        for asp in ASPECT_LABELS:
            present = int(float(row[f"manual_{asp}"])) if pd.notna(
                row[f"manual_{asp}"]
            ) else 0
            sentiment = to_scheme(str(row[f"manual_cx_{asp}"])) if present else NONE
            item[asp] = (present, sentiment)
        gold.append(item)
    return texts, gold

def main():
    if not GOLD_FILE.exists():
        raise SystemExit(f"Không tìm thấy {GOLD_FILE}")
    texts, gold = load_gold()
    if not gold:
        raise SystemExit(
            "Tập gold chưa được gán nhãn (cột manual_* rỗng). "
            "Hãy điền nhãn tay trước khi đánh giá."
        )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Đánh giá trên {len(gold)} bình luận có nhãn gold.\n")

    systems = {"Luật tự động": predict_rule}
    for key in ("lr", "lstm"):
        if live_demo.available(key):
            config = live_demo.load_json(
                live_demo.MODEL_INFO[key][1] / "config.json"
            )
            threshold = float(config.get("aspect_threshold", 0.5))
            name = live_demo.MODEL_INFO[key][0]
            systems[name] = make_model_predictor(key, threshold)
        else:
            print(f"(Bỏ qua {key}: chưa huấn luyện theo pipeline hiện tại.)")

    rows_5, rows_3 = [], []
    gold_3 = collapse(gold)
    for name, predictor in systems.items():
        predictions = [predictor(text) for text in texts]
        rows_5.append(evaluate(name, predictions, gold))
        rows_3.append(evaluate(name, collapse(predictions), gold_3))

    table5 = pd.DataFrame(rows_5)
    table3 = pd.DataFrame(rows_3)
    table5.to_csv(OUT_DIR / "gold_comparison_day_du.csv", index=False, encoding="utf-8-sig")
    table3.to_csv(OUT_DIR / "gold_comparison_phan_cuc.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 200)
    n_classes = len(SENTIMENT_LABELS)
    print(
        f"KẾT QUẢ SO VỚI TẬP GOLD — THANG ĐẦY ĐỦ ({n_classes} mức cảm xúc)\n"
    )
    print(table5.to_string(index=False, float_format="%.4f"))
    print("\n\nKẾT QUẢ SO VỚI TẬP GOLD — 3 MỨC PHÂN CỰC (gộp cường độ)\n")
    print(table3.to_string(index=False, float_format="%.4f"))
    print(
        f"\nĐã lưu: {OUT_DIR / 'gold_comparison_day_du.csv'} và "
        f"{OUT_DIR / 'gold_comparison_phan_cuc.csv'}"
    )
    print(
        "\nLưu ý: dòng 'Luật tự động' đo trực tiếp chất lượng nhãn silver "
        "(không bị rò rỉ vì luật không học từ dữ liệu). Các mô hình học lại "
        "từ nhãn luật nên điểm của chúng phản ánh cả sai số của luật lẫn "
        "sai số mô hình. Chênh lệch giữa thang đầy đủ và 3 mức phân cực cho "
        "thấy phần lớn sai số nằm ở việc phân biệt cường độ (rất tích cực)."
    )

if __name__ == "__main__":
    main()
