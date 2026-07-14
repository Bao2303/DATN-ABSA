import argparse
import json
import os
import pickle
import sys
import tempfile
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

os.environ.setdefault(
    "MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "project_mpl_cache")
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    hamming_loss,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from preprocess import (
    ASPECT_LABELS,
    CLEAN_COL,
    CX_COLS,
    PREPROCESSING_VERSION,
    RAW_COL,
    SENTIMENT_LABELS,
    make_sentiment_input,
)

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "data_xu_ly_hoan_chinh.csv"
COMPARISON_DIR = ROOT / "output" / "comparison"
MODEL_INFO = {
    "lr": ("Logistic Regression", ROOT / "output/model_1_logistic_regression"),
    "lstm": ("BiLSTM", ROOT / "output/model_2_lstm"),
}
SENTIMENT_DISPLAY = {
    "tieu_cuc": "Tiêu cực",
    "trung_lap": "Trung lập",
    "tich_cuc": "Tích cực",
    "rat_tich_cuc": "Rất tích cực",
}

def save_json(data, path):
    Path(path).write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )

def save_pickle(data, path):
    with Path(path).open("wb") as file:
        pickle.dump(data, file)

def save_sentiment_confusion_matrix(actual, predicted, path, title):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    matrix = confusion_matrix(actual, predicted, labels=SENTIMENT_LABELS)
    labels = [SENTIMENT_DISPLAY.get(label, label) for label in SENTIMENT_LABELS]

    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        title=title,
        xlabel="Dự đoán",
        ylabel="Thực tế",
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
    )
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right", rotation_mode="anchor")
    threshold = matrix.max() / 2 if matrix.size and matrix.max() else 0
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            ax.text(
                col,
                row,
                str(matrix[row, col]),
                ha="center",
                va="center",
                color="white" if matrix[row, col] > threshold else "black",
            )
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)

def save_training_history(history, path, title):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    values = getattr(history, "history", history)
    if not values:
        return

    epochs = np.arange(1, len(next(iter(values.values()))) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    plots = [
        (axes[0], ("loss", "val_loss"), "Loss"),
        (axes[1], ("accuracy", "val_accuracy"), "Accuracy"),
    ]
    for axis, keys, label in plots:
        has_line = False
        for key in keys:
            if key in values:
                axis.plot(epochs, values[key], marker="o", label=key)
                has_line = True
        axis.set_title(label)
        axis.set_xlabel("Epoch")
        axis.grid(True, linestyle="--", alpha=0.35)
        if has_line:
            axis.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)

def load_dataset():
    if not DATA_FILE.exists():
        raise FileNotFoundError("Hãy chạy preprocess.py trước.")
    data = pd.read_csv(DATA_FILE, encoding="utf-8-sig")
    required = [CLEAN_COL, RAW_COL, *ASPECT_LABELS, *CX_COLS.values()]
    missing = [column for column in required if column not in data]
    if missing:
        raise ValueError(f"Dữ liệu thiếu cột: {missing}")
    data = data.copy()
    data["review_id"] = data.index
    data[CLEAN_COL] = data[CLEAN_COL].fillna("").astype(str).str.strip()
    data[RAW_COL] = data[RAW_COL].fillna("").astype(str).str.strip()
    data = data[data[CLEAN_COL] != ""].reset_index(drop=True)
    if data.empty:
        raise ValueError("Không có bình luận hợp lệ.")
    return data

def split_dataset(data):
    train_validation, test = train_test_split(
        data, test_size=0.1, random_state=42, shuffle=True
    )
    train, validation = train_test_split(
        train_validation, test_size=1 / 9, random_state=42, shuffle=True
    )
    return tuple(
        frame.reset_index(drop=True) for frame in (train, validation, test)
    )

def build_sentiment_data(data):
    rows = []
    for _, row in data.iterrows():
        for aspect in ASPECT_LABELS:
            sentiment = str(row[CX_COLS[aspect]])
            if int(row[aspect]) == 1 and sentiment in SENTIMENT_LABELS:
                rows.append(
                    {
                        "review_id": int(row["review_id"]),
                        CLEAN_COL: row[CLEAN_COL],
                        "aspect": aspect,
                        "sentiment": sentiment,
                        "model_input": make_sentiment_input(row[RAW_COL], aspect),
                    }
                )
    return pd.DataFrame(rows)

def choose_threshold(actual, probabilities):
    candidates = np.arange(0.30, 0.71, 0.05)
    scores = [
        (
            f1_score(
                actual,
                probabilities >= threshold,
                average="micro",
                zero_division=0,
            ),
            float(threshold),
        )
        for threshold in candidates
    ]
    return round(max(scores, key=lambda item: (item[0], -abs(item[1] - 0.5)))[1], 2)

def aspect_metrics(model_key, model_name, actual, predicted, threshold):
    return {
        "model_key": model_key,
        "model_name": model_name,
        "task": "aspect_multilabel",
        "test_reviews": len(actual),
        "accuracy": accuracy_score(actual, predicted),
        "precision": precision_score(
            actual, predicted, average="micro", zero_division=0
        ),
        "recall": recall_score(
            actual, predicted, average="micro", zero_division=0
        ),
        "f1_micro": f1_score(
            actual, predicted, average="micro", zero_division=0
        ),
        "f1_macro": f1_score(
            actual, predicted, average="macro", zero_division=0
        ),
        "hamming_loss": hamming_loss(actual, predicted),
        "threshold": threshold,
    }

def sentiment_metrics(model_key, model_name, actual, predicted):
    return {
        "model_key": model_key,
        "model_name": model_name,
        "task": "sentiment_by_aspect",
        "test_examples": len(actual),
        "accuracy": accuracy_score(actual, predicted),
        "precision": precision_score(
            actual, predicted, average="weighted", zero_division=0
        ),
        "recall": recall_score(
            actual, predicted, average="weighted", zero_division=0
        ),
        "f1_weighted": f1_score(
            actual, predicted, average="weighted", zero_division=0
        ),
        "f1_macro": f1_score(
            actual, predicted, average="macro", zero_division=0
        ),
    }

def save_aspect_predictions(test, actual, predicted, probabilities, path):
    rows = []
    for row_index, row in test.iterrows():
        item = {"review_id": int(row["review_id"]), CLEAN_COL: row[CLEAN_COL]}
        for aspect_index, aspect in enumerate(ASPECT_LABELS):
            item[f"{aspect}_actual"] = int(actual[row_index, aspect_index])
            item[f"{aspect}_predicted"] = int(predicted[row_index, aspect_index])
            item[f"{aspect}_probability"] = float(
                probabilities[row_index, aspect_index]
            )
        rows.append(item)
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")

def save_sentiment_predictions(data, actual, predicted, confidence, path):
    result = data[["review_id", CLEAN_COL, "aspect", "model_input"]].copy()
    result["sentiment_actual"] = actual
    result["sentiment_predicted"] = predicted
    result["confidence"] = confidence
    result.to_csv(path, index=False, encoding="utf-8-sig")

def evaluate_absa_pipeline(
    test,
    aspect_probabilities,
    threshold,
    sentiment_predictor,
    model_key,
    model_name,
    predictions_path,
    metrics_path,
):
    rows, inputs, positions = [], [], []
    for row_index, row in test.iterrows():
        for aspect_index, aspect in enumerate(ASPECT_LABELS):
            actual = int(row[aspect])
            probability = float(aspect_probabilities[row_index, aspect_index])
            predicted = int(probability >= threshold)
            rows.append(
                {
                    "review_id": int(row["review_id"]),
                    CLEAN_COL: row[CLEAN_COL],
                    "aspect": aspect,
                    "aspect_actual": actual,
                    "aspect_predicted": predicted,
                    "aspect_probability": probability,
                    "sentiment_actual": (
                        str(row[CX_COLS[aspect]]) if actual else "none"
                    ),
                    "sentiment_predicted": "none",
                    "sentiment_confidence": 0.0,
                }
            )
            if predicted:
                inputs.append(make_sentiment_input(row[RAW_COL], aspect))
                positions.append(len(rows) - 1)
    if inputs:
        labels, confidence = sentiment_predictor(inputs)
        for position, label, score in zip(positions, labels, confidence):
            rows[position]["sentiment_predicted"] = str(label)
            rows[position]["sentiment_confidence"] = float(score)

    result = pd.DataFrame(rows)
    result.to_csv(predictions_path, index=False, encoding="utf-8-sig")
    actual = result["aspect_actual"].astype(int)
    predicted = result["aspect_predicted"].astype(int)
    actual_mask, predicted_mask = actual.eq(1), predicted.eq(1)
    correct = (
        actual_mask
        & predicted_mask
        & result["sentiment_actual"].eq(result["sentiment_predicted"])
    )
    actual_count, predicted_count, correct_count = (
        int(actual_mask.sum()),
        int(predicted_mask.sum()),
        int(correct.sum()),
    )
    pair_precision = correct_count / predicted_count if predicted_count else 0
    pair_recall = correct_count / actual_count if actual_count else 0
    pair_f1 = (
        2 * pair_precision * pair_recall / (pair_precision + pair_recall)
        if pair_precision + pair_recall
        else 0
    )
    exact = []
    for _, group in result.groupby("review_id", sort=False):
        actual_set = set(
            group.loc[group["aspect_actual"] == 1, ["aspect", "sentiment_actual"]]
            .itertuples(index=False, name=None)
        )
        predicted_set = set(
            group.loc[
                group["aspect_predicted"] == 1,
                ["aspect", "sentiment_predicted"],
            ].itertuples(index=False, name=None)
        )
        exact.append(actual_set == predicted_set)
    metrics = {
        "model_key": model_key,
        "model_name": model_name,
        "task": "full_absa_pipeline",
        "test_reviews": result["review_id"].nunique(),
        "aspect_slots": len(result),
        "actual_aspect_count": actual_count,
        "predicted_aspect_count": predicted_count,
        "aspect_recall": recall_score(
            actual, predicted, zero_division=0
        ),
        "aspect_pipeline_precision": precision_score(
            actual, predicted, zero_division=0
        ),
        "aspect_pipeline_recall": recall_score(
            actual, predicted, zero_division=0
        ),
        "aspect_pipeline_f1": f1_score(actual, predicted, zero_division=0),
        "sentiment_accuracy_end_to_end": pair_recall,
        "absa_accuracy": pair_recall,
        "absa_pair_precision": pair_precision,
        "absa_pair_recall": pair_recall,
        "absa_pair_f1": pair_f1,
        "absa_exact_match_accuracy": float(np.mean(exact)),
        "sentiment_f1_weighted": f1_score(
            result.loc[actual_mask, "sentiment_actual"],
            result.loc[actual_mask, "sentiment_predicted"],
            labels=SENTIMENT_LABELS,
            average="weighted",
            zero_division=0,
        ),
    }
    pd.DataFrame([metrics]).to_csv(
        metrics_path, index=False, encoding="utf-8-sig"
    )
    return metrics

def load_completed(keys):
    models = {}
    for key in keys:
        name, directory = MODEL_INFO[key]
        path = directory / "config.json"
        if not path.exists():
            continue
        config = json.loads(path.read_text(encoding="utf-8"))
        if (
            config.get("status") == "completed"
            and config.get("preprocessing") == PREPROCESSING_VERSION
        ):
            models[key] = (name, directory)
    return models

def read_metrics(models, filename):
    rows = []
    for key, (name, directory) in models.items():
        path = directory / "metrics" / filename
        if path.exists():
            row = pd.read_csv(path).iloc[0].to_dict()
            row.update(model_key=key, model_name=name)
            rows.append(row)
    return pd.DataFrame(rows)

def save_test_set_check(models, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows, reference_ids = [], None
    for key, (name, directory) in models.items():
        predictions_path = directory / "predictions" / "aspect_predictions.csv"
        if not predictions_path.exists():
            rows.append(
                {
                    "model_key": key,
                    "model_name": name,
                    "same_test_set": False,
                    "test_reviews": 0,
                    "note": "Thiếu aspect_predictions.csv",
                }
            )
            continue
        ids = (
            pd.read_csv(predictions_path, encoding="utf-8-sig")["review_id"]
            .astype(int)
            .tolist()
        )
        if reference_ids is None:
            reference_ids = ids
            same, note = True, "Tập test tham chiếu"
        else:
            same = ids == reference_ids
            note = "Trùng với tập test tham chiếu" if same else "Khác tập test tham chiếu"
        rows.append(
            {
                "model_key": key,
                "model_name": name,
                "same_test_set": same,
                "test_reviews": len(ids),
                "note": note,
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")

def save_completed_confusion_matrices(models):
    for _, (name, directory) in models.items():
        predictions_path = directory / "predictions" / "sentiment_predictions.csv"
        if not predictions_path.exists():
            continue
        predictions = pd.read_csv(predictions_path, encoding="utf-8-sig")
        required = {"sentiment_actual", "sentiment_predicted"}
        if not required.issubset(predictions.columns):
            continue
        save_sentiment_confusion_matrix(
            predictions["sentiment_actual"],
            predictions["sentiment_predicted"],
            directory / "figures" / "sentiment_confusion_matrix.png",
            f"{name} - Ma trận nhầm lẫn cảm xúc",
        )

def main():
    parser = argparse.ArgumentParser(description="So sánh LR và BiLSTM.")
    parser.add_argument(
        "--models", nargs="+", choices=list(MODEL_INFO), default=list(MODEL_INFO)
    )
    models = load_completed(parser.parse_args().models)
    if not models:
        print("Chưa có mô hình phù hợp. Hãy huấn luyện lại mô hình.")
        return
    COMPARISON_DIR.mkdir(parents=True, exist_ok=True)
    aspect = read_metrics(models, "aspect_metrics.csv")
    sentiment = read_metrics(models, "sentiment_metrics.csv")
    absa = read_metrics(models, "absa_metrics.csv")
    for title, table in [
        ("NHẬN DIỆN KHÍA CẠNH", aspect),
        ("CẢM XÚC", sentiment),
        ("TOÀN BỘ PIPELINE ABSA", absa),
    ]:
        print(f"\n{title}\n{table.to_string(index=False, float_format='%.4f')}")
    aspect.to_csv(COMPARISON_DIR / "aspect_comparison.csv", index=False)
    sentiment.to_csv(COMPARISON_DIR / "sentiment_comparison.csv", index=False)
    absa.to_csv(COMPARISON_DIR / "absa_comparison.csv", index=False)
    save_test_set_check(models, COMPARISON_DIR / "test_set_check.csv")
    save_completed_confusion_matrices(models)
    summary = (
        aspect[["model_key", "model_name", "f1_micro"]]
        .rename(columns={"f1_micro": "aspect_f1_micro"})
        .merge(
            sentiment[["model_key", "f1_weighted"]].rename(
                columns={"f1_weighted": "sentiment_f1_weighted"}
            ),
            on="model_key",
        )
        .merge(absa[["model_key", "absa_pair_f1"]], on="model_key")
    )
    summary.to_csv(COMPARISON_DIR / "model_comparison.csv", index=False)
    best = summary.loc[summary["absa_pair_f1"].idxmax()]
    (COMPARISON_DIR / "best_model.txt").write_text(
        str(best["model_key"]), encoding="utf-8"
    )
    summary.set_index("model_name").plot.bar(
        y=["aspect_f1_micro", "sentiment_f1_weighted", "absa_pair_f1"],
        ylim=(0, 1.05),
        figsize=(9, 5),
        rot=0,
    )
    plt.tight_layout()
    plt.savefig(COMPARISON_DIR / "model_comparison.png", dpi=150)
    plt.close()
    print(f"\nMô hình tốt nhất: {best['model_name']}")

if __name__ == "__main__":
    main()
