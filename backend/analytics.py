import io
import json
import re
from collections import Counter
from pathlib import Path
from typing import Annotated

from fastapi import HTTPException, Query
from fastapi.responses import Response
import pandas as pd

from .data import DATA_DIR, LABELS, ROOT, load_samples, read_table, records
from .main import Samples, app, distribution

STOP_WORDS = set("và là của có cho các một được với này thì mình tôi bạn rất cũng để những cái đang sẽ về đã nó đi còn".split())
TOKEN_PATTERN = re.compile(r"[^\W\d_]+(?:_[^\W\d_]+)*", re.UNICODE)


def frequencies(frame: pd.DataFrame, size: int, limit: int, remove_stopwords: bool, *, preserve_underscores: bool = False):
    counts = Counter()
    for value in frame.processed_text.combine_first(frame.original_text).dropna():
        tokens = TOKEN_PATTERN.findall(value.lower())
        for start in range(len(tokens) - size + 1):
            phrase = tokens[start:start + size]
            if not remove_stopwords or all(token not in STOP_WORDS for token in phrase):
                term = " ".join(phrase)
                counts[term if preserve_underscores else term.replace("_", " ")] += 1
    return [{"term": term, "count": count} for term, count in counts.most_common(limit)]


@app.get("/api/text/word-frequency")
def word_frequency(frame: Samples, limit: Annotated[int, Query(ge=1, le=150)] = 30, remove_stopwords: bool = True):
    return frequencies(frame, 1, limit, remove_stopwords)


@app.get("/api/text/word-cloud")
def word_cloud(frame: Samples, limit: Annotated[int, Query(ge=1, le=150)] = 30, remove_stopwords: bool = True):
    return render_word_cloud(frequencies(frame, 1, limit, remove_stopwords))


def render_word_cloud(terms: list[dict]):
    from wordcloud import WordCloud

    if not terms:
        raise HTTPException(404, "Không có từ phù hợp để vẽ Word Cloud.")
    fonts = [
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ]
    font = next((str(path) for path in fonts if path.is_file()), None)
    cloud = WordCloud(
        width=1000, height=480, mode="RGBA", background_color=None, font_path=font,
        colormap="cividis", prefer_horizontal=0.95, random_state=42,
    ).generate_from_frequencies({item["term"]: item["count"] for item in terms})
    image = io.BytesIO()
    cloud.to_image().save(image, format="PNG")
    return Response(image.getvalue(), media_type="image/png")


@app.get("/api/text/ngrams")
def ngrams(
    frame: Samples,
    size: Annotated[int, Query(ge=1, le=3)] = 2,
    limit: Annotated[int, Query(ge=1, le=150)] = 30,
    remove_stopwords: bool = True,
):
    return frequencies(frame, size, limit, remove_stopwords)


@app.get("/api/text/lengths")
def text_lengths(frame: Samples):
    distributions = {}
    for kind, values in (
        ("words", frame.word_count),
        ("characters", frame.character_count),
        ("clean_characters", frame.cleaned_text.str.len()),
    ):
        counts = values.value_counts().sort_index().rename_axis("length").reset_index(name="count")
        distributions[kind] = records(counts)
    return distributions


def evaluation_rows() -> pd.DataFrame:
    path = DATA_DIR / "output_06_phobert_test_predictions.csv"
    columns = ["true_label", "predicted_label"]
    if not path.is_file():
        return pd.DataFrame(columns=columns)
    frame = read_table(path)
    return frame[frame.true_label.isin(LABELS) & frame.predicted_label.isin(LABELS)]


@app.get("/api/overview")
def overview(frame: Samples):
    from sklearn.metrics import f1_score

    evaluation = evaluation_rows()
    labels = distribution(frame)
    lengths = frame.word_count.value_counts().sort_index().rename_axis("words").reset_index(name="count")
    labeled = sum(labels.values())
    return {
        "total": len(frame),
        "labels": labels,
        "positive_ratio": labels["positive"] / labeled if labeled else None,
        "macro_f1": None if evaluation.empty else f1_score(
            evaluation.true_label, evaluation.predicted_label, labels=LABELS, average="macro", zero_division=0,
        ),
        "word_length_distribution": records(lengths),
    }


MODEL_ID = "phobert"
MODEL_DIR = ROOT / "main" / "models" / "output_06_phobert_sentiment"


def require_model(model_id: str) -> None:
    if model_id != MODEL_ID:
        raise HTTPException(404, "Không tìm thấy phiên bản mô hình.")


def evaluation(model_id: str) -> pd.DataFrame:
    require_model(model_id)
    return evaluation_rows()


@app.get("/api/models")
def models():
    return [{
        "id": MODEL_ID,
        "name": "PhoBERT",
        "version": MODEL_DIR.name,
        "checkpoint_available": (MODEL_DIR / "model.safetensors").is_file(),
    }]


@app.get("/api/models/{model_id}/performance")
def performance(model_id: str):
    report = classification_report(model_id)
    summary = report["report"]
    macro = summary.get("macro avg", {})
    return {
        "test_size": report["test_size"],
        "accuracy": summary.get("accuracy"),
        "macro_precision": macro.get("precision"),
        "macro_recall": macro.get("recall"),
        "macro_f1": macro.get("f1-score"),
        "weighted_f1": summary.get("weighted avg", {}).get("f1-score"),
        "test_loss": None,
        "roc": None,
        "precision_recall_curve": None,
    }


@app.get("/api/models/{model_id}/classification-report")
def classification_report(model_id: str):
    from sklearn.metrics import classification_report as build_report

    frame = evaluation(model_id)
    report = {} if frame.empty else build_report(
        frame.true_label, frame.predicted_label, labels=LABELS, output_dict=True, zero_division=0,
    )
    return {"report": report, "test_size": len(frame), "label_source": "weak_label"}


@app.get("/api/models/{model_id}/confusion-matrix")
def confusion_matrix(model_id: str):
    from sklearn.metrics import confusion_matrix as build_matrix

    frame = evaluation(model_id)
    matrix = None if frame.empty else build_matrix(frame.true_label, frame.predicted_label, labels=LABELS).tolist()
    return {"labels": LABELS, "matrix": matrix}


@app.get("/api/models/{model_id}/training-metrics")
def training_metrics(model_id: str):
    require_model(model_id)
    states = list(MODEL_DIR.glob("checkpoints/checkpoint-*/trainer_state.json"))
    if not states:
        return {"log_history": []}
    latest = max(states, key=lambda state: int(state.parent.name.rsplit("-", 1)[1]))
    log = json.loads(latest.read_text(encoding="utf-8")).get("log_history", [])
    return {"source": latest.parent.name, "log_history": log}


@app.get("/api/models/{model_id}/errors")
def errors(
    model_id: str,
    page: Annotated[int, Query(ge=1)] = 1,
    limit: Annotated[int, Query(ge=1, le=100)] = 25,
):
    frame = evaluation(model_id)
    incorrect = frame[frame.true_label.ne(frame.predicted_label)]
    pairs = incorrect.groupby(["true_label", "predicted_label"]).size().reset_index(name="count")
    start = (page - 1) * limit
    items = incorrect.iloc[start:start + limit].copy()
    if not items.empty:
        samples = load_samples("phobert")
        samples = samples[samples.dataset_split.eq("test")]
        lookup = samples.drop_duplicates("comment_id", keep=False)[["comment_id", "original_text"]]
        items = items.merge(lookup, on="comment_id", how="left", validate="many_to_one")
        items = items.rename(columns={"comment_segmented": "processed_text"})
        items["confidence"] = None
    lengths = frame.get("comment_segmented", pd.Series(dtype="string")).str.split().str.len()
    correct_lengths = lengths.drop(index=incorrect.index, errors="ignore").dropna()
    incorrect_lengths = lengths.reindex(incorrect.index).dropna()
    return {
        "evaluated": len(frame),
        "total": len(incorrect),
        "error_rate": len(incorrect) / len(frame) if not frame.empty else None,
        "pairs": records(pairs),
        "mean_processed_words_correct": float(correct_lengths.mean()) if not correct_lengths.empty else None,
        "mean_processed_words_incorrect": float(incorrect_lengths.mean()) if not incorrect_lengths.empty else None,
        "confidence_available": False,
        "items": records(items),
    }
