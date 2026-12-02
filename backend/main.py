from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.responses import Response
import pandas as pd

from .data import DATASETS, LABELS, dataset_path, load_samples, records

app = FastAPI(title="Vietnamese Sentiment Dashboard")
Dataset = Literal["phobert", "collected"]
Label = Literal["negative", "neutral", "positive"]
Split = Literal["train", "validation", "test"]


def select_samples(
    dataset: Dataset = "phobert",
    label: Label | None = None,
    source: str | None = None,
    split: Split | None = None,
    q: Annotated[str, Query(max_length=300)] = "",
) -> pd.DataFrame:
    try:
        frame = load_samples(dataset)
    except FileNotFoundError:
        raise HTTPException(404, "Tập dữ liệu chưa có tệp nguồn.") from None
    for field, value in (("actual_label", label), ("source", source), ("dataset_split", split)):
        if value is not None:
            frame = frame[frame[field].eq(value)]
    if q.strip():
        frame = frame[frame.original_text.str.contains(q.strip(), case=False, regex=False, na=False)]
    return frame


Samples = Annotated[pd.DataFrame, Depends(select_samples)]


@app.get("/api/datasets")
def datasets():
    return [
        {"id": key, "filename": dataset_path(key).name, "available": dataset_path(key).is_file()}
        for key in DATASETS
    ]


def distribution(frame: pd.DataFrame) -> dict:
    return frame.actual_label.value_counts().reindex(LABELS, fill_value=0).to_dict()


@app.get("/api/datasets/statistics")
def statistics(frame: Samples):
    present = frame.original_text.fillna("").str.strip().ne("")
    lengths = frame.loc[present, "word_count"]
    return {
        "total": len(frame),
        "valid": int(present.sum()),
        "missing": int((~present).sum()),
        "duplicate_text": int(frame.loc[present, "original_text"].str.strip().duplicated().sum()),
        "mean_words": float(lengths.mean()) if not lengths.empty else None,
        "labels": distribution(frame),
        "splits": frame.dataset_split.value_counts().to_dict(),
        "sources": frame.source.value_counts().to_dict(),
    }


@app.get("/api/text-samples")
def text_samples(
    frame: Samples,
    page: Annotated[int, Query(ge=1)] = 1,
    limit: Annotated[int, Query(ge=1, le=100)] = 25,
    sort: Literal["word_count", "-word_count"] | None = None,
    export: Literal["csv"] | None = None,
):
    if sort:
        frame = frame.sort_values("word_count", ascending=sort == "word_count", kind="stable")
    if export:
        return Response(
            content=frame.to_csv(index=False).encode("utf-8-sig"),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="text-samples.csv"'},
        )
    start = (page - 1) * limit
    return {"total": len(frame), "page": page, "limit": limit, "items": records(frame.iloc[start:start + limit])}


@app.get("/api/sentiment/distribution")
def sentiment_distribution(frame: Samples):
    grouped = frame.groupby(["source", "actual_label"]).size().reset_index(name="count")
    lengths = []
    for label, group in frame.groupby("actual_label"):
        counts = group.word_count.dropna()
        if not counts.empty:
            lengths.append({"label": label, "summary": counts.quantile([0, .25, .5, .75, 1]).tolist()})
    return {"labels": distribution(frame), "by_source": records(grouped), "word_length_box": lengths, "confidence_histogram": None}


@app.get("/api/sentiment/trends")
def trends(frame: Samples):
    dated = frame.assign(day=frame.published_at.str.slice(0, 10))
    grouped = dated.groupby(["day", "actual_label"]).size().reset_index(name="count")
    return records(grouped)


from . import analytics  # noqa: E402 — routes depend on shared sample filters
from .inference import router as inference_router
from .youtube import router as youtube_router

app.include_router(inference_router)
app.include_router(youtube_router)
