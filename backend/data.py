"""Map existing pipeline artifacts to dashboard records."""

import os
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("SENTIMENT_DATA_DIR", ROOT / "main" / "data")).resolve()
LABELS = ("negative", "neutral", "positive")
DATASETS = {
    "collected": "output_01_comments.csv",
    "phobert": "output_05_phobert_segmented.csv",
}


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, encoding="utf-8-sig", dtype={"comment_id": "string"})


def dataset_path(dataset: str) -> Path:
    path = DATA_DIR / DATASETS[dataset]
    parquet = path.with_suffix(".parquet")
    return path if path.exists() or not parquet.exists() else parquet


def load_samples(dataset: str) -> pd.DataFrame:
    raw = read_table(dataset_path(dataset))

    def column(name: str) -> pd.Series:
        if name in raw:
            return raw[name].astype("string")
        return pd.Series(pd.NA, index=raw.index, dtype="string")

    source = column("source_platform")
    identifiers = zip(source.fillna(""), column("comment_id").fillna(""))
    sample_ids = [
        str(uuid5(NAMESPACE_URL, f"sentiment/{dataset}/{platform}/{comment_id or index}"))
        for index, (platform, comment_id) in enumerate(identifiers)
    ]
    original = column("comment")
    label = column("sentiment_label").str.strip().str.lower()
    label = label.where(label.isin(LABELS))
    published = pd.to_datetime(column("published_at"), format="mixed", errors="coerce", utc=True)
    return pd.DataFrame({
        "sample_id": sample_ids,
        "comment_id": column("comment_id"),
        "original_text": original,
        "cleaned_text": column("comment_clean"),
        "processed_text": column("comment_segmented").combine_first(column("comment_clean")),
        "actual_label": label,
        "label_source": pd.Series("weak_label", index=raw.index).where(label.notna()),
        "source": source,
        "dataset_split": column("split").replace({"val": "validation", "valid": "validation"}),
        "published_at": published.dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "word_count": original.str.split().str.len(),
        "character_count": original.str.len(),
    })


def records(frame: pd.DataFrame) -> list[dict]:
    return frame.astype(object).where(frame.notna(), None).to_dict("records")
