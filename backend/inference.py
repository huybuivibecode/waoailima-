import csv
import io
import logging
import os
from functools import lru_cache
from pathlib import Path
from threading import Lock
from time import perf_counter

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response
from pydantic import BaseModel, Field

from .analytics import MODEL_DIR
from .data import LABELS

router = APIRouter(prefix="/api")
logger = logging.getLogger(__name__)
inference_lock = Lock()


@lru_cache(maxsize=1)
def model_resources():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    import torch

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR, local_files_only=True)
    model.eval()
    labels = [model.config.id2label[index].lower() for index in range(model.config.num_labels)]
    if set(labels) != set(LABELS) or len(labels) != len(LABELS):
        raise RuntimeError("Nhãn checkpoint không khớp với cấu hình dashboard.")
    return tokenizer, model, torch, labels


@lru_cache(maxsize=1)
def segmenter():
    from py_vncorenlp import VnCoreNLP

    java = Path(os.environ.get("JAVA_HOME", r"C:\Program Files\Eclipse Adoptium\jdk-21.0.13.9-hotspot"))
    resources = Path(os.environ.get("VNCORENLP_DIR", str(Path.home() / "vncorenlp"))).resolve()
    if not (resources / "VnCoreNLP-1.2.jar").is_file():
        return None
    os.environ.setdefault("JAVA_HOME", str(java))
    cwd = Path.cwd()
    try:
        return VnCoreNLP(annotators=["wseg"], save_dir=str(resources))
    except Exception:
        logger.exception("VnCoreNLP initialization failed")
        return None
    finally:
        os.chdir(cwd)


def predict(texts: list[str]) -> list[dict]:
    if not (MODEL_DIR / "model.safetensors").is_file():
        raise HTTPException(503, "Chưa có checkpoint PhoBERT cục bộ.")
    with inference_lock:
        try:
            tokenizer, model, torch, labels = model_resources()
            rdr = segmenter()
            results = []
            for start in range(0, len(texts), 32):
                batch = texts[start:start + 32]
                started = perf_counter()
                processed = []
                methods = []
                for value in batch:
                    try:
                        segmented = " ".join(rdr.word_segment(value)) if rdr else ""
                    except Exception:
                        segmented = ""
                    processed.append(segmented or value)
                    methods.append("vncorenlp" if segmented else "raw_fallback")
                inputs = tokenizer(processed, padding=True, truncation=True, max_length=128, return_tensors="pt")
                with torch.inference_mode():
                    probabilities = torch.softmax(model(**inputs).logits, dim=-1).tolist()
                elapsed = (perf_counter() - started) * 1000
                for row, value, method in zip(probabilities, processed, methods):
                    index = max(range(len(row)), key=row.__getitem__)
                    results.append({
                        "predicted_label": labels[index],
                        "confidence": row[index],
                        "probabilities": dict(zip(labels, row)),
                        "processed_text": value,
                        "preprocessing": method,
                        "inference_time_ms": elapsed / len(batch),
                        "model_version": MODEL_DIR.name,
                    })
            return results
        except Exception as error:
            logger.exception("Local PhoBERT prediction failed")
            raise HTTPException(503, "PhoBERT chưa thể thực hiện dự đoán.") from error


class PredictionRequest(BaseModel):
    text: str = Field(min_length=1, max_length=10000)


@router.post("/predict")
def predict_one(body: PredictionRequest):
    if not body.text.strip():
        raise HTTPException(422, "Văn bản không được để trống.")
    return predict([body.text])[0]


@router.post("/predict/batch")
async def predict_csv(request: Request):
    from starlette.concurrency import run_in_threadpool

    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > 2_000_000:
            raise HTTPException(413, "CSV tối đa 2 MB.")
    try:
        reader = csv.DictReader(io.StringIO(body.decode("utf-8-sig")))
        column = next((name for name in ("text", "comment", "original_text") if name in (reader.fieldnames or [])), None)
        if column is None:
            raise HTTPException(422, "CSV cần cột text, comment hoặc original_text.")
        texts = []
        for row in reader:
            value = row.get(column)
            if len(texts) >= 500 or not value or not value.strip() or len(value) > 10000:
                raise HTTPException(422, "CSV cần 1–500 văn bản hợp lệ, mỗi văn bản tối đa 10.000 ký tự.")
            texts.append(value)
    except (UnicodeError, csv.Error) as error:
        raise HTTPException(422, "Hãy sử dụng CSV UTF-8 hợp lệ.") from error
    if not texts:
        raise HTTPException(422, "CSV chưa có văn bản.")
    predictions = await run_in_threadpool(predict, texts)
    output = io.StringIO()
    rows = []
    for original, result in zip(texts, predictions):
        probabilities = result.pop("probabilities")
        rows.append({"original_text": original, **result, **{f"{label}_probability": probabilities[label] for label in LABELS}})
    writer = csv.DictWriter(output, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return Response(
        output.getvalue().encode("utf-8-sig"),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="sentiment-predictions.csv"'},
    )
