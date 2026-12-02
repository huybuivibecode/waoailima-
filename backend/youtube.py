"""Stream newly fetched YouTube comments and local PhoBERT predictions."""

import asyncio
import json
import logging
import os
import re
from collections.abc import Iterator
from contextlib import suppress
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlencode, urlsplit
from urllib.request import Request, urlopen

import pandas as pd
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from starlette.concurrency import iterate_in_threadpool

from .analytics import frequencies, render_word_cloud
from .dashboard_text import dashboard_tokens
from .inference import predict

router = APIRouter(prefix="/api/youtube")
logger = logging.getLogger(__name__)
VIDEO_ID = re.compile(r"[a-zA-Z0-9_-]{11}")
KEYCHAIN_SERVICE = "Sentiment Lab"


class AnalysisRequest(BaseModel):
    links: list[str] = Field(min_length=1, max_length=20)
    comments_per_video: int = Field(default=300, ge=1, le=1000)


class CloudRequest(BaseModel):
    comments: list[str] = Field(min_length=1, max_length=20000)
    prepared: bool = False


def video_id(link: str) -> str | None:
    try:
        parsed = urlsplit(link.strip())
        parts = parsed.path.strip("/").split("/")
        if parsed.scheme not in {"http", "https"} or parsed.username is not None:
            return None
        if parsed.hostname in {"youtu.be", "www.youtu.be"} and len(parts) == 1:
            candidate = parts[0]
        elif parsed.hostname in {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com"}:
            if parts == ["watch"]:
                candidate = parse_qs(parsed.query).get("v", [""])[0]
            elif len(parts) == 2 and parts[0] in {"shorts", "live", "embed"}:
                candidate = parts[1]
            else:
                return None
        else:
            return None
    except ValueError:
        return None
    return candidate if VIDEO_ID.fullmatch(candidate) else None


def youtube_get(resource: str, api_key: str, **params) -> dict:
    req = Request(
        f"https://www.googleapis.com/youtube/v3/{resource}?{urlencode(params)}",
        headers={"X-Goog-Api-Key": api_key},
    )
    try:
        with urlopen(req, timeout=25) as response:
            return json.load(response)
    except HTTPError as error:
        try:
            payload = json.load(error)["error"]
            reasons = {item.get("reason") for item in payload.get("errors", []) + payload.get("details", [])}
        except (ValueError, KeyError, TypeError):
            reasons = set()
        if "commentsDisabled" in reasons:
            message = "Video đã tắt bình luận."
        elif reasons & {"quotaExceeded", "dailyLimitExceeded"} or error.code == 429:
            message = "YouTube Data API đã chạm giới hạn yêu cầu hoặc quota."
        elif "API_KEY_INVALID" in reasons or error.code == 401:
            message = "YouTube API key không hợp lệ."
        elif error.code == 403:
            message = "YouTube từ chối yêu cầu. Kiểm tra YouTube Data API v3 và giới hạn của API key."
        elif error.code == 404:
            message = "Video không tồn tại hoặc không truy cập được."
        else:
            message = f"YouTube Data API trả về HTTP {error.code}."
        raise RuntimeError(message) from None
    except (URLError, TimeoutError):
        raise RuntimeError("Không kết nối được YouTube Data API hoặc yêu cầu đã hết thời gian.") from None


def comment_pages(identifier: str, api_key: str, limit: int):
    token = None
    remaining = limit
    while remaining > 0:
        params = {"pageToken": token} if token else {}
        page = youtube_get(
            "commentThreads", api_key, part="snippet,replies", videoId=identifier,
            maxResults=min(100, remaining), textFormat="plainText", **params,
        )
        comments = []
        for thread in page.get("items", []):
            entries = [thread["snippet"]["topLevelComment"], *thread.get("replies", {}).get("comments", [])]
            for entry in entries:
                snippet = entry["snippet"]
                value = snippet.get("textDisplay", "").strip()
                if value:
                    comments.append({"id": entry["id"], "text": value, "published_at": snippet.get("publishedAt")})
        if comments:
            batch = comments[:remaining]
            remaining -= len(batch)
            yield batch
        token = page.get("nextPageToken")
        if not token:
            break


def event(kind: str, **data) -> str:
    return json.dumps({"type": kind, **data}, ensure_ascii=False) + "\n"


async def keep_stream_alive(events: Iterator[str], interval: float = 5):
    """Keep the frontend connection open while a sync operation is still running."""
    iterator = iterate_in_threadpool(events)
    pending = asyncio.ensure_future(anext(iterator))
    try:
        while True:
            finished, _ = await asyncio.wait({pending}, timeout=interval)
            if not finished:
                yield event("heartbeat")
                continue
            try:
                yield pending.result()
            except StopAsyncIteration:
                return
            pending = asyncio.ensure_future(anext(iterator))
    finally:
        if not pending.done():
            pending.cancel()
            with suppress(asyncio.CancelledError, StopAsyncIteration):
                await pending


def stream_predictions(identifiers: list[str], key: str, limit: int):

    for index, identifier in enumerate(identifiers, start=1):
        yield event("video", video_id=identifier, current=index, total=len(identifiers))
        try:
            info = youtube_get("videos", key, part="snippet", id=identifier).get("items", [])
            if not info:
                raise RuntimeError("Không đọc được thông tin video.")
            title = info[0]["snippet"]["title"]
            count = 0
            for comments in comment_pages(identifier, key, limit):
                for start in range(0, len(comments), 32):
                    batch = comments[start:start + 32]
                    results = predict([comment["text"] for comment in batch])
                    rows = [
                        {
                            **comment, "video_id": identifier, "video_title": title,
                            "label": result["predicted_label"], "confidence": result["confidence"],
                            "processed_text": result["processed_text"],
                            "analysis_text": " ".join(dashboard_tokens(comment["text"])),
                        }
                        for comment, result in zip(batch, results, strict=True)
                    ]
                    count += len(rows)
                    yield event("batch", rows=rows)
            if count == 0:
                yield event("notice", video_id=identifier, message="Video không có bình luận công khai để phân tích.")
        except (RuntimeError, HTTPException) as error:
            message = error.detail if isinstance(error, HTTPException) else str(error)
            yield event("error", video_id=identifier, message=message)
        except Exception:
            logger.exception("YouTube analysis failed for video %s", identifier)
            yield event("error", video_id=identifier, message="Xử lý bình luận gặp lỗi. Bạn có thể thử lại video này.")
    yield event("done")


@router.post("/analyze")
def analyze(body: AnalysisRequest):
    ids = []
    for index, link in enumerate(body.links, start=1):
        identifier = video_id(link)
        if identifier is None:
            raise HTTPException(422, f"Link YouTube ở dòng {index} không hợp lệ.")
        if identifier not in ids:
            ids.append(identifier)
    key = server_api_key()
    if not key:
        raise HTTPException(503, "Máy chủ chưa cấu hình YouTube Data API v3 key.")
    return StreamingResponse(
        keep_stream_alive(stream_predictions(ids, key, body.comments_per_video)),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


def server_api_key() -> str:
    configured = os.getenv("YOUTUBE_API_KEY", "").strip()
    if configured:
        return configured
    if os.name != "nt":
        return ""
    from keyring.backends.Windows import WinVaultKeyring

    return (WinVaultKeyring().get_password(KEYCHAIN_SERVICE, "YOUTUBE_API_KEY") or "").strip()


@router.post("/word-cloud")
def youtube_word_cloud(body: CloudRequest):
    texts = body.comments if body.prepared else [" ".join(dashboard_tokens(text)) for text in body.comments]
    frame = pd.DataFrame({"processed_text": texts, "original_text": texts})
    terms = frequencies(frame, size=1, limit=50, remove_stopwords=False, preserve_underscores=True)
    return render_word_cloud(terms)
