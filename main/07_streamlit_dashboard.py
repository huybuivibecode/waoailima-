from __future__ import annotations

import os
import re
from collections import Counter
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pandas as pd
import plotly.express as px
import streamlit as st
from wordcloud import WordCloud

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models" / "output_06_phobert_sentiment"
LABEL_ORDER = ["negative", "neutral", "positive"]
LABEL_VI = {"negative": "Tiêu cực", "neutral": "Trung lập", "positive": "Tích cực"}
COLOR = {"negative": "#E45756", "neutral": "#A7A7A7", "positive": "#54A24B"}
STOP_WORDS = {"và", "là", "của", "có", "cho", "các", "một", "không", "được", "với", "này", "thì", "mình", "tôi", "bạn", "ai", "the", "to", "a", "in", "là", "rất", "cũng", "để", "những", "cái", "đang", "sẽ", "về", "đã", "nó", "đi", "còn"}


def load_local_env() -> None:
    """Nạp key từ main/.env mà không ghi key vào source code."""
    env_file = ROOT / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_local_env()


def extract_video_id(url: str) -> str | None:
    parsed = urlparse(url.strip())
    if parsed.netloc in {"youtu.be", "www.youtu.be"}:
        return parsed.path.strip("/").split("/")[0] or None
    value = parse_qs(parsed.query).get("v", [None])[0]
    if value:
        return value
    match = re.search(r"/(?:shorts|embed|live)/([\w-]{11})", parsed.path)
    return match.group(1) if match else None


def normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for column, default in {"comment_id": "", "comment": "", "source_platform": "unknown", "published_at": pd.NaT, "confidence": None}.items():
        if column not in df.columns:
            df[column] = default
    df["sentiment_label"] = df["sentiment_label"].astype(str).str.lower().str.strip()
    df = df[df["sentiment_label"].isin(LABEL_ORDER)]
    df["published_at"] = pd.to_datetime(df["published_at"], errors="coerce", utc=True)
    df["source_platform"] = df["source_platform"].astype(str).str.lower().str.strip()
    df["comment"] = df["comment"].fillna("").astype(str)
    return df


@st.cache_resource(show_spinner=False)
def load_phobert():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    import torch

    if not MODEL_DIR.exists():
        raise FileNotFoundError(f"Không tìm thấy PhoBERT đã train: {MODEL_DIR}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.eval()
    return tokenizer, model, torch


def load_segmenter():
    # VnCoreNLP cần Java và đường dẫn không dấu trên Windows.
    from py_vncorenlp import VnCoreNLP

    java_home = Path(os.environ.get("JAVA_HOME", r"C:\Program Files\Eclipse Adoptium\jdk-21.0.13.9-hotspot"))
    vncore_dir = Path(os.environ.get("VNCORENLP_DIR", r"C:\Users\Acer\vncorenlp"))
    if not (java_home / "bin" / "java.exe").exists() or not (vncore_dir / "VnCoreNLP-1.2.jar").exists():
        raise RuntimeError("Thiếu Java JDK hoặc VnCoreNLP. Hãy chạy setup của notebook 05 trước.")
    os.environ["JAVA_HOME"] = str(java_home)
    os.environ["PATH"] = str(java_home / "bin") + ";" + os.environ.get("PATH", "")
    return VnCoreNLP(annotators=["wseg"], save_dir=str(vncore_dir))


def predict_sentiment(comments: list[str]) -> tuple[list[str], list[float]]:
    tokenizer, model, torch = load_phobert()
    # VnCoreNLP/pyjnius có thể lỗi trên một số máy Windows do Cython hoặc Unicode.
    # Dashboard vẫn dự đoán bằng PhoBERT với văn bản gốc thay vì dừng toàn bộ luồng.
    try:
        segmenter = load_segmenter()
        segmented = []
        for text in comments:
            raw_text = str(text)
            try:
                segmented.append(" ".join(segmenter.word_segment(raw_text)))
            except Exception:
                segmented.append(raw_text)
    except Exception:
        segmented = [str(text) for text in comments]
    labels, confidence = [], []
    batch_size = 32
    for start in range(0, len(segmented), batch_size):
        encoded = tokenizer(segmented[start:start + batch_size], padding=True, truncation=True, max_length=128, return_tensors="pt")
        with torch.no_grad():
            probabilities = torch.softmax(model(**encoded).logits, dim=-1).cpu().numpy()
        for row in probabilities:
            index = int(row.argmax())
            labels.append(model.config.id2label.get(index, LABEL_ORDER[index]).lower())
            confidence.append(float(row[index]))
    return labels, confidence


def iter_youtube_comment_pages(url: str, api_key: str):
    from googleapiclient.discovery import build

    video_id = extract_video_id(url)
    if not video_id:
        raise ValueError("Không đọc được video_id từ link YouTube.")
    youtube = build("youtube", "v3", developerKey=api_key)
    video = youtube.videos().list(part="snippet,statistics", id=video_id).execute().get("items", [])
    if not video:
        raise ValueError("Không tìm thấy video hoặc video không công khai.")
    info = video[0]
    token = None
    while True:
        response = youtube.commentThreads().list(part="snippet,replies", videoId=video_id, maxResults=100, pageToken=token, textFormat="plainText").execute()
        rows = []
        for item in response.get("items", []):
            top = item["snippet"]["topLevelComment"]["snippet"]
            rows.append({"comment_id": item["snippet"]["topLevelComment"]["id"], "comment": top.get("textDisplay", ""), "source_platform": "youtube", "published_at": top.get("publishedAt"), "author": top.get("authorDisplayName", ""), "content_url": url, "video_title": info["snippet"].get("title", ""), "is_reply": False})
            for reply in item.get("replies", {}).get("comments", []):
                snip = reply["snippet"]
                rows.append({"comment_id": reply["id"], "comment": snip.get("textDisplay", ""), "source_platform": "youtube", "published_at": snip.get("publishedAt"), "author": snip.get("authorDisplayName", ""), "content_url": url, "video_title": info["snippet"].get("title", ""), "is_reply": True})
        yield pd.DataFrame(rows), info
        token = response.get("nextPageToken")
        if not token:
            break


def keywords(df: pd.DataFrame, sentiment: str) -> pd.DataFrame:
    text = " ".join(df.loc[df.sentiment_label == sentiment, "comment"].tolist()).lower()
    words = [w for w in re.findall(r"[\wÀ-ỹ_]{3,}", text) if w not in STOP_WORDS and not w.isdigit()]
    return pd.DataFrame(Counter(words).most_common(12), columns=["keyword", "count"])


def make_word_cloud(frame: pd.DataFrame) -> WordCloud | None:
    """Tạo word cloud tiếng Việt từ nội dung bình luận hiện có."""
    text = " ".join(frame["comment"].fillna("").astype(str)).lower()
    words = [word for word in re.findall(r"[\wÀ-ỹ_]{3,}", text) if word not in STOP_WORDS and not word.isdigit()]
    if not words:
        return None
    font = r"C:\Windows\Fonts\arial.ttf"
    options = {"width": 900, "height": 520, "background_color": "white", "colormap": "viridis", "max_words": 70, "collocations": False}
    if Path(font).exists():
        options["font_path"] = font
    return WordCloud(**options).generate(" ".join(words))


st.set_page_config(page_title="AI Sentiment Dashboard", page_icon="💬", layout="wide")
st.markdown(
    """<style>
    .block-container {padding-top: 2rem; padding-bottom: 2rem; max-width: 1450px;}
    div[data-testid="stMetric"] {background: #ffffff; border: 1px solid #e7ecf3; border-radius: 14px; padding: 14px 16px; box-shadow: 0 2px 8px rgba(31, 45, 61, .05);}
    div[data-testid="stTabs"] button {font-size: 1rem; font-weight: 600;}
    </style>""",
    unsafe_allow_html=True,
)
st.title("Dashboard phân tích cảm xúc về AI")
st.caption("Phân tích dữ liệu mới từ link YouTube bằng PhoBERT | Không dùng dữ liệu có sẵn")

with st.sidebar:
    st.header("Phân tích YouTube trực tiếp")
    youtube_urls = st.text_area("Link YouTube, mỗi dòng một link", height=140)
    youtube_api_key = st.text_input("YouTube Data API v3 key", type="password", value=os.getenv("YOUTUBE_API_KEY", ""))
    run = st.button("Cào và phân tích trực tiếp", type="primary")

if "live_data" not in st.session_state:
    st.session_state.live_data = pd.DataFrame()
if run:
    links = [url.strip() for url in youtube_urls.splitlines() if url.strip()]
    if not links or not youtube_api_key:
        st.sidebar.error("Nhập ít nhất một link YouTube và YouTube API key.")
    else:
        try:
            st.session_state.live_data = pd.DataFrame()
            status = st.empty(); preview = st.empty(); progress = st.progress(0)
            page_no = processed = 0
            for url_no, url in enumerate(links, start=1):
                for raw_page, _video in iter_youtube_comment_pages(url, youtube_api_key):
                    page_no += 1
                    status.info(f"Link {url_no}/{len(links)} | trang comment {page_no}: đang dự đoán PhoBERT...")
                    if not raw_page.empty:
                        labels, conf = predict_sentiment(raw_page.comment.tolist())
                        raw_page["sentiment_label"] = labels; raw_page["confidence"] = conf
                        st.session_state.live_data = normalize_dataframe(pd.concat([st.session_state.live_data, raw_page], ignore_index=True))
                    processed += len(raw_page)
                    progress.progress(min(0.95, 0.05 + page_no / (page_no + 3)))
                    preview.dataframe(st.session_state.live_data.tail(20), use_container_width=True, height=260)
            progress.progress(1.0)
            # Preview chỉ phục vụ theo dõi khi đang xử lý; ẩn đi để hiển thị dashboard gọn sau khi xong.
            preview.empty()
            progress.empty()
            status.success(f"Hoàn tất: đã cào và gắn nhãn {processed:,} comment bằng PhoBERT.")
        except Exception as error:
            st.error(str(error))

live = st.session_state.live_data
df = live.copy()
if df.empty:
    st.info("Nhập link YouTube và API key ở sidebar để lấy comment mới và phân tích bằng PhoBERT.")
    st.stop()

df["word_count"] = df["comment"].fillna("").astype(str).str.findall(r"\b\w+\b").str.len()
total = len(df); counts = df.sentiment_label.value_counts(); positive = counts.get("positive", 0); neutral = counts.get("neutral", 0); negative = counts.get("negative", 0)
average_words = df["word_count"].mean()
cols = st.columns(5)
for col, label, value in zip(cols, ["Tổng bình luận", "Tích cực", "Trung lập", "Tiêu cực", "Số từ trung bình"], [total, positive, neutral, negative, average_words]):
    ratio = "" if label in {"Tổng bình luận", "Số từ trung bình"} else f"{value / total:.1%}"
    value = f"{value:,.1f}" if label == "Số từ trung bình" else f"{value:,}"
    col.metric(label, value, ratio)

tab1, tab2, tab3 = st.tabs(["Tổng quan", "Phân tích cảm xúc", "Comment Explorer"])
with tab1:
    st.subheader("Bức tranh tổng quan")
    a, b, c = st.columns(3)
    overview = df.assign(sentiment=df["sentiment_label"].map(LABEL_VI))
    display_order = [LABEL_VI[label] for label in LABEL_ORDER]
    display_color = {LABEL_VI[label]: COLOR[label] for label in LABEL_ORDER}
    donut = px.pie(overview, names="sentiment", color="sentiment", category_orders={"sentiment": display_order}, color_discrete_map=display_color, hole=.58, title="Tỷ lệ cảm xúc")
    bar = px.bar(df.groupby("source_platform").size().reset_index(name="Số bình luận"), x="source_platform", y="Số bình luận", color="source_platform", title="Số bình luận theo nền tảng")
    a.plotly_chart(donut, use_container_width=True)
    b.plotly_chart(bar, use_container_width=True)
    cloud_filter = c.selectbox("Word Cloud", ["Tất cả"] + display_order, key="word_cloud_filter")
    cloud_data = df if cloud_filter == "Tất cả" else df[df["sentiment_label"] == next(label for label, vi in LABEL_VI.items() if vi == cloud_filter)]
    cloud = make_word_cloud(cloud_data)
    if cloud is None:
        c.info("Chưa đủ nội dung để tạo Word Cloud.")
    else:
        c.image(cloud.to_array(), caption=f"Word Cloud — {cloud_filter}", use_container_width=True)

with tab2:
    st.subheader("So sánh cảm xúc")
    platform = pd.crosstab(df.source_platform, df.sentiment_label, normalize="index").reindex(columns=LABEL_ORDER, fill_value=0).reset_index().melt(id_vars="source_platform", var_name="sentiment_label", value_name="ratio")
    platform["sentiment"] = platform["sentiment_label"].map(LABEL_VI)
    st.plotly_chart(px.bar(platform, x="source_platform", y="ratio", color="sentiment", barmode="stack", color_discrete_map=display_color, category_orders={"sentiment": display_order}, title="Tỷ lệ cảm xúc theo nền tảng", labels={"ratio":"Tỷ lệ", "source_platform":"Nền tảng", "sentiment":"Cảm xúc"}), use_container_width=True)
    dated = df.dropna(subset=["published_at"]).copy(); dated["day"] = dated.published_at.dt.date
    if not dated.empty:
        trend = dated.groupby(["day", "sentiment_label"]).size().reset_index(name="comments")
        trend["sentiment"] = trend["sentiment_label"].map(LABEL_VI)
        st.plotly_chart(px.line(trend, x="day", y="comments", color="sentiment", color_discrete_map=display_color, category_orders={"sentiment": display_order}, title="Xu hướng cảm xúc theo thời gian", labels={"day":"Ngày", "comments":"Số bình luận", "sentiment":"Cảm xúc"}), use_container_width=True)
        dated["month"] = dated.published_at.dt.to_period("M").astype(str)
        heat_sentiment = st.selectbox(
            "Cảm xúc hiển thị trên heatmap",
            LABEL_ORDER,
            format_func=lambda value: LABEL_VI[value],
            key="heatmap_sentiment",
        )
        heat_data = dated[dated.sentiment_label == heat_sentiment]
        heat = pd.crosstab(heat_data.source_platform, heat_data.month)
        if heat.empty:
            st.info(f"Chưa có bình luận {LABEL_VI[heat_sentiment].lower()} có thời gian để lập heatmap.")
        else:
            st.plotly_chart(
                px.imshow(
                    heat,
                    aspect="auto",
                    color_continuous_scale="Blues",
                    title=f"Phân bố {LABEL_VI[heat_sentiment].lower()} theo nền tảng và thời gian",
                    labels={"x": "Thời gian", "y": "Nền tảng", "color": "Số bình luận"},
                ),
                use_container_width=True,
            )
    keyword_cols = st.columns(3)
    for col, sentiment in zip(keyword_cols, LABEL_ORDER):
        key = keywords(df, sentiment)
        col.plotly_chart(px.bar(key, x="count", y="keyword", orientation="h", title=f"Từ khóa {LABEL_VI[sentiment]}").update_layout(yaxis={"categoryorder":"total ascending"}), use_container_width=True)
    if "topic" in df.columns and df.topic.notna().any():
        topic = pd.crosstab(df.topic, df.sentiment_label, normalize="index").reindex(columns=LABEL_ORDER, fill_value=0).reset_index().melt(id_vars="topic", var_name="sentiment_label", value_name="ratio")
        st.plotly_chart(px.bar(topic, x="topic", y="ratio", color="sentiment_label", barmode="stack", color_discrete_map=COLOR, title="Cảm xúc theo chủ đề AI"), use_container_width=True)

with tab3:
    f1, f2, f3, f4, f5 = st.columns(5)
    platforms = f1.multiselect("Nền tảng", sorted(df.source_platform.unique()), default=sorted(df.source_platform.unique()))
    sentiments = f2.multiselect("Cảm xúc", LABEL_ORDER, default=LABEL_ORDER, format_func=lambda x: LABEL_VI[x])
    min_conf = f3.slider("Confidence tối thiểu", 0.0, 1.0, 0.0, .05)
    query = f4.text_input("Tìm nội dung")
    valid_dates = df["published_at"].dropna() if "published_at" in df.columns else pd.Series(dtype="datetime64[ns]")
    if valid_dates.empty:
        date_range = None
        f5.caption("Không có thời gian")
    else:
        date_range = f5.date_input(
            "Khoảng thời gian",
            value=(valid_dates.min().date(), valid_dates.max().date()),
        )
    view = df[df.source_platform.isin(platforms) & df.sentiment_label.isin(sentiments)].copy()
    if "confidence" in view.columns: view = view[(view.confidence.isna()) | (view.confidence >= min_conf)]
    if date_range and len(date_range) == 2:
        # published_at được chuẩn hóa UTC; mốc lọc cũng phải có cùng timezone.
        start_date = pd.Timestamp(date_range[0], tz="UTC")
        end_date = pd.Timestamp(date_range[1], tz="UTC") + pd.Timedelta(days=1)
        view = view[(view.published_at.isna()) | ((view.published_at >= start_date) & (view.published_at < end_date))]
    if query: view = view[view.comment.str.contains(query, case=False, na=False)]
    st.dataframe(view[[c for c in ["source_platform", "published_at", "comment", "sentiment_label", "confidence", "content_url"] if c in view.columns]], use_container_width=True, height=460)
    st.download_button("Tải CSV kết quả", view.to_csv(index=False).encode("utf-8-sig"), "output_07_youtube_sentiment_results.csv", "text/csv")
