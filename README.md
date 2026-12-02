# Sentiment Lab

Bản nộp của hệ thống phân tích cảm xúc bình luận tiếng Việt về AI và việc làm.

## Thành phần

- `main/` chứa notebook trích xuất, lọc, gắn nhãn, làm sạch, huấn luyện PhoBERT và so sánh baseline. Tệp Streamlit lưu lại giao diện thử nghiệm.
- `backend/` chứa FastAPI, dự đoán PhoBERT, lấy bình luận YouTube, tiền xử lý PyVi và Word Cloud.
- `frontend/` chứa dashboard Next.js đang dùng để phân tích trực tiếp.
- `main/models/output_06_phobert_sentiment/` chứa cấu hình, tokenizer và trọng số PhoBERT cuối. Trọng số khoảng 540 MB và được theo dõi bằng Git LFS.

Bản nộp chỉ gồm mã nguồn, cấu hình và model cuối. Notebook đã được xóa đầu ra. Chạy lại các notebook cần có dữ liệu của từng bước và `MIRAI_API_KEY` cho các bước gọi DeepSeek. Chạy dashboard phân tích bình luận mới chỉ cần checkpoint và YouTube Data API v3 key.

## Chạy dashboard

Yêu cầu Python 3.11, Node.js và Git LFS. Sau khi clone repo, chạy `git lfs install` rồi `git lfs pull` để tải trọng số đầy đủ.

Trong terminal thứ nhất, cài dependencies, cung cấp `YOUTUBE_API_KEY` cho tiến trình FastAPI rồi khởi chạy backend.

```powershell
python -m pip install -r backend/requirements.txt
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Trên Windows, có thể lưu khóa vào Credential Manager bằng `python -m keyring set "Sentiment Lab" YOUTUBE_API_KEY`. Để giữ bước tách từ của mô hình khi suy luận, cài Java và [VnCoreNLP](https://github.com/vncorenlp/VnCoreNLP) rồi đặt `JAVA_HOME` và `VNCORENLP_DIR`.

Trong terminal thứ hai, chạy frontend.

```powershell
cd frontend
npm ci
npm run build
npm run start
```

Mở [dashboard](http://127.0.0.1:3000/) hoặc [tài liệu API](http://127.0.0.1:8000/docs). Nếu backend dùng địa chỉ khác, tạo `frontend/.env.local` từ `frontend/.env.example` và cập nhật `SENTIMENT_API_URL`.
