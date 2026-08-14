# SumItUp

Multimodal AI summarizer: text, PDF (incl. scanned via OCR), audio, video, or a web link →
summary, generated Q&A, and RAG-based chat — via Groq's Llama 3.3 API.

## Project structure
```
sumitup/
├── app.py                   # Streamlit UI
├── summarizer/
│   ├── __init__.py
│   └── core.py               # all pipeline logic (ingestion, chunking, FAISS, Groq, RAG)
├── requirements.txt
├── .env.example
└── data/                     # created at runtime: embeddings/, summaries/, transcripts/
```

## 1. Local setup (VS Code)

1. Open this folder in VS Code.
2. Create a virtual environment:
   ```bash
   python -m venv venv
   # Windows: venv\Scripts\activate
   source venv/bin/activate
   ```
3. Install system dependencies (needed for PDF OCR, video transcription, audio):
   - **ffmpeg** (for moviepy/Whisper): `sudo apt install ffmpeg` / `brew install ffmpeg` / [Windows](https://ffmpeg.org/download.html)
   - **poppler** (for pdf2image OCR): `sudo apt install poppler-utils` / `brew install poppler`
   - **tesseract** (OCR engine): `sudo apt install tesseract-ocr` / `brew install tesseract`
4. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```
5. Copy `.env.example` to `.env` and add your [Groq API key](https://console.groq.com/keys):
   ```bash
   cp .env.example .env
   ```
6. Run it:
   ```bash
   streamlit run app.py
   ```
   Opens at `http://localhost:8501`.

## 2. What changed from the notebook

- Removed all Colab-only code (`drive.mount`, `google.colab.userdata`, `files.upload`) —
  replaced with `.env` config and Streamlit file uploaders.
- `get_doc_id` and `get_or_create_summary` were called in the notebook but never
  defined anywhere — added them (`core.py`) so caching actually works.
- Added `ingest_url()` using `trafilatura`, which was installed but unused in the notebook,
  to cover the "web links" input type mentioned in your project scope.
- Split scratch/debug/test cells out entirely; kept only the final working version of each
  function (e.g. the Groq-based `call_grok`, not the earlier x.ai one).
- Whisper/embedding models now load lazily on first use instead of at import time, so the
  app starts fast and only pays the cost for inputs you actually use.

## 3. Deploying so others can use it

**Note:** Whisper + moviepy (video/audio transcription) need ffmpeg installed at the OS level,
which free hosts don't always allow. If audio/video isn't essential for your public demo, the
easiest deploys are below; otherwise use Docker (Option C).

### Option A — Streamlit Community Cloud (free, easiest)
1. Push this folder to a GitHub repo.
2. Go to [share.streamlit.io](https://share.streamlit.io) → "New app" → pick the repo/`app.py`.
3. In the app's **Settings → Secrets**, add:
   ```
   GROQ_API_KEY = "your_key"
   ```
4. Add a `packages.txt` file (system packages, Streamlit Cloud reads this automatically):
   ```
   ffmpeg
   poppler-utils
   tesseract-ocr
   ```
5. Deploy — you get a public `*.streamlit.app` URL.

### Option B — Hugging Face Spaces (free, matches your other project's hosting)
1. Create a new Space → SDK: **Streamlit**.
2. Upload this folder's contents (or push via git).
3. Add `GROQ_API_KEY` under Space **Settings → Repository secrets**.
4. Add a `packages.txt` with the same three lines as above (HF Spaces also supports this).
5. The Space builds and serves automatically at `huggingface.co/spaces/<you>/<space>`.

### Option C — Docker (most reliable for audio/video, deploy anywhere: Render/Fly.io/EC2)
Add this `Dockerfile` to the project root:
```dockerfile
FROM python:3.11-slim
RUN apt-get update && apt-get install -y ffmpeg poppler-utils tesseract-ocr && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```
Build and run:
```bash
docker build -t sumitup .
docker run -p 8501:8501 --env-file .env sumitup
```
Then deploy the image to Render, Fly.io, Railway, or an EC2/VM instance — all take a
`Dockerfile` directly and let you set `GROQ_API_KEY` as an environment secret.

## Notes
- `data/` is a local cache (embeddings + summaries). On most free hosts this resets on
  redeploy/restart — fine for a demo, not for permanent storage. For persistence, point
  `SUMITUP_DATA_DIR` at a mounted volume or swap in cloud storage.
- Whisper's `base` model is the free-tier-friendly default; bump `WHISPER_MODEL_SIZE=small`
  in `.env` for better accuracy if your host has the memory for it.
