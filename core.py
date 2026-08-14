"""
Core pipeline for SumItUp: ingestion -> chunking -> embedding -> summarization -> RAG Q&A.
No Colab dependencies. Reads config from environment variables (.env).
"""
import os
import re
import time
import pickle
import hashlib
from pathlib import Path

import pdfplumber
import numpy as np
import faiss
import trafilatura
from sentence_transformers import SentenceTransformer
from groq import Groq

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
PROJECT_DIR = Path(os.environ.get("SUMITUP_DATA_DIR", "./data"))
for sub in ("transcripts", "embeddings", "summaries"):
    (PROJECT_DIR / sub).mkdir(parents=True, exist_ok=True)

GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")
WHISPER_MODEL_SIZE = os.environ.get("WHISPER_MODEL_SIZE", "base")

_groq_client = None
_embed_model = None
_whisper_model = None


def get_groq_client() -> Groq:
    global _groq_client
    if _groq_client is None:
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY not set. Add it to your .env file.")
        _groq_client = Groq(api_key=api_key)
    return _groq_client


def get_embed_model() -> SentenceTransformer:
    global _embed_model
    if _embed_model is None:
        _embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    return _embed_model


def get_whisper_model():
    """Loaded lazily -- only needed for audio/video ingestion."""
    global _whisper_model
    if _whisper_model is None:
        import whisper
        _whisper_model = whisper.load_model(WHISPER_MODEL_SIZE)
    return _whisper_model


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------
def ingest_text(raw_text: str) -> str:
    return raw_text.strip()


def ocr_pdf(file_path: str) -> str:
    import pytesseract
    from pdf2image import convert_from_path

    pages = convert_from_path(file_path)
    return "\n\n".join(pytesseract.image_to_string(p) for p in pages)


def ingest_pdf(file_path: str) -> str:
    """Extract text from PDF, falling back to OCR if no text layer is found."""
    text_parts = []
    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
    full_text = "\n\n".join(text_parts)

    if not full_text.strip():
        full_text = ocr_pdf(file_path)

    return full_text


def extract_audio_from_video(video_path: str, output_audio_path: str = "temp_audio.wav") -> str:
    from moviepy.editor import VideoFileClip

    clip = VideoFileClip(video_path)
    clip.audio.write_audiofile(output_audio_path, logger=None)
    clip.close()
    return output_audio_path


def transcribe_audio(audio_path: str, language: str | None = None) -> str:
    model = get_whisper_model()
    result = model.transcribe(audio_path, language=language)
    return result["text"].strip()


def ingest_video(video_path: str, language: str | None = None) -> str:
    audio_path = extract_audio_from_video(video_path)
    try:
        return transcribe_audio(audio_path, language=language)
    finally:
        if os.path.exists(audio_path):
            os.remove(audio_path)


def ingest_audio(audio_path: str, language: str | None = None) -> str:
    return transcribe_audio(audio_path, language=language)


def ingest_url(url: str) -> str:
    """Extract main article/body text from a web page."""
    downloaded = trafilatura.fetch_url(url)
    if not downloaded:
        raise ValueError(f"Could not fetch content from {url}")
    text = trafilatura.extract(downloaded)
    if not text:
        raise ValueError(f"Could not extract readable text from {url}")
    return text


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------
def chunk_text(text: str, chunk_size: int = 900, overlap: int = 180) -> list[str]:
    if not text or not text.strip():
        return []
    chunks = []
    start = 0
    text_len = len(text)
    while start < text_len:
        end = start + chunk_size
        chunk = text[start:end]
        if end < text_len:
            last_period = chunk.rfind(". ")
            last_newline = chunk.rfind("\n")
            break_point = max(last_period, last_newline)
            if break_point > chunk_size * 0.5:
                chunk = chunk[: break_point + 1]
                end = start + break_point + 1
        chunks.append(chunk.strip())
        start = end - overlap
    return [c for c in chunks if c]


# ---------------------------------------------------------------------------
# Embeddings + FAISS
# ---------------------------------------------------------------------------
def build_faiss_index(chunks: list[str]):
    embed_model = get_embed_model()
    embeddings = embed_model.encode(chunks, show_progress_bar=False, convert_to_numpy=True)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    return index, chunks


def retrieve_relevant_chunks(query: str, index, chunks: list[str], top_k: int = 3) -> list[str]:
    embed_model = get_embed_model()
    query_embedding = embed_model.encode([query], convert_to_numpy=True)
    _, indices = index.search(query_embedding, min(top_k, len(chunks)))
    return [chunks[i] for i in indices[0]]


def save_index(index, chunks, name: str):
    faiss.write_index(index, str(PROJECT_DIR / "embeddings" / f"{name}.index"))
    with open(PROJECT_DIR / "embeddings" / f"{name}_chunks.pkl", "wb") as f:
        pickle.dump(chunks, f)


def load_index(name: str):
    index = faiss.read_index(str(PROJECT_DIR / "embeddings" / f"{name}.index"))
    with open(PROJECT_DIR / "embeddings" / f"{name}_chunks.pkl", "rb") as f:
        chunks = pickle.load(f)
    return index, chunks


def get_doc_id(raw_text: str) -> str:
    """Stable content hash used as a cache key (this was missing in the notebook)."""
    return hashlib.md5(raw_text.encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Groq calls
# ---------------------------------------------------------------------------
def call_grok(prompt: str, system_prompt: str = "You are a helpful assistant.",
              max_tokens: int = 1000, max_retries: int = 3) -> str:
    client = get_groq_client()
    for attempt in range(max_retries):
        try:
            chat_completion = client.chat.completions.create(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
                model=GROQ_MODEL,
                max_tokens=max_tokens,
            )
            return chat_completion.choices[0].message.content
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                raise


def summarize_chunk(chunk: str) -> str:
    prompt = f"Summarize the key points of this text in 2-3 concise bullet points:\n\n{chunk}"
    return call_grok(prompt, max_tokens=300)


def summarize_document(chunks: list[str], batch_size: int = 8) -> str:
    if len(chunks) == 1:
        return call_grok(
            f"Summarize this text into clear, well-organized bullet points:\n\n{chunks[0]}",
            max_tokens=500,
        )

    chunk_summaries = [summarize_chunk(c) for c in chunks]

    if len(chunk_summaries) > batch_size:
        batched_summaries = []
        for i in range(0, len(chunk_summaries), batch_size):
            batch = chunk_summaries[i : i + batch_size]
            combined_batch = "\n\n".join(batch)
            batch_summary = call_grok(
                f"Combine these partial summaries into one concise set of bullet points:\n\n{combined_batch}",
                max_tokens=400,
            )
            batched_summaries.append(batch_summary)
        chunk_summaries = batched_summaries

    combined = "\n\n".join(chunk_summaries)
    final_prompt = (
        "Combine these partial summaries into one clear, well-organized set of "
        f"bullet points, removing redundancy:\n\n{combined}"
    )
    return call_grok(final_prompt, max_tokens=600)


def get_or_create_summary(raw_text: str, chunks: list[str], doc_id: str, force: bool = False) -> str:
    """Cache summaries to disk by doc_id (this was called but never defined in the notebook)."""
    summary_path = PROJECT_DIR / "summaries" / f"{doc_id}.txt"
    if not force and summary_path.exists():
        return summary_path.read_text(encoding="utf-8")
    summary = summarize_document(chunks)
    summary_path.write_text(summary, encoding="utf-8")
    return summary


def process_document(raw_text: str, force_reprocess: bool = False):
    """Chunk + embed + cache a document, returning (index, chunks, doc_id)."""
    doc_id = get_doc_id(raw_text)

    if not force_reprocess:
        index_path = PROJECT_DIR / "embeddings" / f"{doc_id}.index"
        if index_path.exists():
            try:
                index, chunks = load_index(doc_id)
                return index, chunks, doc_id
            except Exception:
                pass

    chunks = chunk_text(raw_text)
    index, chunks = build_faiss_index(chunks)
    save_index(index, chunks, doc_id)
    return index, chunks, doc_id


# ---------------------------------------------------------------------------
# Q&A generation + RAG chat
# ---------------------------------------------------------------------------
def parse_qa_response(response: str) -> list[dict]:
    pairs = []
    questions = re.findall(r"Q\d+:\s*(.+?)(?=\nA\d+:|$)", response, re.DOTALL)
    answers = re.findall(r"A\d+:\s*(.+?)(?=\nQ\d+:|$)", response, re.DOTALL)
    for q, a in zip(questions, answers):
        pairs.append({"question": q.strip(), "answer": a.strip()})
    return pairs


def generate_questions(text: str, num_questions: int = 5) -> list[dict]:
    prompt = f"""Based on the following content, generate {num_questions} insightful questions
that test understanding of the material, along with clear, accurate answers based only on
the content provided.

Format your response EXACTLY like this, with no extra text:
Q1: [question]
A1: [answer]
Q2: [question]
A2: [answer]
...

Content:
{text}
"""
    response = call_grok(prompt, max_tokens=800)
    return parse_qa_response(response)


def answer_question(query: str, index, chunks: list[str], top_k: int = 3) -> str:
    relevant_chunks = retrieve_relevant_chunks(query, index, chunks, top_k=top_k)
    context = "\n\n---\n\n".join(relevant_chunks)

    prompt = f"""Answer the following question based only on the provided context.
If the answer isn't in the context, say so clearly rather than guessing.

Context:
{context}

Question: {query}

Answer:"""
    return call_grok(prompt, max_tokens=400)
