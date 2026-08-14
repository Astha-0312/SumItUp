import os
import tempfile

import streamlit as st
from dotenv import load_dotenv

load_dotenv()  # reads GROQ_API_KEY etc. from a local .env file

import core  # noqa: E402

st.set_page_config(page_title="SumItUp", page_icon="📄", layout="wide")
st.title("📄 SumItUp — Multimodal AI Summarizer")
st.caption("Text, PDF, audio, video, or a web link → summary, Q&A, and chat.")

if not os.environ.get("GROQ_API_KEY"):
    st.error("GROQ_API_KEY is not set. Add it to a `.env` file (see `.env.example`) and restart.")
    st.stop()

if "doc" not in st.session_state:
    st.session_state.doc = None  # {"index":..., "chunks":..., "doc_id":..., "raw_text":...}
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

tab_input, tab_summary, tab_qa, tab_chat = st.tabs(
    ["📥 Input", "📝 Summary", "❓ Q&A", "💬 Chat"]
)

# --------------------------------------------------------------------------
# Input tab
# --------------------------------------------------------------------------
with tab_input:
    source_type = st.radio(
        "Choose input type", ["Text", "PDF", "Audio", "Video", "Web link"], horizontal=True
    )

    raw_text = None

    if source_type == "Text":
        raw_text = st.text_area("Paste your text here", height=250)

    elif source_type == "PDF":
        uploaded = st.file_uploader("Upload a PDF", type=["pdf"])
        if uploaded:
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                tmp.write(uploaded.read())
                tmp_path = tmp.name
            with st.spinner("Extracting text (OCR fallback if scanned)..."):
                raw_text = core.ingest_pdf(tmp_path)
            os.remove(tmp_path)

    elif source_type == "Audio":
        uploaded = st.file_uploader("Upload an audio file", type=["mp3", "wav", "m4a", "flac"])
        if uploaded:
            suffix = os.path.splitext(uploaded.name)[1]
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(uploaded.read())
                tmp_path = tmp.name
            with st.spinner("Transcribing with Whisper (first run downloads the model)..."):
                raw_text = core.ingest_audio(tmp_path)
            os.remove(tmp_path)

    elif source_type == "Video":
        uploaded = st.file_uploader("Upload a video file", type=["mp4", "mov", "avi", "mkv"])
        if uploaded:
            suffix = os.path.splitext(uploaded.name)[1]
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(uploaded.read())
                tmp_path = tmp.name
            with st.spinner("Extracting audio + transcribing (this can take a while)..."):
                raw_text = core.ingest_video(tmp_path)
            os.remove(tmp_path)

    elif source_type == "Web link":
        url = st.text_input("Paste a URL")
        if url and st.button("Fetch page"):
            with st.spinner("Fetching and extracting article text..."):
                raw_text = core.ingest_url(url)

    if raw_text:
        st.text_area("Preview of ingested text", raw_text[:2000], height=150, disabled=True)

    if raw_text and st.button("Process document", type="primary"):
        with st.spinner("Chunking + embedding..."):
            index, chunks, doc_id = core.process_document(raw_text)
        st.session_state.doc = {
            "index": index,
            "chunks": chunks,
            "doc_id": doc_id,
            "raw_text": raw_text,
        }
        st.session_state.chat_history = []
        st.success(f"Document processed ({len(chunks)} chunks). Check the other tabs.")

# --------------------------------------------------------------------------
# Summary tab
# --------------------------------------------------------------------------
with tab_summary:
    if not st.session_state.doc:
        st.info("Process a document in the Input tab first.")
    else:
        if st.button("Generate summary"):
            with st.spinner("Summarizing..."):
                summary = core.get_or_create_summary(
                    st.session_state.doc["raw_text"],
                    st.session_state.doc["chunks"],
                    st.session_state.doc["doc_id"],
                )
            st.markdown(summary)

# --------------------------------------------------------------------------
# Q&A tab
# --------------------------------------------------------------------------
with tab_qa:
    if not st.session_state.doc:
        st.info("Process a document in the Input tab first.")
    else:
        num_q = st.slider("Number of questions", 3, 10, 5)
        if st.button("Generate Q&A"):
            with st.spinner("Generating questions..."):
                qa_pairs = core.generate_questions(
                    st.session_state.doc["raw_text"], num_questions=num_q
                )
            for i, pair in enumerate(qa_pairs, 1):
                with st.expander(f"Q{i}: {pair['question']}"):
                    st.write(pair["answer"])

# --------------------------------------------------------------------------
# Chat tab
# --------------------------------------------------------------------------
with tab_chat:
    if not st.session_state.doc:
        st.info("Process a document in the Input tab first.")
    else:
        for role, msg in st.session_state.chat_history:
            with st.chat_message(role):
                st.write(msg)

        query = st.chat_input("Ask a question about the document")
        if query:
            st.session_state.chat_history.append(("user", query))
            with st.chat_message("user"):
                st.write(query)
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    answer = core.answer_question(
                        query, st.session_state.doc["index"], st.session_state.doc["chunks"]
                    )
                st.write(answer)
            st.session_state.chat_history.append(("assistant", answer))
