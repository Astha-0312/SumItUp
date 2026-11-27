
import os
import tempfile
import traceback

import streamlit as st
from dotenv import load_dotenv

# ---------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------

load_dotenv()

st.set_page_config(
    page_title="SumItUp",
    page_icon="📄",
    layout="wide"
)


def get_config(key, default=None):
    """Read configuration from environment or Streamlit secrets."""

    value = os.environ.get(key)

    if value:
        return value

    try:
        return st.secrets.get(key, default)
    except Exception:
        return default


api_key = get_config("GROQ_API_KEY")
model_name = get_config(
    "GROQ_MODEL",
    "openai/gpt-oss-120b"
)

if not api_key:
    st.error(
        "GROQ_API_KEY is missing. Please configure it in "
        "Streamlit Cloud → App settings → Secrets."
    )
    st.stop()

# Make configuration available to core.py
os.environ["GROQ_API_KEY"] = api_key
os.environ["GROQ_MODEL"] = model_name

import core


# ---------------------------------------------------------
# 2. Application Header
# ---------------------------------------------------------

st.title("📄 SumItUp — Multimodal AI Summarizer")

st.caption(
    "Text, PDF, Audio, Video or Web Link → "
    "Summary, Q&A and AI Chat"
)

st.markdown("---")


# ---------------------------------------------------------
# 3. Session State
# ---------------------------------------------------------

if "doc" not in st.session_state:
    st.session_state.doc = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "last_error" not in st.session_state:
    st.session_state.last_error = None


# ---------------------------------------------------------
# 4. Tabs
# ---------------------------------------------------------

tab_input, tab_summary, tab_qa, tab_chat = st.tabs(
    [
        "📥 Input",
        "📝 Summary",
        "❓ Q&A",
        "💬 Chat"
    ]
)


# =========================================================
# INPUT TAB
# =========================================================

with tab_input:

    st.header("Upload or Enter Your Content")

    source_type = st.radio(
        "Choose input type",
        [
            "Text",
            "PDF",
            "Audio",
            "Video",
            "Web link"
        ],
        horizontal=True
    )

    raw_text = None

    # -----------------------------------------------------
    # TEXT INPUT
    # -----------------------------------------------------

    if source_type == "Text":

        raw_text = st.text_area(
            "Paste your text here",
            height=250,
            placeholder="Paste your document content..."
        )

    # -----------------------------------------------------
    # PDF INPUT
    # -----------------------------------------------------

    elif source_type == "PDF":

        uploaded = st.file_uploader(
            "Upload a PDF file",
            type=["pdf"],
            key="pdf_upload"
        )

        if uploaded:

            tmp_path = None

            try:
                with tempfile.NamedTemporaryFile(
                    suffix=".pdf",
                    delete=False
                ) as tmp:

                    tmp.write(uploaded.getvalue())
                    tmp_path = tmp.name

                with st.spinner(
                    "Extracting PDF text (OCR fallback if scanned)..."
                ):

                    raw_text = core.ingest_pdf(tmp_path)

                st.success("PDF text extracted successfully.")

            except Exception:
                st.error("PDF extraction failed.")
                st.code(traceback.format_exc())

            finally:
                if tmp_path and os.path.exists(tmp_path):
                    os.remove(tmp_path)

    # -----------------------------------------------------
    # AUDIO INPUT
    # -----------------------------------------------------

    elif source_type == "Audio":

        uploaded = st.file_uploader(
            "Upload an audio file",
            type=["mp3", "wav", "m4a", "flac"],
            key="audio_upload"
        )

        if uploaded:

            suffix = os.path.splitext(uploaded.name)[1]
            tmp_path = None

            try:
                with tempfile.NamedTemporaryFile(
                    suffix=suffix,
                    delete=False
                ) as tmp:

                    tmp.write(uploaded.getvalue())
                    tmp_path = tmp.name

                with st.spinner(
                    "Transcribing audio with Whisper..."
                ):

                    raw_text = core.ingest_audio(tmp_path)

                st.success("Audio transcription completed.")

            except Exception:
                st.error("Audio transcription failed.")
                st.code(traceback.format_exc())

            finally:
                if tmp_path and os.path.exists(tmp_path):
                    os.remove(tmp_path)

    # -----------------------------------------------------
    # VIDEO INPUT
    # -----------------------------------------------------

    elif source_type == "Video":

        uploaded = st.file_uploader(
            "Upload a video file",
            type=["mp4", "mov", "avi", "mkv"],
            key="video_upload"
        )

        if uploaded:

            suffix = os.path.splitext(uploaded.name)[1]
            tmp_path = None

            try:
                with tempfile.NamedTemporaryFile(
                    suffix=suffix,
                    delete=False
                ) as tmp:

                    tmp.write(uploaded.getvalue())
                    tmp_path = tmp.name

                with st.spinner(
                    "Extracting audio and transcribing video..."
                ):

                    raw_text = core.ingest_video(tmp_path)

                st.success("Video transcription completed.")

            except Exception:
                st.error("Video processing failed.")
                st.code(traceback.format_exc())

            finally:
                if tmp_path and os.path.exists(tmp_path):
                    os.remove(tmp_path)

    # -----------------------------------------------------
    # WEB LINK INPUT
    # -----------------------------------------------------

    elif source_type == "Web link":

        url = st.text_input(
            "Paste a webpage URL",
            placeholder="https://example.com/article"
        )

        if st.button("Fetch page"):

            if not url.strip():
                st.warning("Please enter a URL.")

            else:
                try:
                    with st.spinner(
                        "Fetching and extracting webpage content..."
                    ):

                        raw_text = core.ingest_url(url)

                    st.success("Webpage content extracted.")

                except Exception:
                    st.error("Webpage extraction failed.")
                    st.code(traceback.format_exc())

    # -----------------------------------------------------
    # TEXT PREVIEW
    # -----------------------------------------------------

    if raw_text:

        raw_text = raw_text.strip()

        st.subheader("Extracted Content Preview")

        st.text_area(
            "Preview",
            raw_text[:3000],
            height=180,
            disabled=True,
            key="content_preview"
        )

        st.caption(
            f"Total characters: {len(raw_text):,}"
        )

    # -----------------------------------------------------
    # DOCUMENT PROCESSING WITH DIAGNOSTICS
    # -----------------------------------------------------

    if raw_text:

        if st.button(
            "🚀 Process Document",
            type="primary",
            use_container_width=True
        ):

            try:

                st.session_state.last_error = None

                # STEP 1: Chunking
                with st.status(
                    "Processing document...",
                    expanded=True
                ) as status:

                    st.write("Step 1/5: Chunking text...")

                    chunks = core.chunk_text(raw_text)

                    if not chunks:
                        raise ValueError(
                            "No readable text chunks were generated."
                        )

                    st.write(
                        f"Created {len(chunks)} chunks."
                    )

                    # STEP 2: Load embedding model
                    st.write(
                        "Step 2/5: Loading SentenceTransformer..."
                    )

                    model = core.get_embed_model()

                    st.write(
                        "Embedding model loaded successfully."
                    )

                    # STEP 3: Generate embeddings
                    st.write(
                        "Step 3/5: Generating embeddings..."
                    )

                    embeddings = model.encode(
                        chunks,
                        show_progress_bar=False,
                        convert_to_numpy=True
                    )

                    import numpy as np
                    import faiss

                    embeddings = np.asarray(
                        embeddings,
                        dtype=np.float32
                    )

                    if embeddings.ndim != 2:
                        raise ValueError(
                            "Invalid embedding dimensions: "
                            f"{embeddings.shape}"
                        )

                    if not np.isfinite(embeddings).all():
                        raise ValueError(
                            "Embeddings contain invalid values."
                        )

                    st.write(
                        f"Embeddings generated: {embeddings.shape}"
                    )

                    # STEP 4: Build FAISS index
                    st.write(
                        "Step 4/5: Building FAISS index..."
                    )

                    index = faiss.IndexFlatL2(
                        embeddings.shape[1]
                    )

                    index.add(embeddings)

                    st.write(
                        f"FAISS index created: {index.ntotal} vectors."
                    )

                    # STEP 5: Save document
                    st.write(
                        "Step 5/5: Saving document index..."
                    )

                    doc_id = core.get_doc_id(raw_text)

                    core.save_index(
                        index,
                        chunks,
                        doc_id
                    )

                    st.session_state.doc = {
                        "index": index,
                        "chunks": chunks,
                        "doc_id": doc_id,
                        "raw_text": raw_text
                    }

                    st.session_state.chat_history = []

                    status.update(
                        label="Document processed successfully!",
                        state="complete",
                        expanded=False
                    )

                st.success(
                    f"Successfully processed document "
                    f"with {len(chunks)} chunks."
                )

                st.info(
                    "You can now generate a summary, "
                    "create questions or chat with your document."
                )

            except Exception:

                error_details = traceback.format_exc()

                st.session_state.last_error = error_details

                st.error(
                    "Document processing failed. "
                    "See the detailed error below."
                )

                st.code(
                    error_details,
                    language="text"
                )


# =========================================================
# SUMMARY TAB
# =========================================================

with tab_summary:

    st.header("📝 Document Summary")

    if not st.session_state.doc:

        st.info(
            "Please process a document in the Input tab first."
        )

    else:

        if st.button(
            "Generate Summary",
            type="primary"
        ):

            try:

                with st.spinner(
                    "Generating AI summary..."
                ):

                    summary = core.get_or_create_summary(
                        st.session_state.doc["raw_text"],
                        st.session_state.doc["chunks"],
                        st.session_state.doc["doc_id"]
                    )

                st.success("Summary generated successfully!")

                st.markdown(summary)

            except Exception:

                st.error("Summary generation failed.")

                st.code(
                    traceback.format_exc(),
                    language="text"
                )


# =========================================================
# Q&A TAB
# =========================================================

with tab_qa:

    st.header("❓ Generate Questions and Answers")

    if not st.session_state.doc:

        st.info(
            "Please process a document in the Input tab first."
        )

    else:

        num_q = st.slider(
            "Number of questions",
            min_value=3,
            max_value=10,
            value=5
        )

        if st.button(
            "Generate Q&A",
            type="primary"
        ):

            try:

                with st.spinner(
                    "Generating questions and answers..."
                ):

                    qa_pairs = core.generate_questions(
                        st.session_state.doc["raw_text"],
                        num_questions=num_q
                    )

                if not qa_pairs:
                    st.warning(
                        "No Q&A pairs were returned. "
                        "Try generating them again."
                    )

                for i, pair in enumerate(qa_pairs, 1):

                    with st.expander(
                        f"Q{i}: {pair['question']}"
                    ):

                        st.write(pair["answer"])

            except Exception:

                st.error("Q&A generation failed.")

                st.code(
                    traceback.format_exc(),
                    language="text"
                )


# =========================================================
# CHAT TAB
# =========================================================

with tab_chat:

    st.header("💬 Chat with Your Document")

    if not st.session_state.doc:

        st.info(
            "Please process a document in the Input tab first."
        )

    else:

        # Display previous messages
        for role, msg in st.session_state.chat_history:

            with st.chat_message(role):
                st.write(msg)

        query = st.chat_input(
            "Ask something about your document..."
        )

        if query:

            st.session_state.chat_history.append(
                ("user", query)
            )

            with st.chat_message("user"):
                st.write(query)

            with st.chat_message("assistant"):

                try:

                    with st.spinner(
                        "Searching document and generating answer..."
                    ):

                        answer = core.answer_question(
                            query,
                            st.session_state.doc["index"],
                            st.session_state.doc["chunks"]
                        )

                    st.write(answer)

                    st.session_state.chat_history.append(
                        ("assistant", answer)
                    )

                except Exception:

                    st.error("Unable to generate an answer.")

                    st.code(
                        traceback.format_exc(),
                        language="text"
                    )


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.title("📄 SumItUp")

    st.caption(
        "Multimodal AI Summarizer"
    )

    st.divider()

    st.subheader("Current Document")

    if st.session_state.doc:

        st.success("Document loaded")

        st.write(
            f"Chunks: {len(st.session_state.doc['chunks'])}"
        )

        st.write(
            f"Document ID: {st.session_state.doc['doc_id']}"
        )

        if st.button(
            "Clear Current Document",
            use_container_width=True
        ):

            st.session_state.doc = None
            st.session_state.chat_history = []
            st.session_state.last_error = None

            st.rerun()

    else:

        st.info("No document processed yet.")

    st.divider()

    st.caption(
        "Powered by Groq, Sentence Transformers, "
        "FAISS and Whisper."
    )
