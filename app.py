import os
import re
import hashlib
from typing import List, Dict, Tuple

import faiss
import numpy as np
import streamlit as st
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


# -------------------------------------------------------------------
# Page setup and visual styling
# -------------------------------------------------------------------
st.set_page_config(
    page_title="DocuMind AI | Chat with your PDFs",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    .stApp {
        background:
          radial-gradient(circle at 8% 4%, rgba(31, 196, 170, .15), transparent 28%),
          radial-gradient(circle at 92% 12%, rgba(115, 91, 255, .15), transparent 30%),
          linear-gradient(135deg, #081225 0%, #101a35 55%, #0b2230 100%);
        color: #f5f7ff;
    }
    [data-testid="stHeader"] { background: rgba(0,0,0,0); }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #101a31 0%, #111d38 100%);
        border-right: 1px solid rgba(255,255,255,.09);
    }
    [data-testid="stSidebar"] * { color: #eef2ff; }
    .hero {
        padding: 1.7rem 1.9rem;
        border: 1px solid rgba(255,255,255,.15);
        border-radius: 24px;
        background: linear-gradient(120deg, rgba(25,190,166,.20), rgba(112,91,255,.20));
        box-shadow: 0 18px 55px rgba(0,0,0,.22);
        animation: rise .7s ease-out both;
        margin-bottom: 1.2rem;
    }
    .hero h1 { font-size: clamp(2rem, 4vw, 3.1rem); margin: 0; color: #fff; font-weight: 800; }
    .hero p { color: #d7e4f7; font-size: 1.02rem; margin: .45rem 0 0; }
    .eyebrow {
        color: #7cebd8; font-weight: 800; letter-spacing: .16em;
        text-transform: uppercase; font-size: .72rem; margin-bottom: .5rem;
    }
    .metric-card {
        padding: 1rem 1.1rem; border-radius: 17px;
        background: rgba(255,255,255,.07);
        border: 1px solid rgba(255,255,255,.12);
    }
    .metric-label { color: #aebbd4; font-size: .82rem; }
    .metric-value { color: #fff; font-size: 1.45rem; font-weight: 800; }
    .hint {
        border-left: 3px solid #36d6bd; background: rgba(54,214,189,.09);
        padding: .8rem 1rem; border-radius: 8px; color: #dce9f8;
    }
    .stButton > button {
        border: 0; border-radius: 12px; font-weight: 700;
        background: linear-gradient(100deg, #19bfa8, #7161f4);
        color: white; padding: .62rem 1rem;
        transition: transform .18s ease, filter .18s ease;
    }
    .stButton > button:hover { transform: translateY(-2px); filter: brightness(1.12); color: white; }
    .stDownloadButton > button { border-radius: 10px; }
    div[data-testid="stChatMessage"] {
        background: rgba(255,255,255,.055);
        border: 1px solid rgba(255,255,255,.08);
        border-radius: 16px; padding: .5rem .8rem;
    }
    .small-muted { color: #aebbd4; font-size: .82rem; }
    @keyframes rise {
      from { opacity: 0; transform: translateY(12px); }
      to { opacity: 1; transform: translateY(0); }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -------------------------------------------------------------------
# Session state
# -------------------------------------------------------------------
for key, default in {
    "chunks": [],
    "faiss_index": None,
    "indexed_files": [],
    "chat_history": [],
    "index_fingerprint": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


# -------------------------------------------------------------------
# Models and PDF processing
# -------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the open-source embedding model...")
def load_embedding_model(model_name: str):
    return SentenceTransformer(model_name)


def extract_pdf_pages(uploaded_files) -> List[Dict]:
    pages = []
    for uploaded_file in uploaded_files:
        try:
            reader = PdfReader(uploaded_file)
            for page_number, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                text = re.sub(r"\s+", " ", text).strip()
                if text:
                    pages.append({
                        "text": text,
                        "source": uploaded_file.name,
                        "page": page_number,
                    })
        except Exception as exc:
            st.warning(f"Could not read **{uploaded_file.name}**: {exc}")
    return pages


def split_into_chunks(pages: List[Dict], chunk_size: int, overlap: int) -> List[Dict]:
    chunks = []
    for page in pages:
        text = page["text"]
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append({
                    "text": chunk_text,
                    "source": page["source"],
                    "page": page["page"],
                })
            if end >= len(text):
                break
            start = max(0, end - overlap)
    return chunks


def build_vector_index(chunks: List[Dict], embedding_model: SentenceTransformer):
    texts = [item["text"] for item in chunks]
    vectors = embedding_model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    vectors = np.asarray(vectors, dtype=np.float32)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def retrieve_relevant_chunks(
    question: str,
    embedding_model: SentenceTransformer,
    index,
    chunks: List[Dict],
    top_k: int,
) -> List[Tuple[float, Dict]]:
    query_vector = embedding_model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    query_vector = np.asarray(query_vector, dtype=np.float32)
    scores, indices = index.search(query_vector, min(top_k, len(chunks)))
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx >= 0:
            results.append((float(score), chunks[int(idx)]))
    return results


def make_context(results: List[Tuple[float, Dict]]) -> str:
    sections = []
    for i, (score, item) in enumerate(results, start=1):
        sections.append(
            f"[Source {i}: {item['source']}, page {item['page']}, similarity {score:.3f}]\n"
            f"{item['text']}"
        )
    return "\n\n".join(sections)


def ask_groq(api_key: str, model_name: str, question: str, context: str) -> str:
    client = Groq(api_key=api_key)
    system_prompt = """You are a careful PDF research assistant.
Answer the user's question using only the supplied document excerpts.
If the excerpts do not contain the answer, clearly say that the uploaded PDF(s)
do not provide enough information. Do not invent facts or citations.
Cite supporting material inline using [Source 1], [Source 2], etc.
You may explain or summarize the source material, but distinguish any inference
from what the document explicitly states."""
    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": (
                    f"DOCUMENT EXCERPTS:\n{context}\n\n"
                    f"USER QUESTION:\n{question}\n\n"
                    "Give a clear, structured answer and cite the relevant source labels."
                ),
            },
        ],
        temperature=0.2,
        max_tokens=1800,
    )
    return response.choices[0].message.content or "The model returned an empty response."


# -------------------------------------------------------------------
# Sidebar
# -------------------------------------------------------------------
with st.sidebar:
    st.markdown("## ⚙️ Workspace settings")
    st.markdown("### 🔑 Groq API")
    saved_key = ""
    try:
        saved_key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        pass
    saved_key = saved_key or os.getenv("GROQ_API_KEY", "")
    api_key = st.text_input(
        "Groq API key",
        value=saved_key,
        type="password",
        placeholder="Paste your Groq API key",
        help="You can save a default key in Streamlit Secrets. A user can enter their own key here.",
    )
    st.caption("Your key is used for this session. Do not paste it into GitHub or share it.")

    st.markdown("### 🧠 Chat model")
    model_name = st.text_input(
        "Groq model ID",
        value="openai/gpt-oss-20b",
        help="Enter an active model ID from the Groq model catalogue.",
    )
    st.markdown(
        '<div class="small-muted">Suggested starting point: <b>openai/gpt-oss-20b</b>. '
        'Model availability and limits depend on your Groq account.</div>',
        unsafe_allow_html=True,
    )

    st.divider()
    st.markdown("### 🧩 Document settings")
    embedding_name = st.selectbox(
        "Open-source embedding model",
        ["sentence-transformers/all-MiniLM-L6-v2"],
        help="This model runs in the app and creates document/query embeddings locally.",
    )
    chunk_size = st.slider("Chunk size (characters)", 500, 1800, 1000, 100)
    overlap = st.slider("Chunk overlap (characters)", 50, 400, 150, 25)
    top_k = st.slider("Retrieved chunks per question", 2, 8, 4)
    st.caption("The overlap helps preserve context across chunk boundaries.")

    if st.button("🧹 Clear conversation", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()


# -------------------------------------------------------------------
# Main interface
# -------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">Open-source RAG workspace</div>
      <h1>📚 DocuMind AI</h1>
      <p>Upload PDF documents, build a searchable FAISS knowledge base, and ask questions
      with answers grounded in your own files.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

left, right = st.columns([1.45, 1], gap="large")
with left:
    st.markdown("### 1. Upload your PDF documents")
    uploaded_files = st.file_uploader(
        "Choose one or more PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help="Text-based PDFs are supported. Scanned/image-only PDFs need OCR before text can be extracted.",
    )
    if uploaded_files:
        st.caption("Selected: " + " · ".join(f.name for f in uploaded_files))

with right:
    st.markdown("### 2. Build your knowledge base")
    st.markdown(
        '<div class="hint">Your PDF text is extracted, divided into overlapping chunks, '
        'converted into embeddings, and indexed in FAISS for semantic search.</div>',
        unsafe_allow_html=True,
    )
    build_clicked = st.button(
        "✨ Process PDFs & create vector index",
        type="primary",
        use_container_width=True,
        disabled=not bool(uploaded_files),
    )

if build_clicked and uploaded_files:
    fingerprint_source = "|".join(
        f"{f.name}:{f.size}:{hashlib.md5(f.getvalue()).hexdigest()}" for f in uploaded_files
    )
    fingerprint = hashlib.sha256(
        f"{fingerprint_source}|{chunk_size}|{overlap}|{embedding_name}".encode()
    ).hexdigest()

    with st.spinner("Reading PDFs, creating chunks, generating embeddings, and building FAISS index..."):
        pages = extract_pdf_pages(uploaded_files)
        if not pages:
            st.error(
                "No extractable text was found. If these are scanned PDFs, run OCR on them "
                "and upload searchable PDFs."
            )
        else:
            new_chunks = split_into_chunks(pages, chunk_size, overlap)
            if not new_chunks:
                st.error("No text chunks could be created from the selected PDFs.")
            else:
                try:
                    embedder = load_embedding_model(embedding_name)
                    new_index = build_vector_index(new_chunks, embedder)
                    st.session_state.chunks = new_chunks
                    st.session_state.faiss_index = new_index
                    st.session_state.indexed_files = sorted({p["source"] for p in pages})
                    st.session_state.index_fingerprint = fingerprint
                    st.session_state.chat_history = []
                    st.success(
                        f"Knowledge base ready: {len(pages)} text pages and "
                        f"{len(new_chunks)} chunks indexed."
                    )
                except Exception as exc:
                    st.error(f"Could not create the vector index: {exc}")


# Status cards
if st.session_state.faiss_index is not None:
    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">PDF files indexed</div>'
            f'<div class="metric-value">{len(st.session_state.indexed_files)}</div></div>',
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">Text chunks</div>'
            f'<div class="metric-value">{len(st.session_state.chunks)}</div></div>',
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">Vector database</div>'
            f'<div class="metric-value">FAISS ✓</div></div>',
            unsafe_allow_html=True,
        )
    with st.expander("View indexed documents"):
        for name in st.session_state.indexed_files:
            st.write(f"📄 {name}")


st.divider()
st.markdown("### 3. Chat with your documents")

if st.session_state.faiss_index is None:
    st.info("Upload PDF file(s) and click **Process PDFs & create vector index** to start chatting.")
else:
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                with st.expander("📎 Retrieved source passages"):
                    for source in message["sources"]:
                        st.markdown(
                            f"**{source['source']} — page {source['page']}** "
                            f"(similarity: {source['score']:.3f})"
                        )
                        st.write(source["text"])
                        st.divider()

    question = st.chat_input("Ask a question about the uploaded PDF documents...")
    if question:
        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            if not api_key:
                st.error("Enter your Groq API key in the sidebar, or configure GROQ_API_KEY in Streamlit Secrets.")
            elif not model_name.strip():
                st.error("Enter a Groq model ID in the sidebar.")
            else:
                try:
                    with st.spinner("Searching your PDFs and preparing an answer..."):
                        embedder = load_embedding_model(embedding_name)
                        retrieved = retrieve_relevant_chunks(
                            question,
                            embedder,
                            st.session_state.faiss_index,
                            st.session_state.chunks,
                            top_k,
                        )
                        context = make_context(retrieved)
                        answer = ask_groq(api_key, model_name.strip(), question, context)
                    st.markdown(answer)
                    source_records = [
                        {
                            "source": item["source"],
                            "page": item["page"],
                            "score": score,
                            "text": item["text"],
                        }
                        for score, item in retrieved
                    ]
                    with st.expander("📎 Retrieved source passages"):
                        for source in source_records:
                            st.markdown(
                                f"**{source['source']} — page {source['page']}** "
                                f"(similarity: {source['score']:.3f})"
                            )
                            st.write(source["text"])
                            st.divider()
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": source_records,
                    })
                except Exception as exc:
                    error_text = str(exc)
                    st.error(
                        "The request could not be completed. Check that your Groq API key "
                        "is valid, the model ID is active and enabled for your account, "
                        "and your account has available API quota."
                    )
                    with st.expander("Technical error details"):
                        st.code(error_text)

st.markdown(
    '<p class="small-muted" style="text-align:center;margin-top:2rem;">'
    'DocuMind AI · Streamlit + Sentence Transformers + FAISS + Groq</p>',
    unsafe_allow_html=True,
)
