import os
import html
import numpy as np
import faiss
import streamlit as st
from pypdf import PdfReader
from fastembed import TextEmbedding
from groq import Groq, AuthenticationError, RateLimitError

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="DocMind AI - Chat with your PDF",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"  # open-source embedding model
PRESET_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "openai/gpt-oss-20b",
]
CUSTOM_OPTION = "➕ Add custom model..."

# ---------------------------------------------------------------------------
# Custom CSS (animations, vibrant colors, responsive)
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Poppins', sans-serif; }

/* ---------- Keyframes ---------- */
@keyframes gradientShift {
    0%   { background-position: 0% 50%; }
    50%  { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}
@keyframes fadeInUp {
    from { opacity: 0; transform: translateY(18px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes floatY {
    0%, 100% { transform: translateY(0); }
    50%      { transform: translateY(-8px); }
}
@keyframes pulseDot {
    0%   { box-shadow: 0 0 0 0 rgba(34,197,94,.7); }
    70%  { box-shadow: 0 0 0 10px rgba(34,197,94,0); }
    100% { box-shadow: 0 0 0 0 rgba(34,197,94,0); }
}
@keyframes shimmer {
    0%   { background-position: -200% 0; }
    100% { background-position: 200% 0; }
}

/* ---------- Layout ---------- */
.block-container { padding-top: 1.5rem; max-width: 1100px; }

/* ---------- Hero ---------- */
.hero {
    background: linear-gradient(120deg, #7c3aed, #ec4899, #f59e0b, #06b6d4, #7c3aed);
    background-size: 300% 300%;
    animation: gradientShift 10s ease infinite, fadeInUp .8s ease both;
    border-radius: 22px;
    padding: 2.2rem 2rem;
    color: #fff;
    text-align: center;
    box-shadow: 0 12px 40px rgba(124,58,237,.35);
    margin-bottom: 1.5rem;
}
.hero .icon { font-size: 3rem; display: inline-block; animation: floatY 3s ease-in-out infinite; }
.hero h1 { margin: .2rem 0 .3rem 0; font-size: 2.3rem; font-weight: 700; color: #fff; }
.hero p  { margin: 0; font-size: 1.05rem; opacity: .95; color: #fff; }

/* ---------- Stat cards ---------- */
.stats { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 1.2rem; }
.stat {
    border-radius: 16px; padding: 1rem; color: #fff; text-align: center;
    animation: fadeInUp .7s ease both;
    transition: transform .25s ease, box-shadow .25s ease;
}
.stat:hover { transform: translateY(-5px) scale(1.02); box-shadow: 0 10px 25px rgba(0,0,0,.25); }
.stat .num { font-size: 1.7rem; font-weight: 700; line-height: 1.1; }
.stat .lbl { font-size: .8rem; opacity: .9; letter-spacing: .5px; text-transform: uppercase; }
.s1 { background: linear-gradient(135deg, #7c3aed, #a78bfa); animation-delay: .05s; }
.s2 { background: linear-gradient(135deg, #ec4899, #f9a8d4); animation-delay: .15s; }
.s3 { background: linear-gradient(135deg, #f59e0b, #fcd34d); animation-delay: .25s; }
.s4 { background: linear-gradient(135deg, #06b6d4, #67e8f9); animation-delay: .35s; }

/* ---------- Feature / how-it-works cards ---------- */
.steps { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-top: 1rem; }
.step {
    background: rgba(124,58,237,.08);
    border: 1px solid rgba(124,58,237,.25);
    border-radius: 16px; padding: 1.1rem; text-align: center;
    animation: fadeInUp .8s ease both;
    transition: transform .25s ease, border-color .25s ease, background .25s ease;
}
.step:hover { transform: translateY(-6px); border-color: #ec4899; background: rgba(236,72,153,.10); }
.step .emoji { font-size: 2rem; }
.step h4 { margin: .4rem 0 .2rem 0; font-size: 1rem; }
.step p  { margin: 0; font-size: .82rem; opacity: .8; }
.step:nth-child(1){animation-delay:.1s} .step:nth-child(2){animation-delay:.25s}
.step:nth-child(3){animation-delay:.4s} .step:nth-child(4){animation-delay:.55s}

/* ---------- Status pill ---------- */
.pill {
    display: inline-flex; align-items: center; gap: 8px;
    padding: 6px 14px; border-radius: 999px; font-size: .82rem; font-weight: 500;
    background: rgba(34,197,94,.12); border: 1px solid rgba(34,197,94,.4);
}
.pill .dot { width: 9px; height: 9px; border-radius: 50%; background: #22c55e; animation: pulseDot 1.8s infinite; }
.pill.warn { background: rgba(245,158,11,.12); border-color: rgba(245,158,11,.5); }
.pill.warn .dot { background: #f59e0b; animation: none; }

/* ---------- Buttons ---------- */
.stButton > button {
    background: linear-gradient(90deg, #7c3aed, #ec4899);
    color: #fff; border: none; border-radius: 12px; font-weight: 600;
    padding: .6rem 1rem;
    transition: transform .2s ease, box-shadow .2s ease, filter .2s ease;
}
.stButton > button:hover {
    transform: translateY(-2px); filter: brightness(1.1);
    box-shadow: 0 8px 22px rgba(236,72,153,.45); color: #fff;
}
.stButton > button:active { transform: scale(.97); }

/* ---------- Chat ---------- */
[data-testid="stChatMessage"] {
    border-radius: 16px; padding: .9rem 1rem; margin-bottom: .7rem;
    animation: fadeInUp .5s ease both;
    border: 1px solid rgba(124,58,237,.18);
}
[data-testid="stChatInput"] textarea { border-radius: 14px; }

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] { border-right: 3px solid transparent;
    border-image: linear-gradient(180deg, #7c3aed, #ec4899, #06b6d4) 1; }
.sb-title {
    font-weight: 700; font-size: 1.15rem;
    background: linear-gradient(90deg, #7c3aed, #ec4899, #f59e0b);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}

/* ---------- Expander ---------- */
[data-testid="stExpander"] { border-radius: 12px; border: 1px solid rgba(124,58,237,.25); }

/* ---------- Responsive ---------- */
@media (max-width: 900px) {
    .stats, .steps { grid-template-columns: repeat(2, 1fr); }
    .hero h1 { font-size: 1.8rem; }
}
@media (max-width: 520px) {
    .block-container { padding-left: .8rem; padding-right: .8rem; }
    .stats, .steps { grid-template-columns: 1fr; }
    .hero { padding: 1.5rem 1rem; border-radius: 16px; }
    .hero h1 { font-size: 1.5rem; }
    .hero p { font-size: .92rem; }
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading embedding model...")
def load_embedder():
    return TextEmbedding(model_name=EMBED_MODEL_NAME)


def extract_text(pdf_file):
    reader = PdfReader(pdf_file)
    pages = [(page.extract_text() or "") for page in reader.pages]
    return "\n".join(pages), len(reader.pages)


def chunk_text(text, chunk_size=200, overlap=40):
    """Split text into overlapping chunks of ~chunk_size words."""
    words = text.split()
    if not words:
        return []
    step = max(chunk_size - overlap, 1)
    chunks = []
    for start in range(0, len(words), step):
        chunk = " ".join(words[start:start + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
        if start + chunk_size >= len(words):
            break
    return chunks


def embed_texts(texts):
    embedder = load_embedder()
    vectors = np.array(list(embedder.embed(texts)), dtype="float32")
    faiss.normalize_L2(vectors)  # cosine similarity via inner product
    return vectors


def build_index(chunks):
    vectors = embed_texts(chunks)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def retrieve(query, index, chunks, k=4):
    q_vec = embed_texts([query])
    scores, ids = index.search(q_vec, min(k, len(chunks)))
    return [(chunks[i], float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]


def ask_groq(api_key, model, question, context_chunks, history):
    client = Groq(api_key=api_key)
    context = "\n\n---\n\n".join(c for c, _ in context_chunks)
    system_prompt = (
        "You are DocMind, a helpful assistant that answers questions using ONLY "
        "the provided context from a PDF document. If the answer is not in the "
        "context, say you could not find it in the document. Be clear and concise."
    )
    messages = [{"role": "system", "content": system_prompt}]
    # include a little recent chat history for follow-up questions
    for m in history[-6:]:
        messages.append({"role": m["role"], "content": m["content"]})
    messages.append(
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"}
    )
    response = client.chat.completions.create(
        model=model, messages=messages, temperature=0.2
    )
    return response.choices[0].message.content


def get_default_key():
    """Pre-applied key from Streamlit secrets or environment variable."""
    try:
        key = st.secrets.get("GROQ_API_KEY", "")
        if key:
            return key
    except Exception:
        pass
    return os.environ.get("GROQ_API_KEY", "")


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
for key, default in {
    "index": None,
    "chunks": [],
    "messages": [],
    "doc_name": None,
    "n_pages": 0,
    "n_words": 0,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
default_key = get_default_key()

with st.sidebar:
    st.markdown('<div class="sb-title">⚙️ Control Panel</div>', unsafe_allow_html=True)
    st.write("")

    # ---- API key ----
    st.markdown("**🔑 API Key**")
    user_key = st.text_input(
        "Your Groq API key (optional)",
        type="password",
        placeholder="gsk_...",
        help="Leave empty to use the built-in key. If it stops working, "
             "enter your own free key from https://console.groq.com/keys",
    )
    active_key = user_key.strip() or default_key
    using_default = not user_key.strip() and bool(default_key)

    if user_key.strip():
        st.markdown('<span class="pill"><span class="dot"></span>Using your key</span>',
                    unsafe_allow_html=True)
    elif default_key:
        st.markdown('<span class="pill"><span class="dot"></span>Using built-in key</span>',
                    unsafe_allow_html=True)
    else:
        st.markdown('<span class="pill warn"><span class="dot"></span>API key needed</span>',
                    unsafe_allow_html=True)

    st.divider()

    # ---- Model ----
    st.markdown("**🤖 Model**")
    choice = st.selectbox("Choose a Groq model", PRESET_MODELS + [CUSTOM_OPTION])
    if choice == CUSTOM_OPTION:
        model_name = st.text_input(
            "Custom model name",
            placeholder="e.g. llama-3.3-70b-versatile",
            help="Any model ID listed at https://console.groq.com/docs/models",
        ).strip()
    else:
        model_name = choice

    st.divider()

    # ---- Retrieval settings ----
    with st.expander("🔧 Advanced settings"):
        chunk_size = st.slider("Chunk size (words)", 100, 500, 200, step=50)
        overlap = st.slider("Chunk overlap (words)", 0, 100, 40, step=10)
        top_k = st.slider("Chunks to retrieve (top-k)", 1, 8, 4)

    st.divider()

    # ---- Upload ----
    st.markdown("**📤 Document**")
    uploaded_pdf = st.file_uploader("Upload a PDF", type=["pdf"])
    process_btn = st.button("🚀 Process PDF", use_container_width=True)

    if st.session_state.index is not None:
        if st.button("🗑️ Clear document & chat", use_container_width=True):
            st.session_state.index = None
            st.session_state.chunks = []
            st.session_state.messages = []
            st.session_state.doc_name = None
            st.rerun()

# Fallback values if the advanced expander was never opened
chunk_size = locals().get("chunk_size", 200)
overlap = locals().get("overlap", 40)
top_k = locals().get("top_k", 4)

# ---------------------------------------------------------------------------
# Hero
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <div class="icon">🧠</div>
        <h1>DocMind AI</h1>
        <p>Upload a PDF and chat with it instantly — powered by open-source embeddings, FAISS and Groq.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Process PDF
# ---------------------------------------------------------------------------
if process_btn:
    if uploaded_pdf is None:
        st.sidebar.warning("Please upload a PDF first.")
    else:
        with st.spinner("✨ Extracting text, chunking and building the vector index..."):
            text, n_pages = extract_text(uploaded_pdf)
            if not text.strip():
                st.sidebar.error("No text found. The PDF may be scanned (image-only).")
            else:
                chunks = chunk_text(text, chunk_size, overlap)
                st.session_state.index = build_index(chunks)
                st.session_state.chunks = chunks
                st.session_state.doc_name = uploaded_pdf.name
                st.session_state.n_pages = n_pages
                st.session_state.n_words = len(text.split())
                st.session_state.messages = []
                st.toast(f"Indexed {len(chunks)} chunks!", icon="✅")

# ---------------------------------------------------------------------------
# Main area
# ---------------------------------------------------------------------------
if st.session_state.index is None:
    st.markdown(
        """
        <div class="steps">
            <div class="step"><div class="emoji">📤</div><h4>1. Upload</h4><p>Add any text-based PDF from the sidebar.</p></div>
            <div class="step"><div class="emoji">✂️</div><h4>2. Chunk</h4><p>Text is split into smart overlapping pieces.</p></div>
            <div class="step"><div class="emoji">🧬</div><h4>3. Embed</h4><p>Chunks become vectors stored in FAISS.</p></div>
            <div class="step"><div class="emoji">💬</div><h4>4. Chat</h4><p>Ask questions and get grounded answers.</p></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.info("👈 Upload a PDF and click **Process PDF** to get started.")
else:
    st.markdown(
        f"""
        <div class="stats">
            <div class="stat s1"><div class="num">{st.session_state.n_pages}</div><div class="lbl">Pages</div></div>
            <div class="stat s2"><div class="num">{st.session_state.n_words:,}</div><div class="lbl">Words</div></div>
            <div class="stat s3"><div class="num">{len(st.session_state.chunks)}</div><div class="lbl">Chunks</div></div>
            <div class="stat s4"><div class="num" style="font-size:1rem;word-break:break-all;">{html.escape(model_name or "—")}</div><div class="lbl">Model</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(f"📄 Active document: **{st.session_state.doc_name}**")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"], avatar="🧑‍💻" if msg["role"] == "user" else "🧠"):
            st.markdown(msg["content"])

    question = st.chat_input("Ask anything about your document...")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user", avatar="🧑‍💻"):
            st.markdown(question)

        with st.chat_message("assistant", avatar="🧠"):
            if not active_key:
                answer = "🔑 Please enter your Groq API key in the sidebar."
                st.warning(answer)
            elif not model_name:
                answer = "🤖 Please enter a model name in the sidebar."
                st.warning(answer)
            else:
                try:
                    with st.spinner("Thinking..."):
                        results = retrieve(
                            question,
                            st.session_state.index,
                            st.session_state.chunks,
                            k=top_k,
                        )
                        answer = ask_groq(
                            active_key, model_name, question, results,
                            st.session_state.messages[:-1],
                        )
                    st.markdown(answer)
                    with st.expander("📚 Retrieved context"):
                        for i, (chunk, score) in enumerate(results, 1):
                            st.markdown(f"**Chunk {i}** · similarity `{score:.3f}`")
                            st.write(chunk)
                except (AuthenticationError, RateLimitError) as e:
                    if using_default:
                        answer = (
                            "⚠️ The built-in API key isn't working (invalid or rate-limited). "
                            "Please paste **your own Groq API key** in the sidebar and try again."
                        )
                    else:
                        answer = f"⚠️ Your API key was rejected or rate-limited: {e}"
                    st.warning(answer)
                except Exception as e:
                    answer = f"❌ Error: {e}"
                    st.error(answer)

        st.session_state.messages.append({"role": "assistant", "content": answer})
