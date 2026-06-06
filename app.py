"""
app.py
Streamlit UI for the UU ITE RAG Chatbot.
Run with: streamlit run app.py
"""

import os
import streamlit as st
from rag_engine import RAGEngine, index_exists

# ──────────────────────────────────────────────
# PAGE CONFIG
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="Chatbot UU ITE",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────
# CUSTOM CSS
# ──────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&family=Playfair+Display:wght@700&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
}

/* Dark sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
    color: #e2e8f0;
}
[data-testid="stSidebar"] * {
    color: #e2e8f0 !important;
}
[data-testid="stSidebar"] .stTextInput > div > div > input {
    background: #1e293b;
    border: 1px solid #334155;
    color: #e2e8f0 !important;
    border-radius: 8px;
}

/* Main background */
.main {
    background: #f8fafc;
}

/* Header */
.hero-header {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 50%, #0f4c81 100%);
    border-radius: 16px;
    padding: 32px 40px;
    margin-bottom: 24px;
    color: white;
}
.hero-header h1 {
    font-family: 'Playfair Display', serif;
    font-size: 2.2rem;
    margin: 0 0 8px 0;
    color: white;
}
.hero-header p {
    color: #94a3b8;
    font-size: 0.95rem;
    margin: 0;
}
.badge {
    display: inline-block;
    background: rgba(255,255,255,0.1);
    border: 1px solid rgba(255,255,255,0.2);
    border-radius: 20px;
    padding: 4px 12px;
    font-size: 0.78rem;
    color: #94a3b8;
    margin-right: 8px;
    margin-bottom: 12px;
}

/* Chat messages */
.user-bubble {
    background: #0f4c81;
    color: white;
    padding: 14px 18px;
    border-radius: 16px 16px 4px 16px;
    max-width: 80%;
    margin-left: auto;
    margin-bottom: 16px;
    font-size: 0.95rem;
    line-height: 1.6;
}
.bot-bubble {
    background: white;
    color: #1e293b;
    padding: 18px 22px;
    border-radius: 4px 16px 16px 16px;
    max-width: 90%;
    margin-bottom: 8px;
    font-size: 0.95rem;
    line-height: 1.7;
    border: 1px solid #e2e8f0;
    box-shadow: 0 2px 8px rgba(0,0,0,0.05);
}
.source-tag {
    display: inline-block;
    background: #eff6ff;
    border: 1px solid #bfdbfe;
    border-radius: 6px;
    padding: 3px 10px;
    font-size: 0.75rem;
    color: #1d4ed8;
    margin: 2px;
}
.sources-row {
    margin-top: 10px;
    padding-top: 10px;
    border-top: 1px solid #f1f5f9;
}

/* Input area */
.stTextArea textarea {
    border-radius: 12px !important;
    border: 2px solid #e2e8f0 !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 0.95rem !important;
    transition: border-color 0.2s;
}
.stTextArea textarea:focus {
    border-color: #0f4c81 !important;
    box-shadow: 0 0 0 3px rgba(15,76,129,0.1) !important;
}

/* Buttons */
.stButton > button {
    background: #0f4c81 !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-weight: 600 !important;
    padding: 10px 24px !important;
    transition: all 0.2s !important;
}
.stButton > button:hover {
    background: #0a3659 !important;
    transform: translateY(-1px);
    box-shadow: 0 4px 12px rgba(15,76,129,0.3) !important;
}

/* Suggested questions */
.suggest-btn > button {
    background: white !important;
    color: #0f4c81 !important;
    border: 1.5px solid #bfdbfe !important;
    border-radius: 8px !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
    margin-bottom: 6px !important;
}
.suggest-btn > button:hover {
    background: #eff6ff !important;
    transform: none !important;
    box-shadow: none !important;
}

/* Status box */
.status-ok {
    background: #f0fdf4;
    border: 1px solid #86efac;
    border-radius: 10px;
    padding: 10px 14px;
    color: #166534;
    font-size: 0.85rem;
    margin-bottom: 8px;
}
.status-warn {
    background: #fffbeb;
    border: 1px solid #fcd34d;
    border-radius: 10px;
    padding: 10px 14px;
    color: #92400e;
    font-size: 0.85rem;
    margin-bottom: 8px;
}
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────
# SESSION STATE
# ──────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "engine" not in st.session_state:
    st.session_state.engine = None
if "engine_ready" not in st.session_state:
    st.session_state.engine_ready = False


# ──────────────────────────────────────────────
# SIDEBAR
# ──────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Konfigurasi")
    st.markdown("---")

    groq_api_key = st.text_input(
        "🔑 Groq API Key",
        type="password",
        placeholder="gsk_...",
        help="Dapatkan API key gratis di console.groq.com"
    )

    pdf_folder = st.text_input(
        "📂 Folder PDF",
        value="data/",
        help="Folder yang berisi file PDF UU ITE"
    )

    force_rebuild = st.checkbox("🔄 Rebuild index (paksa)", value=False)

    if st.button("🚀 Inisialisasi Chatbot", use_container_width=True):
        if not groq_api_key:
            st.error("❌ Masukkan Groq API Key terlebih dahulu.")
        elif not os.path.isdir(pdf_folder):
            st.error(f"❌ Folder '{pdf_folder}' tidak ditemukan.")
        else:
            with st.spinner("Memuat model dan membangun index..."):
                try:
                    engine = RAGEngine(groq_api_key=groq_api_key)
                    engine.build(pdf_folder=pdf_folder, force_rebuild=force_rebuild)
                    st.session_state.engine = engine
                    st.session_state.engine_ready = True
                    st.success("✅ Chatbot siap digunakan!")
                except Exception as e:
                    st.error(f"❌ Error: {e}")

    st.markdown("---")

    # Status
    if st.session_state.engine_ready:
        st.markdown('<div class="status-ok">✅ <b>Index aktif</b><br>Model & FAISS siap</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="status-warn">⚠️ <b>Belum diinisialisasi</b><br>Masukkan API key & klik Inisialisasi</div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### 📚 Dokumen Tersedia")
    st.markdown("""
- UU No. 1 Tahun 2024
- UU No. 19 Tahun 2016
- UU No. 11 Tahun 2008
    """)

    st.markdown("---")
    st.markdown("#### ℹ️ Tech Stack")
    st.markdown("""
- 🤗 `multilingual-e5-large`
- 🗃️ FAISS (vector search)
- ⚡ Groq API (LLaMA 3.3-70b)
- 📄 PyMuPDF
    """)

    if st.button("🗑️ Hapus Riwayat Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ──────────────────────────────────────────────
# MAIN CONTENT
# ──────────────────────────────────────────────
st.markdown("""
<div class="hero-header">
    <div>
        <span class="badge">⚖️ UU ITE</span>
        <span class="badge">🤗 HuggingFace</span>
        <span class="badge">⚡ Groq LLaMA 3.3</span>
    </div>
    <h1>Chatbot UU ITE Indonesia</h1>
    <p>Tanya apa saja seputar Undang-Undang Informasi dan Transaksi Elektronik (UU No. 1/2024, UU No. 19/2016, UU No. 11/2008) — dijawab dengan referensi pasal yang tepat.</p>
</div>
""", unsafe_allow_html=True)

# Suggested Questions
if not st.session_state.messages:
    st.markdown("#### 💡 Coba tanya:")
    suggested = [
        "Apa sanksi pidana untuk penyebaran konten hoaks di internet?",
        "Bagaimana UU ITE mengatur perlindungan data pribadi?",
        "Apa yang dimaksud dengan tanda tangan elektronik?",
        "Apa perubahan utama di UU No. 1 Tahun 2024 dibanding versi sebelumnya?",
        "Bagaimana ketentuan hukum mengenai penyadapan informasi elektronik?",
    ]
    cols = st.columns(2)
    for i, q in enumerate(suggested):
        with cols[i % 2]:
            with st.container():
                st.markdown('<div class="suggest-btn">', unsafe_allow_html=True)
                if st.button(q, key=f"suggest_{i}", use_container_width=True):
                    st.session_state.messages.append({"role": "user", "content": q})
                    st.rerun()
                st.markdown('</div>', unsafe_allow_html=True)

# Chat history
chat_container = st.container()
with chat_container:
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            st.markdown(f'<div class="user-bubble">🧑 {msg["content"]}</div>', unsafe_allow_html=True)
        else:
            answer_html = msg["content"].replace("\n", "<br>")
            sources_html = ""
            if msg.get("sources"):
                tags = "".join([
                    f'<span class="source-tag">📄 {s["file"]} — Hal. {s["page"]}</span>'
                    for s in msg["sources"]
                ])
                sources_html = f'<div class="sources-row"><b>📎 Sumber:</b><br>{tags}</div>'
            st.markdown(
                f'<div class="bot-bubble">⚖️ {answer_html}{sources_html}</div>',
                unsafe_allow_html=True
            )

# Handle last user message (if not yet answered)
if st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
    if st.session_state.engine_ready:
        user_query = st.session_state.messages[-1]["content"]
        with st.spinner("🔍 Mencari pasal yang relevan..."):
            try:
                result = st.session_state.engine.ask(user_query)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": result["sources"]
                })
                st.rerun()
            except Exception as e:
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": f"❌ Terjadi error: {e}",
                    "sources": []
                })
                st.rerun()
    else:
        st.warning("⚠️ Silakan inisialisasi chatbot terlebih dahulu di sidebar kiri.")

# Input form
st.markdown("---")
col1, col2 = st.columns([5, 1])
with col1:
    user_input = st.text_area(
        "Tulis pertanyaan Anda:",
        placeholder="Contoh: Apa sanksi pidana untuk pencemaran nama baik di media sosial?",
        height=80,
        key="user_input",
        label_visibility="collapsed"
    )
with col2:
    st.markdown("<br>", unsafe_allow_html=True)
    send = st.button("Kirim ➤", use_container_width=True)

if send and user_input.strip():
    st.session_state.messages.append({"role": "user", "content": user_input.strip()})
    st.rerun()
