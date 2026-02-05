import os
import streamlit as st
from src.helper import get_conversation_chain, get_pdf_text, get_text_chunks, get_vector_store

DEFAULT_MODEL = "gpt-4o-mini-search-preview"

CSS = """
<style>
.stApp{background:#000;color:#fff}
section[data-testid="stSidebar"]{background:#0f1116;border-right:1px solid rgba(255,255,255,.08)}
section[data-testid="stSidebar"] *{color:#f4f6fb}
section[data-testid="stSidebar"] input,section[data-testid="stSidebar"] textarea,section[data-testid="stSidebar"] [data-baseweb="select"]>div{background:#141a23!important;color:#f4f6fb!important;border:1px solid rgba(255,255,255,.14)!important}
section[data-testid="stSidebar"] [data-testid="stFileUploader"]{background:rgba(255,255,255,.04);border:1px dashed rgba(255,255,255,.18);border-radius:10px;padding:10px}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"]{background:#000!important;border:1px dashed rgba(255,255,255,.22)!important;border-radius:10px!important}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] *{color:#f4f6fb!important;opacity:1!important}
section[data-testid="stSidebar"] button[kind="primary"],section[data-testid="stSidebar"] button[kind="secondary"]{background:#2b6cff!important;color:#fff!important;border:0!important;border-radius:10px!important}
section[data-testid="stSidebar"] button[kind="primary"]:hover,section[data-testid="stSidebar"] button[kind="secondary"]:hover{background:#1e5ae0!important}
[data-testid="stTextInput"] label,[data-testid="stTextInput"] label *{color:#fff!important;opacity:1!important}
[data-testid="stTextInput"] input{color:#fff!important;background:#0b0d12!important;border:1px solid rgba(255,255,255,.18)!important}
</style>
"""

st.set_page_config(page_title="Information Retrieval", layout="centered")
st.markdown(CSS, unsafe_allow_html=True)

def _model() -> str:
    return (os.getenv("OPENAI_CHAT_MODEL") or "").strip() or DEFAULT_MODEL

def _init_state() -> None:
    st.session_state.setdefault("conversation", None)
    st.session_state.setdefault("chat_history", [])
    st.session_state.setdefault("chat_model_used", None)

def _handle_question(q: str) -> None:
    if not st.session_state.conversation:
        st.warning("Upload PDFs and click **Submit & Process** first.")
        return
    if st.session_state.chat_model_used and st.session_state.chat_model_used != _model():
        st.warning("Model changed. Click **Submit & Process** again.")
        st.session_state.conversation = None
        st.session_state.chat_history = []
        st.session_state.chat_model_used = None
        return

    out = st.session_state.conversation({"question": q})
    st.session_state.chat_history = out.get("chat_history", [])
    for i, m in enumerate(st.session_state.chat_history):
        st.write(("User: " if i % 2 == 0 else "AI: ") + m.content)

def _process_pdfs(files) -> None:
    if not files:
        st.error("Upload at least one PDF.")
        return

    with st.spinner("Processing..."):
        text = get_pdf_text(files)
        if not (text or "").strip():
            st.error("Could not extract text. (Scanned PDF needs OCR.)")
            return
        chunks = get_text_chunks(text)
        if not chunks:
            st.error("No chunks created from PDF text.")
            return

        try:
            vs = get_vector_store(chunks)
            st.session_state.conversation = get_conversation_chain(vs)
            st.session_state.chat_model_used = _model()
            st.success("PDF processed. Ask your question now.")
        except Exception as e:
            msg = str(e)
            if "invalid_api_key" in msg or "Incorrect API key" in msg or "401" in msg:
                st.error("OpenAI key error. Fix OPENAI_API_KEY and restart Streamlit.")
                return
            if "model_not_found" in msg or "does not have access to model" in msg:
                st.error(f"Model access error. Set OPENAI_CHAT_MODEL={DEFAULT_MODEL} and restart.")
                return
            st.exception(e)

def main() -> None:
    _init_state()
    st.header("Information-Retrieval-System")
    q = st.text_input("Ask me anything about the pdf files")
    if q:
        _handle_question(q)

    with st.sidebar:
        st.title("Menu")
        files = st.file_uploader("Upload PDFs", accept_multiple_files=True, type=["pdf"])
        if st.button("Submit & Process"):
            _process_pdfs(files)

if __name__ == "__main__":
    main()