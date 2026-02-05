import os
import hashlib
from typing import List
import re

try:
    from PyPDF2 import PdfReader
except ModuleNotFoundError:  # pragma: no cover
    try:
        from pypdf import PdfReader  # type: ignore
    except ModuleNotFoundError as e:  # pragma: no cover
        raise ModuleNotFoundError(
            "Missing PDF reader dependency. Install one of: PyPDF2 or pypdf."
        ) from e

# LangChain moved a lot of modules into split packages.
# These fallbacks keep your code working across common installs.
try:
    from langchain.text_splitter import RecursiveCharacterTextSplitter
except ModuleNotFoundError:
    from langchain_text_splitters import RecursiveCharacterTextSplitter

try:
    from langchain_openai import OpenAIEmbeddings
except ModuleNotFoundError:
    from langchain.embeddings import OpenAIEmbeddings  # type: ignore

try:
    from langchain_community.vectorstores import FAISS
except ModuleNotFoundError:
    from langchain.vectorstores import FAISS  # type: ignore

try:
    from langchain_core.documents import Document
    from langchain_core.retrievers import BaseRetriever
except Exception:
    # Fallback for older layouts
    from langchain.schema import Document  # type: ignore
    from langchain.schema import BaseRetriever  # type: ignore

try:
    from langchain.chains import ConversationalRetrievalChain
except ModuleNotFoundError:
    try:
        # Some installations don't re-export from langchain.chains
        from langchain.chains.conversational_retrieval.base import (  # type: ignore
            ConversationalRetrievalChain,
        )
    except ModuleNotFoundError as e:
        raise ModuleNotFoundError(
            "Missing LangChain chains module. Install `langchain` (not just langchain-core), "
            "and run Streamlit in the same environment."
        ) from e

try:
    from langchain.memory import ConversationBufferMemory
except ModuleNotFoundError as e:
    raise ModuleNotFoundError(
        "Missing LangChain memory module. Install `langchain` and run Streamlit in the same environment."
    ) from e
from dotenv import load_dotenv

# Override any existing env vars from the shell so `.env` wins.
load_dotenv(override=True)

# Ensure the OpenAI key is present (otherwise you'll get 401 errors at runtime).
OPENAI_API_KEY = (os.getenv("OPENAI_API_KEY") or "").strip()
if OPENAI_API_KEY:
    os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY
else:
    raise RuntimeError(
        "OPENAI_API_KEY is not set. Create a `.env` file in the project root with:\n"
        "OPENAI_API_KEY=your_openai_key_here\n"
        "Then restart Streamlit."
    )

def get_pdf_text(pdf_docs):
    text=""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            text += page.extract_text() or ""
    return text

def get_text_chunks(text):
    txt_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=20)
    chunks = txt_splitter.split_text(text)
    return chunks

def get_vector_store(text_chunks):
    # Your OpenAI project does not have access to embeddings models, so we fall back to
    # local embeddings (sentence-transformers) if available; otherwise a lightweight
    # hash embedding (lower quality, but no extra installs).
    # Prefer sentence-transformers if available; otherwise use a lightweight hash embedding
    # (no extra installs, but lower quality retrieval).
    try:
        from langchain_community.embeddings import HuggingFaceEmbeddings

        local_embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        return FAISS.from_texts(texts=text_chunks, embedding=local_embeddings)
    except Exception:
        pass

    # Lightweight fallback (no external dependencies beyond numpy, which is already installed)
    import numpy as np

    class _HashEmbeddings:
        def __init__(self, dim: int = 384):
            self.dim = dim

        def _embed(self, text: str) -> List[float]:
            digest = hashlib.sha256(text.encode("utf-8", errors="ignore")).digest()
            base = np.frombuffer(digest, dtype=np.uint8).astype(np.float32)
            reps = int(np.ceil(self.dim / base.shape[0]))
            vec = np.tile(base, reps)[: self.dim]
            # normalize
            norm = float(np.linalg.norm(vec)) or 1.0
            return (vec / norm).tolist()

        def embed_documents(self, texts: List[str]) -> List[List[float]]:
            return [self._embed(t) for t in texts]

        def embed_query(self, text: str) -> List[float]:
            return self._embed(text)

    # Try FAISS with hash embeddings; if FAISS isn't installed, fall back to a simple retriever.
    try:
        return FAISS.from_texts(texts=text_chunks, embedding=_HashEmbeddings())
    except Exception as e:
        if "faiss" not in str(e).lower():
            raise

    class SimpleListRetriever(BaseRetriever):
        """Tiny retriever that ranks chunks by token overlap (no external deps)."""

        # Store docs as a normal Pydantic field to avoid private-attr issues.
        docs: List[Document]

        def _tokenize(self, s: str) -> List[str]:
            return re.findall(r"[a-zA-Z0-9_]+", (s or "").lower())

        def _score(self, query: str, text: str) -> int:
            q = set(self._tokenize(query))
            t = set(self._tokenize(text))
            return len(q.intersection(t))

        def _get_relevant_documents(self, query: str, *, run_manager=None) -> List[Document]:
            ranked = sorted(
                self.docs,
                key=lambda d: self._score(query, d.page_content),
                reverse=True,
            )
            return ranked[:4]

    docs = [Document(page_content=chunk) for chunk in text_chunks]
    return SimpleListRetriever(docs=docs)

def get_conversation_chain(vectorstore):
    # Your OpenAI Project allows only this model.
    model_name = "gpt-4o-mini-search-preview"

    # IMPORTANT: Do NOT fall back to the legacy OpenAI "completions" LLM path here.
    # Many modern chat/search models (including your allowed `gpt-4o-mini-search-preview`)
    # are not available via the legacy completions endpoint, and that fallback can
    # accidentally call a different model (e.g. `gpt-4o-mini`) and fail with model_not_found.
    try:
        from langchain_openai import ChatOpenAI  # type: ignore
    except Exception as e:
        raise RuntimeError(
            "Missing ChatOpenAI. Install `langchain-openai` and restart Streamlit."
        ) from e

    # Some "search-preview" models reject standard chat params like `temperature` and `n`.
    # We must OMIT them from the request payload (passing None fails Pydantic validation).
    class _NoTempNChatOpenAI(ChatOpenAI):  # type: ignore
        @property
        def _default_params(self):  # type: ignore
            params = super()._default_params
            params.pop("temperature", None)
            params.pop("n", None)
            return params

    llm = _NoTempNChatOpenAI(model=model_name)  # type: ignore
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
    retriever = vectorstore.as_retriever() if hasattr(vectorstore, "as_retriever") else vectorstore

    conversation_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory
    )
    return conversation_chain

