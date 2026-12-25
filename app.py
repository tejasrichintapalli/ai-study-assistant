"""Streamlit web interface for the AI Study Assistant (PDF RAG, EN & Telugu)."""

from __future__ import annotations

import streamlit as st

from src.embeddings import DEFAULT_EMBEDDING_MODEL, GeminiEmbedder, MissingAPIKeyError
from src.pdf_processor import (
    DEFAULT_OCR_CACHE_DIR,
    MAX_FILE_SIZE_MB,
    PDFProcessingError,
    extract_pdf_bytes,
)
from src.rag_pipeline import RAGPipeline, RAGResponse
from src.retriever import DEFAULT_SIMILARITY_THRESHOLD, DEFAULT_TOP_K, Retriever
from src.text_chunker import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, chunk_pages
from src.vector_store import DEFAULT_CHROMA_DIR, VectorStore

OCR_WARNING_NOTE = (
    "OCR text may contain minor mistakes. Please double-check exact spellings, "
    "numbers, and dates against the original PDF."
)


def _init_services(
    similarity_threshold: float,
    top_k: int,
) -> tuple[VectorStore, GeminiEmbedder, RAGPipeline]:
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = VectorStore(persist_directory=DEFAULT_CHROMA_DIR)
    store: VectorStore = st.session_state.vector_store

    if "embedder" not in st.session_state:
        st.session_state.embedder = GeminiEmbedder()
    embedder: GeminiEmbedder = st.session_state.embedder

    retriever = Retriever(
        vector_store=store,
        embedder=embedder,
        top_k=top_k,
        similarity_threshold=similarity_threshold,
    )
    pipeline = RAGPipeline(retriever=retriever)
    return store, embedder, pipeline


def _render_source_card(
    filename: str,
    page_number: int,
    similarity: float,
    chunk_id: str,
    text: str,
    extraction_method: str,
    badge_label: str,
) -> None:
    ocr_tag = " · OCR" if extraction_method == "gemini_ocr" else ""
    st.markdown(
        f"**{badge_label}** `{filename}`, **p.{page_number}** "
        f"— similarity `{similarity:.4f}`{ocr_tag} · chunk `{chunk_id}`"
    )
    snippet = text.strip()
    if len(snippet) > 450:
        snippet = snippet[:450] + "..."
    st.caption(snippet)


def _render_response_details(resp: RAGResponse, show_debug: bool) -> None:
    if resp.not_found:
        st.warning(resp.answer)
    else:
        st.markdown(resp.answer)

    if resp.ocr_used:
        st.info(OCR_WARNING_NOTE, icon="⚠️")

    if resp.cited_chunks:
        st.markdown("##### Cited Sources")
        for chunk in resp.cited_chunks:
            _render_source_card(
                filename=chunk.filename,
                page_number=chunk.page_number,
                similarity=chunk.similarity,
                chunk_id=chunk.chunk_id,
                text=chunk.text,
                extraction_method=str(chunk.metadata.get("extraction_method", "pymupdf")),
                badge_label="📌",
            )

    if resp.other_chunks:
        label = (
            f"Other Retrieved Passages ({len(resp.other_chunks)})"
            if resp.cited_chunks
            else f"Retrieved Passages ({len(resp.other_chunks)})"
        )
        with st.expander(label, expanded=False):
            for chunk in resp.other_chunks:
                _render_source_card(
                    filename=chunk.filename,
                    page_number=chunk.page_number,
                    similarity=chunk.similarity,
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    extraction_method=str(chunk.metadata.get("extraction_method", "pymupdf")),
                    badge_label="📄",
                )

    if show_debug:
        best_sim = f"{resp.best_similarity:.4f}" if resp.best_similarity is not None else "None"
        st.caption(
            f"lang={resp.language} · threshold={resp.similarity_threshold:.2f} · "
            f"best_similarity={best_sim} · llm_called={resp.used_llm} · "
            f"model={resp.model or 'none'} · not_found={resp.not_found}"
        )


def _serialize_response(resp: RAGResponse) -> dict[str, object]:
    def _chunk_dict(c: object) -> dict[str, object]:
        return {
            "chunk_id": c.chunk_id,
            "filename": c.filename,
            "page_number": c.page_number,
            "similarity": c.similarity,
            "text": c.text,
            "extraction_method": str(c.metadata.get("extraction_method", "pymupdf")),
        }

    return {
        "role": "assistant",
        "answer": resp.answer,
        "language": resp.language,
        "not_found": resp.not_found,
        "ocr_used": resp.ocr_used,
        "used_llm": resp.used_llm,
        "similarity_threshold": resp.similarity_threshold,
        "best_similarity": resp.best_similarity,
        "model": resp.model,
        "cited_chunks": [_chunk_dict(c) for c in resp.cited_chunks],
        "other_chunks": [_chunk_dict(c) for c in resp.other_chunks],
    }


def _render_saved_assistant_message(msg: dict[str, object], show_debug: bool) -> None:
    if msg["not_found"]:
        st.warning(str(msg["answer"]))
    else:
        st.markdown(str(msg["answer"]))

    if msg.get("ocr_used"):
        st.info(OCR_WARNING_NOTE, icon="⚠️")

    cited = msg.get("cited_chunks") or []
    other = msg.get("other_chunks") or []

    if cited:
        st.markdown("##### Cited Sources")
        for chunk in cited:
            _render_source_card(
                filename=str(chunk["filename"]),
                page_number=int(chunk["page_number"]),
                similarity=float(chunk["similarity"]),
                chunk_id=str(chunk["chunk_id"]),
                text=str(chunk["text"]),
                extraction_method=str(chunk.get("extraction_method", "pymupdf")),
                badge_label="📌",
            )

    if other:
        label = (
            f"Other Retrieved Passages ({len(other)})"
            if cited
            else f"Retrieved Passages ({len(other)})"
        )
        with st.expander(label, expanded=False):
            for chunk in other:
                _render_source_card(
                    filename=str(chunk["filename"]),
                    page_number=int(chunk["page_number"]),
                    similarity=float(chunk["similarity"]),
                    chunk_id=str(chunk["chunk_id"]),
                    text=str(chunk["text"]),
                    extraction_method=str(chunk.get("extraction_method", "pymupdf")),
                    badge_label="📄",
                )

    if show_debug:
        best = msg.get("best_similarity")
        best_str = f"{float(best):.4f}" if best is not None else "None"
        st.caption(
            f"lang={msg['language']} · threshold={float(msg['similarity_threshold']):.2f} · "
            f"best_similarity={best_str} · llm_called={msg['used_llm']} · "
            f"model={msg.get('model') or 'none'} · not_found={msg['not_found']}"
        )


def main() -> None:
    st.set_page_config(
        page_title="AI Study Assistant",
        page_icon="📚",
        layout="wide",
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "confirm_reset" not in st.session_state:
        st.session_state.confirm_reset = False

    st.title("📚 AI Study Assistant")
    st.caption(
        "Upload English or Telugu PDFs and ask questions grounded strictly in your notes, "
        "with page-level citations."
    )

    with st.sidebar:
        st.header("Settings")
        similarity_threshold = st.slider(
            "Similarity threshold",
            min_value=0.0,
            max_value=1.0,
            value=DEFAULT_SIMILARITY_THRESHOLD,
            step=0.05,
            help="Minimum cosine similarity required before calling the generation model (default: 0.60).",
        )
        top_k = st.slider(
            "Top-K passages",
            min_value=1,
            max_value=10,
            value=DEFAULT_TOP_K,
            step=1,
        )
        show_debug = st.checkbox("Show retrieval details", value=False)

        st.divider()
        st.subheader("OCR Options")
        auto_ocr = st.checkbox(
            "Auto-OCR garbled Telugu pages",
            value=True,
            help="Runs PyMuPDF first and only uses Gemini Vision OCR on pages where Telugu text looks garbled.",
        )
        force_ocr = st.checkbox(
            "Force Gemini Vision OCR on all pages",
            value=False,
            help="Manually enable OCR for scanned PDFs or complex layouts. Cached per PDF so the same file isn't OCR'd twice.",
        )
        st.caption(f"ℹ️ {OCR_WARNING_NOTE}")

    # Initialize backend services cleanly (show friendly error if API key missing).
    try:
        store, embedder, pipeline = _init_services(
            similarity_threshold=similarity_threshold,
            top_k=top_k,
        )
    except MissingAPIKeyError as exc:
        st.error(str(exc))
        st.stop()
    except Exception as exc:
        st.error(f"Failed to initialize services: {exc}")
        st.stop()

    with st.sidebar:
        st.divider()
        st.subheader("Upload PDFs")
        uploaded_files = st.file_uploader(
            f"Choose PDF file(s) (max {MAX_FILE_SIZE_MB} MB each)",
            type=["pdf"],
            accept_multiple_files=True,
        )
        if uploaded_files and st.button("Process & Index PDFs", type="primary", use_container_width=True):
            for uploaded in uploaded_files:
                fname = uploaded.name
                if store.has_document(fname):
                    st.info(f"Skipped `{fname}` (already indexed).")
                    continue

                with st.spinner(f"Processing `{fname}`..."):
                    try:
                        raw_bytes = uploaded.getvalue()
                        pages = extract_pdf_bytes(
                            raw_bytes,
                            filename=fname,
                            use_ocr=force_ocr,
                            auto_ocr=auto_ocr,
                            ocr_cache_dir=DEFAULT_OCR_CACHE_DIR,
                        )
                        ocr_pages = [p for p in pages if p.extraction_method == "gemini_ocr"]
                        cached_ocr = [p for p in ocr_pages if p.from_cache]

                        chunks = chunk_pages(
                            pages,
                            chunk_size=DEFAULT_CHUNK_SIZE,
                            chunk_overlap=DEFAULT_CHUNK_OVERLAP,
                        )
                        result = store.index_document(fname, chunks, embedder)

                        msg = f"Indexed `{fname}`: {len(pages)} page(s), {result['added']} chunk(s)."
                        if ocr_pages:
                            cache_note = f" ({len(cached_ocr)} loaded from cache)" if cached_ocr else ""
                            msg += f" Gemini Vision OCR used on {len(ocr_pages)} page(s){cache_note}."
                        st.success(msg)
                        if ocr_pages:
                            st.warning(OCR_WARNING_NOTE, icon="⚠️")
                    except PDFProcessingError as exc:
                        st.error(f"`{fname}`: {exc}")
                    except Exception as exc:
                        st.error(f"Failed to index `{fname}`: {exc}")

        st.divider()
        st.subheader("Indexed Documents")
        docs = store.list_documents()
        selected_filename: str | None = None

        if not docs:
            st.caption("No documents indexed yet.")
        else:
            filter_options = ["All documents"] + [d["filename"] for d in docs]
            choice = st.selectbox("Filter search to", filter_options, index=0)
            selected_filename = None if choice == "All documents" else choice

            for doc in docs:
                col_info, col_del = st.columns([4, 1])
                ocr_badge = " · OCR" if doc.get("used_ocr") else ""
                with col_info:
                    st.markdown(f"**{doc['filename']}**")
                    st.caption(f"{doc['page_count']} page(s) · {doc['chunk_count']} chunk(s){ocr_badge}")
                with col_del:
                    if st.button("🗑️", key=f"del_{doc['filename']}", help=f"Delete {doc['filename']}"):
                        deleted = store.delete_document(doc["filename"])
                        st.toast(f"Deleted {doc['filename']} ({deleted} chunk(s)).")
                        st.rerun()

            if not st.session_state.confirm_reset:
                if st.button("Reset Index", use_container_width=True):
                    st.session_state.confirm_reset = True
                    st.rerun()
            else:
                st.warning("Delete all indexed documents?")
                c1, c2 = st.columns(2)
                if c1.button("Confirm", type="primary", use_container_width=True):
                    store.reset()
                    st.session_state.messages = []
                    st.session_state.confirm_reset = False
                    st.rerun()
                if c2.button("Cancel", use_container_width=True):
                    st.session_state.confirm_reset = False
                    st.rerun()

    # Compact status row.
    docs = store.list_documents()
    total_chunks = store.count()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Documents", len(docs))
    m2.metric("Chunks", total_chunks)
    m3.metric("Threshold", f"{similarity_threshold:.2f}")
    m4.metric("Models", "Gemini Flash-Lite")
    st.caption(f"Embeddings: `{DEFAULT_EMBEDDING_MODEL}` · Generator: `{pipeline.model}`")

    st.divider()

    # Render conversation history.
    for msg in st.session_state.messages:
        with st.chat_message(str(msg["role"])):
            if msg["role"] == "user":
                st.markdown(str(msg["content"]))
            else:
                _render_saved_assistant_message(msg, show_debug=show_debug)

    question = st.chat_input("Ask a question in English or Telugu...")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            if total_chunks == 0:
                info_msg = "Please upload and index at least one PDF in the sidebar first."
                st.info(info_msg)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "answer": info_msg,
                        "language": "en",
                        "not_found": False,
                        "ocr_used": False,
                        "used_llm": False,
                        "similarity_threshold": similarity_threshold,
                        "best_similarity": None,
                        "model": None,
                        "cited_chunks": [],
                        "other_chunks": [],
                    }
                )
            else:
                with st.spinner("Searching your notes..."):
                    try:
                        resp = pipeline.answer(
                            query=question,
                            top_k=top_k,
                            similarity_threshold=similarity_threshold,
                            filename=selected_filename,
                        )
                        _render_response_details(resp, show_debug=show_debug)
                        st.session_state.messages.append(_serialize_response(resp))
                    except Exception as exc:
                        st.error(f"Error generating answer: {exc}")


if __name__ == "__main__":
    main()
