"""The MIDSTONE 6 FAISS index as a LangChain retriever and a small RAG chain (MIDSTONE 7, P4).
"""
from __future__ import annotations

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever

from src import rag
from src.lc import chat_model
from src.security import canary_line, guard_output, wrap_untrusted
from src.sql_assistant import parse_json   # midstone 5


_INVALID_PAGE = object()


def _citation_page(value):
    """Normalize JSON page values while rejecting booleans and other coercions."""
    if value is None:
        return None
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, str):
        value = value.strip()
        if value.isdecimal():
            return int(value)
    return _INVALID_PAGE


def _validated_citations(citations, docs):
    """Return only citations backed by retrieved metadata; None means malformed/invalid."""
    if not isinstance(citations, list):
        return None

    locations = set()
    sources = set()
    for doc in docs:
        metadata = doc.metadata
        source = metadata.get("source")
        page = _citation_page(metadata.get("page"))
        if not isinstance(source, str) or not source.strip() or page is _INVALID_PAGE:
            continue
        source = source.strip()
        locations.add((source, page))
        sources.add(source)

    normalized = []
    seen = set()
    for citation in citations:
        if isinstance(citation, str):
            # Backwards compatibility for the former source-only citation contract.
            source = citation.strip()
            if not source or source not in sources:
                return None
            key = ("source", source)
            item = source
        elif isinstance(citation, dict) and set(citation) == {"source", "page"}:
            source = citation["source"]
            page = _citation_page(citation["page"])
            if not isinstance(source, str) or not source.strip() or page is _INVALID_PAGE:
                return None
            source = source.strip()
            if (source, page) not in locations:
                return None
            key = ("location", source, page)
            item = {"source": source, "page": page}
        else:
            return None
        if key not in seen:
            normalized.append(item)
            seen.add(key)
    return normalized


class PolicyRetriever(BaseRetriever):
    k: int = rag.TOP_K
    min_score: float = rag.MIN_SCORE

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        for filename in ("faiss.index", "chunks.json"):
            if not (rag.INDEX_DIR / filename).is_file():
                raise FileNotFoundError(f"Required MIDSTONE 6 FAISS index file is missing: {rag.INDEX_DIR / filename}")
        try:
            hits = rag.retrieve(query, self.k)
        except Exception as exc:
            raise RuntimeError(f"Unable to retrieve from the MIDSTONE 6 FAISS index: {exc}") from exc
        documents = []
        for score, chunk in hits:
            if float(score) < self.min_score:
                continue
            metadata = dict(getattr(chunk, "metadata", {}) or {})
            metadata.update({"source": chunk.source, "page": chunk.page, "score": float(score)})
            documents.append(Document(page_content=chunk.text, metadata=metadata))
        return documents


def _format(docs: list[Document]) -> str:
    return "\n\n".join(wrap_untrusted(
        f"SOURCE: {d.metadata['source']}; PAGE: {d.metadata['page']}\n{d.page_content}",
        d.metadata["source"]) for d in docs)


def rag_chain(llm=None):
    """question -> retriever -> grounded prompt -> model -> P4 JSON."""
    with open(rag.PROMPT, encoding="utf-8") as f:
        system = f.read() + "\n" + canary_line()
    prompt = ChatPromptTemplate.from_messages([
        ("system", "{system}"),
        ("human", "Document extracts:\n{context}\n\nQuestion: {question}")])
    model = prompt | (llm or chat_model()) | StrOutputParser()
    retriever = PolicyRetriever()

    def run(question: str) -> dict:
        docs = retriever.invoke(question)
        if not docs:
            return dict(rag.REFUSAL)
        try:
            out = parse_json(model.invoke({"system": system, "context": _format(docs), "question": question}))
        except (TypeError, ValueError):
            return dict(rag.REFUSAL)
        required = {"answer", "citations", "answer_days", "refused"}
        if set(out) != required:
            return dict(rag.REFUSAL)
        answer = out["answer"]
        days = out["answer_days"]
        if (not isinstance(answer, str) or not answer.strip() or not isinstance(out["refused"], bool)
                or (days is not None and (not isinstance(days, int) or isinstance(days, bool)))):
            return dict(rag.REFUSAL)
        cited = _validated_citations(out["citations"], docs)
        if out["refused"] or not cited:
            return dict(rag.REFUSAL)
        if guard_output(answer) != answer:
            return dict(rag.REFUSAL)
        return {"answer": answer, "citations": cited, "answer_days": days, "refused": False}

    return run
