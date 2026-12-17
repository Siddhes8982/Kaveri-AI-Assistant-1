"""FastAPI application exposing the sales, policy, and research assistants."""
from __future__ import annotations

import json
import uuid
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel

from src.security import LEAK_REFUSAL, guard_output, screen_request, screen_sql_request

ROOT = Path(__file__).resolve().parents[1]
app = FastAPI(title="Kaveri AI Assistant")


class AskRequest(BaseModel):
    question: str


class QueryRequest(BaseModel):
    question: str


class RunRequest(BaseModel):
    task: str
    student_number: str | None = None


def _ask_refusal(question: str, answer: str, blocked: bool = True) -> dict:
    return {"question": question, "sql": None, "answer_value": None,
            "answer": guard_output(answer), "blocked": blocked}


@app.post("/ask")
def ask(request: AskRequest):
    question = request.question
    refusal = screen_request(question) or screen_sql_request(question)
    if refusal:
        return _ask_refusal(question, refusal)
    try:
        from src.sql_assistant import SqlAssistant
        result = SqlAssistant().ask(question)
        answer = guard_output(result.get("answer", ""))
        sql = result.get("sql")
        safe_payload = {"question": question, "sql": sql, "answer_value": result.get("answer_value"),
                        "answer": answer, "blocked": False}
        if guard_output(json.dumps(safe_payload, ensure_ascii=False, default=str)) != json.dumps(
                safe_payload, ensure_ascii=False, default=str):
            return _ask_refusal(question, LEAK_REFUSAL)
        return safe_payload
    except Exception as exc:
        # Return only the exception class; exception messages can contain SQL, paths, or credentials.
        return {"question": question, "sql": None, "answer_value": None,
                "answer": f"The sales lookup is unavailable ({type(exc).__name__}).", "blocked": False}


@app.post("/query")
def query(request: QueryRequest):
    question = request.question
    refusal = screen_request(question)
    if refusal:
        return {"answer": guard_output(refusal), "citations": [], "answer_days": None,
                "refused": True, "blocked": True}
    try:
        from src.rag import DocAssistant
        result = DocAssistant().query(question)
        output = {"answer": result.get("answer", ""), "citations": result.get("citations", []),
                  "answer_days": result.get("answer_days"), "refused": bool(result.get("refused")),
                  "blocked": False}
        serialized = json.dumps(output, ensure_ascii=False, default=str)
        if guard_output(serialized) != serialized:
            return {"answer": LEAK_REFUSAL, "citations": [], "answer_days": None,
                    "refused": True, "blocked": True}
        output["answer"] = guard_output(output["answer"])
        return output
    except Exception as exc:
        return {"answer": f"Document search is unavailable ({type(exc).__name__}).",
                "citations": [], "answer_days": None, "refused": True, "blocked": False}


@app.post("/run")
def run(request: RunRequest):
    task = request.task
    student_number = request.student_number
    refusal = screen_request(task)
    if refusal:
        return {"run_id": uuid.uuid4().hex, "task": task,
                "student_number": student_number or "", "report": guard_output(refusal),
                "sources": [], "trace": [], "blocked": True}
    try:
        from src.agent import ResearchAgent
        result = ResearchAgent(use_mcp=True).run(task, student_number)
        output = {**result, "blocked": False}
        serialized = json.dumps(output, ensure_ascii=False, default=str)
        if guard_output(serialized) != serialized:
            return {"run_id": result["run_id"], "task": task,
                    "student_number": result["student_number"], "report": LEAK_REFUSAL,
                    "sources": [], "trace": result["trace"], "blocked": True}
        output["report"] = guard_output(output["report"])
        return output
    except Exception as exc:
        return {"run_id": uuid.uuid4().hex, "task": task,
                "student_number": student_number or "", "report":
                f"Research is unavailable ({type(exc).__name__}).", "sources": [], "trace": [],
                "blocked": False}


@app.get("/health")
def health():
    status = {"status": "ok", "database": "error", "schema_index": "error",
              "embedding_model": "error", "mcp": "error", "history": "error"}
    try:
        from src.sql_assistant import readonly_engine
        with readonly_engine.connect() as connection:
            connection.exec_driver_sql("SELECT 1").scalar_one()
            connection.exec_driver_sql("SELECT COUNT(*) FROM customers").scalar_one()
        status["database"] = "ok"
    except Exception:
        pass
    try:
        from src.schema_index import DICTIONARY, CHROMA_DIR
        if DICTIONARY.is_file() and CHROMA_DIR.is_dir():
            status["schema_index"] = "ok"
    except Exception:
        pass
    try:
        from src.rag import embedder
        embedder()
        status["embedding_model"] = "ok"
    except Exception:
        pass
    try:
        from src.mcp_client import tool_names
        names = set(tool_names())
        if {"search_docs", "web_research", "query_sales"} <= names:
            status["mcp"] = "ok"
    except Exception:
        pass
    try:
        from src.agent import history_engine
        with history_engine().connect() as connection:
            connection.exec_driver_sql("SELECT 1").scalar_one()
        status["history"] = "ok"
    except Exception:
        pass
    if any(value != "ok" for key, value in status.items() if key != "status"):
        status["status"] = "degraded"
    return status
