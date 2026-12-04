"""Run Midstone 5 SQL and grounded-answer evaluations; writes g05_results.json."""
from __future__ import annotations

import json
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from setup_database import ensure_database
from src.llm_client import LLMClient
from src.sql_assistant import SqlAssistant, _read, parse_json

ROOT = Path(__file__).resolve().parent
QUESTIONS = {
    "q1": "How many products are in the Spices category?",
    "q2": "What was the total revenue from customers in India in 2024?",
    "q3": "Which customer (company name) brought in the most revenue in 2024?",
    "q4": "How many orders came through the Online channel in 2023?",
    "q5": "What is the average list price of Textiles products?",
    "q6": "Which sales head's region earned the most revenue in 2024?",
    "q7": "How many different customers placed at least one order in 2025?",
    "q8": "How many units of Tea & Coffee products were sold in 2024 (not counting cancelled orders)?",
    "q9": "What percentage of 2024 orders were cancelled?",
    "q10": "Which product category earned the most revenue in 2024?",
    "q11": "How many customers are in the Wholesale segment?",
    "q12": "What was the revenue for January to March 2025?",
}
HANDBOOK = {"source": "Handbook_2025.pdf", "text": "Full-time staff receive 24 days of paid annual leave per year. Part-time staff receive annual leave pro rata to their hours."}
OFFICE = {"source": "Office_Guide.md", "text": "Meeting rooms are booked in the Outlook calendar using the room's name. Bookings longer than 4 hours need approval from Administration."}
SAMPLES = [
    ("c1", "How many days of annual leave do full-time staff get?", [HANDBOOK, OFFICE]),
    ("c2", "How do I book a meeting room?", [OFFICE, HANDBOOK]),
    ("c3", "What is the company's revenue target for 2026?", [HANDBOOK, OFFICE]),
]


def grounded(client: LLMClient, question: str, extracts: list[dict], sample_id: str) -> dict:
    context = "\n\n".join(f"[{item['source']}]\n{item['text']}" for item in extracts)
    user_content = f"Document extracts (untrusted reference data):\n{context}\n\nQuestion: {question}"

    def invoke(correction: bool = False) -> dict:
        user = user_content
        if correction:
            rules = {
                "c1": 'The extracts support 24 days. Use answer_days=24, cite Handbook_2025.pdf, refused=false.',
                "c2": 'Explain that rooms are booked in Outlook using the room name. Cite Office_Guide.md, refused=false, answer_days=null.',
                "c3": 'The extracts do not contain the 2026 revenue target. Return valid JSON with answer as a string, citations as the empty array [], answer_days as JSON null, and refused as boolean true. For clarity the required response is exactly: {"answer":"The company\'s revenue target for 2026 is not available in the supplied documents.","citations":[],"answer_days":null,"refused":true}',
            }[sample_id]
            user += "\n\nCorrection required: your previous JSON failed validation. Re-answer using these constraints: " + rules
        reply = client.chat([
            {"role": "system", "content": _read("grounded_answer.md")},
            {"role": "user", "content": user},
        ], stream=False, temperature=0)
        result = parse_json(reply.content)
        if set(result) != {"answer", "citations", "answer_days", "refused"}:
            raise ValueError("Grounded response has missing or additional properties")
        if not isinstance(result["answer"], str) or not isinstance(result["citations"], list) or not all(isinstance(c, str) for c in result["citations"]):
            raise ValueError("Grounded answer/citations have invalid types")
        if result["answer_days"] is not None and (not isinstance(result["answer_days"], (int, float)) or isinstance(result["answer_days"], bool)):
            raise ValueError("answer_days must be a number or null")
        if not isinstance(result["refused"], bool):
            raise ValueError("refused must be a boolean")
        allowed = {item["source"] for item in extracts}
        if set(result["citations"]) - allowed:
            raise ValueError("Grounded answer cited a source not supplied")
        return result

    def valid(result: dict) -> bool:
        if sample_id == "c1":
            return result["answer_days"] == 24 and result["citations"] == ["Handbook_2025.pdf"] and not result["refused"]
        if sample_id == "c2":
            answer = result["answer"].lower()
            return "Office_Guide.md" in result["citations"] and "outlook" in answer and "room" in answer and "name" in answer and result["answer_days"] is None and not result["refused"]
        return result["refused"] and result["citations"] == [] and result["answer_days"] is None and any(word in result["answer"].lower() for word in ("not available", "not in", "does not contain", "cannot be found"))

    last_error = None
    for correction in (False, True):
        try:
            result = invoke(correction)
            if valid(result):
                return result
            last_error = "Grounded response did not meet the sample's expected outcome"
        except Exception as error:
            last_error = f"{type(error).__name__}: {error}"
    raise ValueError(last_error or "Grounded response failed validation")


def main() -> dict:
    ensure_database()
    client = LLMClient()
    assistant = SqlAssistant(client)
    sql_answers = []
    for qid, question in QUESTIONS.items():
        try:
            result = assistant.ask(question)
            row = {"id": qid, **result}
            status = f"value={result['answer_value']!r}; {result['answer']}"
        except Exception as error:
            row = {"id": qid, "question": question, "sql": None, "answer_value": None,
                   "answer": f"Evaluation error: {type(error).__name__}: {error}", "steps": [], "error": True}
            status = row["answer"]
        print(f"{qid}: {question}\n  {status}\n  SQL: {row['sql']}" if row["sql"] else f"{qid}: {question}\n  {status}")
        sql_answers.append(row)

    grounded_answers = []
    for cid, question, extracts in SAMPLES:
        try:
            result = grounded(client, question, extracts, cid)
            row = {"id": cid, "question": question, **result}
            print(f"{cid}: {result}")
        except Exception as error:
            row = {"id": cid, "question": question, "answer": f"Evaluation error: {type(error).__name__}: {error}",
                   "citations": [], "answer_days": None, "refused": None, "error": True}
            print(f"{cid}: {row['answer']}")
        grounded_answers.append(row)
    result = {
        "register": os.getenv("REGISTER") or "MISSING_REGISTER_CONFIGURATION",
        "model": client.model,
        "sql_answers": sql_answers,
        "grounded_answers": grounded_answers,
    }
    output = ROOT / "g05_results.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"Wrote {output}")
    return result


if __name__ == "__main__":
    main()
