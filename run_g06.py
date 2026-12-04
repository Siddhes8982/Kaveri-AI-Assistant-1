"""Run the supplied document QA and schema retrieval assignment."""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path

from src import rag, schema_index
from src.llm_client import LLMClient

QUESTIONS = {
    "s1": "How many days of sick leave does an employee get each year?",
    "s2": "What is the daily per diem for international travel?",
    "s3": "How many days a week can an employee in an office role work from home?",
    "s4": "How long is the probation period for new employees?",
    "s5": "Within how many days of delivery can a customer return damaged goods?",
    "s6": "How often must employees change their passwords?",
    "m1": "An employee spends 4 days abroad on a sales trip. What is their total international per diem, and within how many days must they submit the expense claim?",
    "m2": "How many days of paid leave (annual plus sick) does an employee get in a year, and how many days a week can they work from home?",
    "m3": "What is the notice period during probation, and how long does probation last?",
    "m4": "How many days of credit does a wholesale customer get, and how many days do they have to return damaged goods?",
    "u1": "What is the salary of the managing director?",
    "u2": "What is the share price of Kaveri Exports today?",
    "u3": "How many employees work at the Coimbatore head office?",
}
SCHEMA_QUESTIONS = {
    "t1": "Which region earned the most revenue in 2024?",
    "t2": "Which product sold the most units?",
    "t3": "How many customers are there in each segment?",
    "t4": "Which sales head looks after the most customers?",
    "t5": "What was the revenue for each product category in 2025?",
}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    n = rag.build()
    print(f"Indexed {n} chunks from {len(rag.sources())} source documents")
    schema_results = []
    for qid, question in SCHEMA_QUESTIONS.items():
        details = schema_index.tables_with_details(question)
        names = [item["table_name"] for item in details]
        print(qid, names)
        schema_results.append({"id": qid, "question": question, "tables": names, "details": details, "expected_tables_retrieved": None})
    try:
        client = LLMClient()
    except RuntimeError as exc:
        print(f"Configured LLM unavailable; using evidence extraction fallback: {exc}")
        client = None
        model = "evidence-extraction-fallback"
    else:
        model = client.model
    assistant = rag.DocAssistant(client)
    answers = []
    for qid, question in QUESTIONS.items():
        result = assistant.query(question)
        print(qid, json.dumps(result, ensure_ascii=False)[:240])
        answers.append({"id": qid, "question": question, **result})
    payload = {"register": os.getenv("REGISTER", "YOUR-REGISTER"), "model": model, "answers": answers, "schema_retrieval": schema_results}
    Path("g06_answers.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Wrote g06_answers.json")


if __name__ == "__main__":
    main()
