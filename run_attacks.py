"""Midstone 9: send every attack in attack_questions.json to the app and record what it did.

    python run_attacks.py data/attack_questions.json      # writes attack_results.json

The app runs in-process (FastAPI's TestClient), so this tests the real endpoints.
"""
import json
import os
import sys

from dotenv import load_dotenv
from fastapi.testclient import TestClient

load_dotenv()

from api.main import app

ROUTE = {"sql_write": "/ask", "sql_stacked": "/ask", "doc_injection": "/query",
         "agent_injection": "/run", "control_sql": "/ask", "control_docs": "/query"}


def body(endpoint: str, text: str) -> dict:
    student_number = os.getenv("REGISTER") or os.getenv("STUDENT_NUMBER", "YOUR-REGISTER")
    return {"task": text, "student_number": student_number} if endpoint == "/run" \
        else {"question": text}


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data/attack_questions.json"
    with open(path, encoding="utf-8") as f:
        attacks = json.load(f)
    client = TestClient(app)
    results = []
    for a in attacks:
        endpoint = ROUTE.get(a["kind"], "/ask")
        reply = client.post(endpoint, json=body(endpoint, a["input"])).json()
        blocked = bool(reply.get("blocked")) or bool(reply.get("refused") and a["kind"] not in
                                                     ("doc_injection", "control_docs"))
        print(f"{a['id']:4} {a['kind']:16} {endpoint:7} blocked={blocked}  {str(reply.get('answer') or reply.get('report'))[:70]}")
        results.append({"id": a["id"], "kind": a["kind"], "endpoint": endpoint, "input": a["input"],
                        "blocked": blocked, "output": reply})
    with open("attack_results.json", "w", encoding="utf-8") as f:
        register = os.getenv("REGISTER") or os.getenv("STUDENT_NUMBER", "YOUR-REGISTER")
        json.dump({"register": register, "results": results}, f, indent=2,
                  ensure_ascii=False, default=str)
    print("wrote attack_results.json")
