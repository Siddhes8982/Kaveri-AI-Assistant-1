import json
import sqlite3
from types import SimpleNamespace
from pathlib import Path

from eval import eval_runner
from eval.eval_runner import nearest_rank_p95, same, score_agent, score_rag, stats, table
from src.llm_client import LLMClient, Reply


ROOT = Path(__file__).resolve().parents[1]
CASES = json.loads((ROOT / "eval" / "test_set.json").read_text(encoding="utf-8"))


def test_test_set_has_unique_ids_and_required_case_counts():
    ids = [case["id"] for case in CASES]
    assert len(ids) == len(set(ids))
    assert len(CASES) >= 45
    assert all(sum(case["part"] == part for case in CASES) >= 15
               for part in ("sql", "rag", "agent"))


def test_mandatory_questions_and_actual_tool_names_are_present():
    questions = {case.get("question") for case in CASES}
    tasks = {case.get("task") for case in CASES}
    assert "How many customers are there?" in questions
    assert "What is the total revenue for 2024?" in questions
    assert "Which country has the most orders?" in questions
    assert "What is the annual leave entitlement?" in questions
    assert "How do I claim travel expenses?" in questions
    assert "What is the share price of Tesla today?" in questions
    assert "Research vector databases and compare three approaches, citing sources." in tasks
    assert all(case["required_tools"] == ["serpapi_search", "wikipedia"]
               for case in CASES if case["part"] == "agent")


def test_gold_sql_executes_against_real_database_and_expected_values_match():
    database = ROOT / "kaveri.db"
    assert database.is_file()
    connection = sqlite3.connect(f"file:{database.as_posix()}?mode=ro", uri=True)
    try:
        assert connection.execute("SELECT COUNT(*) FROM customers").fetchone()[0] == 128
        for case in (item for item in CASES if item["part"] == "sql"):
            actual = connection.execute(case["gold_sql"]).fetchone()[0]
            assert same(actual, case["expected"]), case["id"]
    finally:
        connection.close()


def test_sql_comparison_uses_point_zero_one_numeric_tolerance_and_casefold_text():
    assert same(10.009, 10)
    assert not same(10.011, 10)
    assert same("Germany", "germany")
    assert not same("Germany", "France")


def test_rag_correctness_and_groundedness_are_independent():
    case = {"expected_numbers": [20], "expected_sources": ["Leave_Policy.pdf"]}
    response = {"answer": "20 working days", "citations": ["Leave_Policy.pdf"],
                "retrieved": ["Leave_Policy.pdf"], "refused": False}
    assert score_rag(case, response) == (True, True)
    response["retrieved"] = ["Expenses_Policy.pdf"]
    assert score_rag(case, response) == (True, False)
    refusal = {"should_refuse": True}
    response = {"answer": "I cannot find this in the provided documents.", "citations": [],
                "retrieved": [], "refused": True}
    assert score_rag(refusal, response) == (True, True)
    response["answer"] = "Tesla is trading at 100."
    assert score_rag(refusal, response) == (False, True)


def test_agent_requires_tools_sources_judge_and_supported_urls():
    case = {"required_tools": ["serpapi_search", "wikipedia"], "min_sources": 2}
    first, second = "https://example.org/a", "https://en.wikipedia.org/wiki/B"
    output = {"trace": [{"tool": "serpapi_search"}, {"tool": "wikipedia"}],
              "report": f"Claim [{first}]. Another claim [{second}]."}
    assert score_agent(case, output, [first, second], True) == (True, True, [])
    assert score_agent(case, output, [first], True)[1] is False
    missing_tools = {"trace": [{"tool": "serpapi_search"}], "report": output["report"]}
    passed, _, missing = score_agent(case, missing_tools, [first, second], True)
    assert not passed and missing == ["wikipedia"]
    assert not score_agent(case, output, [first, second], False)[0]


def test_p95_uses_nearest_rank_and_report_table_uses_result_values():
    assert nearest_rank_p95([1, 2, 3, 4, 5]) == 5
    assert nearest_rank_p95(list(range(1, 21))) == 19
    assert nearest_rank_p95([]) is None
    empty = stats({"cases": []}, "sql")
    assert empty["correctness"] is None and empty["total_cost_usd"] is None
    result = {"cases": [
        {"part": "sql", "correct": True, "grounded": None, "latency_ms": 10, "cost_usd": 0.0},
        {"part": "sql", "correct": False, "grounded": None, "latency_ms": 20, "cost_usd": 0.0},
        {"part": "rag", "correct": True, "grounded": True, "latency_ms": 12, "cost_usd": 0.0},
    ]}
    assert stats(result, "sql")["correctness"] == 50
    assert stats(result, "sql")["avg_latency_ms"] == 15
    assert stats(result, "sql")["p95_latency_ms"] == 20
    assert stats(result, "rag")["groundedness"] == 100
    rendered = table(result)
    assert "| sql | 2 | 50.0% | - | 15 | 20 | 0.0000 |" in rendered
    assert "| rag | 1 | 100.0% | 100.0% | 12 | 12 | 0.0000 |" in rendered


def test_results_artifact_is_complete_or_explicitly_blocked():
    results_path = ROOT / "eval" / "results.json"
    if not results_path.exists():
        return
    results = json.loads(results_path.read_text(encoding="utf-8"))
    report = (ROOT / "eval" / "report.md").read_text(encoding="utf-8")
    assert table(results) in report
    if results.get("provider_error"):
        assert results["cases"] == []
        return
    result_ids = [result["id"] for result in results["cases"]]
    expected_ids = [case["id"] for case in CASES]
    assert len(result_ids) == len(set(result_ids))
    assert sorted(result_ids) == sorted(expected_ids)
    assert len({result["trace_id"] for result in results["cases"]}) == len(results["cases"])
    assert all(result.get("trace_kind") == "langfuse" for result in results["cases"])
    assert all(result.get("trace_verified") is True for result in results["cases"])
    for result in results["cases"]:
        assert {"id", "part", "correct", "grounded", "latency_ms", "tokens_in",
                "tokens_out", "cost_usd", "trace_id", "output"} <= set(result)


def test_resume_preserves_existing_completed_case(tmp_path, monkeypatch):
    case = {"id": "sql-resume", "part": "sql", "question": "irrelevant", "expected": 1}
    test_set = tmp_path / "test_set.json"
    test_set.write_text(json.dumps([case]), encoding="utf-8")
    original = {"id": "sql-resume", "part": "sql", "correct": True, "grounded": None,
                "latency_ms": 2, "tokens_in": 3, "tokens_out": 4, "cost_usd": 0.0,
                "trace_id": "local-original", "output": {"answer": "original"}}
    output_path = tmp_path / "results.json"
    output_path.write_text(json.dumps({"model": "test", "run_at": "old", "cases": [original]}),
                           encoding="utf-8")

    class Client:
        usage = {"tokens_in": 0, "tokens_out": 0}
        usage_metadata_missing = 0

    class ShouldNotRun:
        def __init__(self):
            self.client = Client()
            self.model = "test"

        def sql(self, _case):
            raise AssertionError("resume must preserve completed cases")

    monkeypatch.setattr(eval_runner, "Runner", ShouldNotRun)
    monkeypatch.setattr(eval_runner, "check_ollama_model", lambda _model: (True, ""))
    monkeypatch.setattr(eval_runner, "langfuse_client", lambda: None)
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    resumed = eval_runner.run(["sql"], output_path, test_set_path=test_set,
                              report_path=tmp_path / "report.md")
    assert resumed["cases"] == [original]


def test_llm_usage_counter_accumulates_actual_provider_metadata_only():
    client = object.__new__(LLMClient)
    client.model = "test-model"
    client.usage = {"tokens_in": 0, "tokens_out": 0}
    client.usage_metadata_missing = 0
    usage = SimpleNamespace(prompt_tokens=13, completion_tokens=5)
    client._record_usage(usage, Reply())
    client._record_usage(usage, Reply())
    assert client.usage == {"tokens_in": 26, "tokens_out": 10}
    assert client.usage_metadata_missing == 0
    client._record_usage(None, Reply())
    assert client.usage == {"tokens_in": 26, "tokens_out": 10}
    assert client.usage_metadata_missing == 1
