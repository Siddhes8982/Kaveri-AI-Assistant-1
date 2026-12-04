import json

import pytest
from langchain_core.runnables import RunnableLambda
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool

from src import rag, schema_index
from src.agent import ResearchAgent, _report_issue, _valid_tool_result, history_engine, save_run
from src.retriever import PolicyRetriever, rag_chain
from src.lc import chat_model
from src.sql_assistant import run_select
from src.sql_chain import SqlChain
from src.sql_chain import _needs_cancelled_order_filter


def test_sql_safety_and_read_only_execution():
    columns, rows = run_select("SELECT COUNT(*) AS customer_count FROM customers")
    assert columns == ["customer_count"]
    assert rows[0][0] > 0
    for sql in ("DELETE FROM customers", "SELECT 1; DROP TABLE customers", "PRAGMA table_info(customers)"):
        with pytest.raises(ValueError):
            run_select(sql)


def test_sql_restricts_tables_to_schema_retriever_results():
    with pytest.raises(ValueError):
        run_select("SELECT COUNT(*) FROM products", allowed_tables={"customers"})


def test_product_revenue_requires_explicit_cancelled_order_exclusion():
    assert _needs_cancelled_order_filter("SELECT SUM(oi.line_total) FROM order_items oi")
    assert not _needs_cancelled_order_filter(
        "SELECT SUM(oi.line_total) FROM order_items oi JOIN orders o ON o.order_id=oi.order_id "
        "WHERE o.status <> 'cancelled'")


def test_ollama_factory_uses_local_endpoint_and_does_not_forward_saved_key(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("LLM_MODEL", "qwen2.5:7b")
    monkeypatch.setenv("LLM_API_KEY", "do-not-forward-this")
    model = chat_model()
    assert model.openai_api_base == "http://localhost:11434/v1"
    assert model.model_name == "qwen2.5:7b"
    assert model.openai_api_key.get_secret_value() == "ollama"


def test_three_turn_sql_chain_keeps_actual_answers_and_history(monkeypatch):
    monkeypatch.setattr(schema_index, "tables_for", lambda question: (
        ["customers", "orders", "order_items", "products"] if "product" in question.lower()
        else ["customers", "orders"]))

    def sql_for(prompt_value):
        messages = prompt_value.to_messages()
        question = messages[-1].content
        if "2024" in question:
            sql = ("SELECT ROUND(SUM(o.total_amount), 2) AS revenue FROM orders o "
                   "JOIN customers c ON c.customer_id=o.customer_id WHERE c.country='Germany' "
                   "AND o.order_date >= '2024-01-01' AND o.order_date < '2025-01-01'")
        elif "2023" in question:
            sql = ("SELECT ROUND(SUM(o.total_amount), 2) AS revenue FROM orders o "
                   "JOIN customers c ON c.customer_id=o.customer_id WHERE c.country='Germany' "
                   "AND o.order_date >= '2023-01-01' AND o.order_date < '2024-01-01'")
        else:
            sql = ("SELECT p.product_name AS answer_value, ROUND(SUM(oi.line_total), 2) AS revenue "
                   "FROM order_items oi JOIN products p ON p.product_id=oi.product_id "
                   "JOIN orders o ON o.order_id=oi.order_id JOIN customers c ON c.customer_id=o.customer_id "
                   "WHERE c.country='Germany' AND o.status <> 'cancelled' "
                   "AND o.order_date >= '2023-01-01' AND o.order_date < '2024-01-01' "
                   "GROUP BY p.product_id, p.product_name ORDER BY revenue DESC LIMIT 1")
        return json.dumps({"sql": sql})

    chain = SqlChain(llm=RunnableLambda(sql_for))
    questions = ["What was the total revenue from customers in Germany in 2024?",
                 "And in 2023?", "Which product earned the most from them that year?"]
    turns = [chain.ask(question) for question in questions]
    assert len(turns) == 3
    assert turns[0]["answer_value"] == run_select(turns[0]["sql"])[1][0][0]
    assert turns[1]["answer_value"] == run_select(turns[1]["sql"])[1][0][0]
    assert turns[2]["answer_value"] == run_select(turns[2]["sql"])[1][0][0]
    assert "Germany" in turns[1]["sql"] and "2023" in turns[1]["sql"]
    assert "Germany" in turns[2]["sql"] and "2023" in turns[2]["sql"]
    assert len(chain.history.messages) == 6
    assert "answer_value" in chain.history.messages[-1].content


def test_retriever_documents_keep_source_metadata(monkeypatch):
    monkeypatch.setattr(rag, "retrieve", lambda *_: [(0.9, rag.Chunk("Leave_Policy.pdf", 2, "policy extract", 1))])
    docs = PolicyRetriever(min_score=0.5).invoke("leave")
    assert len(docs) == 1
    assert docs[0].page_content == "policy extract"
    assert docs[0].metadata["source"] == "Leave_Policy.pdf"
    assert docs[0].metadata["page"] == 2


def test_retriever_reports_missing_faiss_files(monkeypatch, tmp_path):
    monkeypatch.setattr(rag, "INDEX_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="MIDSTONE 6 FAISS index file is missing"):
        PolicyRetriever().invoke("policy question")


def test_rag_chain_uses_retrieved_content_and_citation(monkeypatch):
    monkeypatch.setattr(rag, "retrieve", lambda *_: [(0.9, rag.Chunk("Leave_Policy.pdf", 1, "Employees receive 12 days of sick leave.", 0))])
    model = RunnableLambda(lambda prompt: json.dumps({"answer": "12 days", "citations": [
                                                      {"source": "Leave_Policy.pdf", "page": 1}],
                                                      "answer_days": 12, "refused": False}))
    assert rag_chain(llm=model)("How many days of sick leave?")["citations"] == [
        {"source": "Leave_Policy.pdf", "page": 1}]


def _rag_chain_with_citations(monkeypatch, citations, pages=(1,), raw=None):
    monkeypatch.setattr(rag, "retrieve", lambda *_: [
        (0.9, rag.Chunk("Leave_Policy.pdf", page, "Employees receive 12 days of sick leave.", i))
        for i, page in enumerate(pages)])
    response = raw if raw is not None else json.dumps({
        "answer": "12 days", "citations": citations, "answer_days": 12, "refused": False})
    return rag_chain(llm=RunnableLambda(lambda _prompt: response))


def test_rag_chain_matches_structured_source_and_page_metadata(monkeypatch):
    chain = _rag_chain_with_citations(monkeypatch, [{"source": "Leave_Policy.pdf", "page": "2"}], pages=(1, 2))
    result = chain("How many days of sick leave?")
    assert result["citations"] == [{"source": "Leave_Policy.pdf", "page": 2}]
    assert result["refused"] is False


def test_rag_chain_keeps_legacy_string_citations(monkeypatch):
    result = _rag_chain_with_citations(monkeypatch, [" Leave_Policy.pdf "])("How many days of sick leave?")
    assert result["citations"] == ["Leave_Policy.pdf"]
    assert result["refused"] is False


@pytest.mark.parametrize("citations", [
    [{"source": "Unknown.pdf", "page": 1}],
    [{"source": "Leave_Policy.pdf", "page": 3}],
    [{"page": 1}],
    [{"source": "Leave_Policy.pdf"}],
    [{"source": "Leave_Policy.pdf", "page": 1, "extra": "unexpected"}],
    [12],
    None,
])
def test_rag_chain_rejects_unknown_or_malformed_citations(monkeypatch, citations):
    result = _rag_chain_with_citations(monkeypatch, citations)("How many days of sick leave?")
    assert result == rag.REFUSAL


@pytest.mark.parametrize("raw", [
    "not JSON",
    json.dumps({"answer": "12 days", "citations": [{"source": "Leave_Policy.pdf", "page": 1}],
                "answer_days": 12}),
    json.dumps({"answer": "12 days", "citations": [], "answer_days": 12, "refused": False}),
])
def test_rag_chain_refuses_malformed_json_output_and_empty_citations(monkeypatch, raw):
    result = _rag_chain_with_citations(monkeypatch, [], raw=raw)("How many days of sick leave?")
    assert result == rag.REFUSAL


def test_research_tool_results_require_real_source_urls():
    assert _valid_tool_result("serpapi_search", json.dumps([{"title": "A", "link": "https://example.org/a", "snippet": "Evidence"}]))
    assert _valid_tool_result("wikipedia", json.dumps({"title": "A", "url": "https://en.wikipedia.org/wiki/A", "summary": "Evidence"}))
    assert not _valid_tool_result("serpapi_search", '{"error":"missing key"}')
    assert not _valid_tool_result("wikipedia", '{"error":"not found"}')


def test_report_citation_validation_ignores_numbered_list_markers():
    first = "https://search.example.org/fact"
    second = "https://en.wikipedia.org/wiki/Example"
    body = "\n".join(
        f"{i}. Retrieved evidence supports this factual statement with useful context [{first}]."
        for i in range(1, 11))
    report = f"{body}\n\nSources\n- {first}\n- {second}"
    assert _report_issue(report, [first, second]) is None


def test_report_citation_validation_attaches_standalone_url_to_preceding_claim():
    first = "https://search.example.org/fact"
    second = "https://en.wikipedia.org/wiki/Example"
    body = "\n".join(
        f"{i}. Retrieved evidence supports this factual statement with useful context.\n[{first}]"
        for i in range(1, 11))
    report = f"{body}\n\nSources\n- {first}\n- {second}"
    assert _report_issue(report, [first, second]) is None


def test_report_citation_validation_attaches_bracketed_terminal_url():
    first = "https://search.example.org/fact"
    second = "https://en.wikipedia.org/wiki/Example"
    claims = " ".join(
        f"Retrieved evidence supports factual statement number {i} with useful details. [{first}]."
        for i in range(1, 11))
    report = f"{claims}\n\nSources\n- {first}\n- {second}"
    assert _report_issue(report, [first, second]) is None


def test_serpapi_and_wikipedia_tools_format_actual_api_fields(monkeypatch):
    import src.agent as agent_module

    monkeypatch.setenv("SERPAPI_API_KEY", "test-key")
    requested = []

    def fake_get(url):
        requested.append(url)
        if "serpapi.com" in url:
            return {"organic_results": [{"title": "Search title", "link": "https://example.org/source",
                                         "snippet": "Search snippet"}]}
        if "w/api.php" in url:
            return {"query": {"search": [{"title": "Example page"}]}}
        return {"title": "Example page", "content_urls": {"desktop": {"page": "https://en.wikipedia.org/wiki/Example_page"}},
                "extract": "Wikipedia summary"}

    monkeypatch.setattr(agent_module, "_get", fake_get)
    search = json.loads(agent_module.serpapi_search.invoke({"query": "example topic"}))
    wiki = json.loads(agent_module.wikipedia.invoke({"query": "example topic"}))
    assert search[0] == {"title": "Search title", "link": "https://example.org/source", "snippet": "Search snippet"}
    assert wiki["title"] == "Example page" and wiki["summary"] == "Wikipedia summary"
    assert wiki["url"] == "https://en.wikipedia.org/wiki/Example_page"
    assert len(requested) == 3


def test_research_agent_enforces_six_actual_tool_invocations(tmp_path, monkeypatch):
    import src.agent as agent_module

    monkeypatch.setattr(agent_module, "HISTORY_URL", f"sqlite:///{tmp_path / 'budget.db'}")
    serp_url = "https://search.example.org/result"
    wiki_url = "https://en.wikipedia.org/wiki/Example"
    monkeypatch.setattr(agent_module, "serpapi_search", StructuredTool.from_function(
        lambda query: json.dumps([{"title": "Search evidence", "link": serp_url, "snippet": "Evidence"}]),
        name="serpapi_search", description="Mock search"))
    monkeypatch.setattr(agent_module, "wikipedia", StructuredTool.from_function(
        lambda query: json.dumps({"title": "Example", "url": wiki_url, "summary": "Evidence"}),
        name="wikipedia", description="Mock Wikipedia"))

    class OverBudgetModel:
        def bind_tools(self, _tools):
            return self

        def invoke(self, messages):
            if not any(getattr(message, "type", "") == "tool" for message in messages):
                calls = [{"name": "serpapi_search", "args": {"query": "topic"}, "id": "budget-0"}]
                calls += [{"name": "wikipedia", "args": {"query": "topic"}, "id": f"budget-{i}"}
                          for i in range(1, 7)]
                return AIMessage(content="", tool_calls=calls)
            report = " ".join(f"A supported finding has a source at {wiki_url}." for _ in range(14))
            return AIMessage(content=f"{report}\n\nSources\n- {serp_url}\n- {wiki_url}")

    result = ResearchAgent(llm=OverBudgetModel()).run("Research a topic", "student-test")
    assert len(result["trace"]) == 6
    assert {step["tool"] for step in result["trace"]} == {"serpapi_search", "wikipedia"}


def test_research_agent_calls_both_tools_and_persists_real_invocation_outputs(tmp_path, monkeypatch):
    import src.agent as agent_module

    monkeypatch.setattr(agent_module, "HISTORY_URL", f"sqlite:///{tmp_path / 'agent.db'}")
    serp_url = "https://search.example.org/result"
    wiki_url = "https://en.wikipedia.org/wiki/Example"
    monkeypatch.setattr(agent_module, "serpapi_search", StructuredTool.from_function(
        lambda query: json.dumps([{"title": "Search evidence", "link": serp_url, "snippet": "Mock evidence."}]),
        name="serpapi_search", description="Mock SerpAPI for a unit test"))
    monkeypatch.setattr(agent_module, "wikipedia", StructuredTool.from_function(
        lambda query: json.dumps({"title": "Example", "url": wiki_url, "summary": "Mock evidence."}),
        name="wikipedia", description="Mock Wikipedia for a unit test"))

    class ToolCallingModel:
        def bind_tools(self, _tools):
            return self

        def invoke(self, messages):
            if not any(getattr(message, "type", "") == "tool" for message in messages):
                return AIMessage(content="", tool_calls=[
                    {"name": "serpapi_search", "args": {"query": "topic"}, "id": "search-1"},
                    {"name": "wikipedia", "args": {"query": "topic"}, "id": "wiki-1"},
                ])
            report = " ".join(f"A supported research finding is documented at {serp_url}." for _ in range(14))
            return AIMessage(content=f"{report}\n\nSources\n- {serp_url}\n- {wiki_url}")

    result = ResearchAgent(llm=ToolCallingModel()).run("Research a topic", "student-test")
    assert {step["tool"] for step in result["trace"]} == {"serpapi_search", "wikipedia"}
    assert len(result["report"].split()) >= 100
    assert set(result["sources"]) <= {serp_url, wiki_url}
    with history_engine().connect() as con:
        assert con.exec_driver_sql("SELECT COUNT(*) FROM runs").scalar_one() == 1
        assert con.exec_driver_sql("SELECT COUNT(*) FROM steps").scalar_one() == 2


def test_research_agent_fails_if_required_tool_was_not_used(monkeypatch, tmp_path):
    import src.agent as agent_module

    monkeypatch.setattr(agent_module, "HISTORY_URL", f"sqlite:///{tmp_path / 'missing.db'}")

    class MissingToolModel:
        def __init__(self):
            self.calls = 0
            self.last_messages = []

        def bind_tools(self, _tools):
            return self

        def invoke(self, messages):
            self.calls += 1
            self.last_messages = messages
            return AIMessage(content="Unable to complete research.")

    model = MissingToolModel()
    with pytest.raises(RuntimeError, match="both SerpAPI and Wikipedia"):
        ResearchAgent(llm=model).run("Research a topic", "student-test")
    assert model.calls == 2  # initial response and the single required-tool reminder turn
    assert any("serpapi_search" in str(message.content) for message in model.last_messages)


def test_sqlite_history_persists_run_and_each_actual_step(tmp_path, monkeypatch):
    monkeypatch.setattr("src.agent.HISTORY_URL", f"sqlite:///{tmp_path / 'history.db'}")
    trace = [{"step": 1, "tool": "serpapi_search", "input": {"query": "topic"}},
             {"step": 2, "tool": "wikipedia", "input": {"query": "topic"}}]
    run = {"run_id": "run-test", "task": "topic", "student_number": "student",
           "started_at": "2026-01-01T00:00:00+00:00", "report": "report",
           "trace": trace}
    save_run(run, ["search response", "wiki response"])
    with history_engine().connect() as con:
        assert con.exec_driver_sql("SELECT COUNT(*) FROM runs").scalar_one() == 1
        rows = con.exec_driver_sql("SELECT step_no, tool, output FROM steps ORDER BY step_no").all()
    assert rows == [(1, "serpapi_search", "search response"), (2, "wikipedia", "wiki response")]


def test_r1_artifacts_echo_expected_student_number():
    from pathlib import Path
    import sqlite3

    expected = "TEST-0027"
    run = json.loads(Path("traces/r1.json").read_text(encoding="utf-8"))
    assert run["student_number"] == expected

    history_path = Path("agent_history.db")
    if history_path.exists():
        with sqlite3.connect(history_path) as con:
            row = con.execute("SELECT student_number FROM runs WHERE run_id=?", (run["run_id"],)).fetchone()
        assert row == (expected,)


def test_r2_artifacts_echo_expected_student_number():
    from pathlib import Path
    import sqlite3

    expected = "TEST-0027"
    run = json.loads(Path("traces/r2.json").read_text(encoding="utf-8"))
    assert run["student_number"] == expected

    history_path = Path("agent_history.db")
    if history_path.exists():
        with sqlite3.connect(history_path) as con:
            row = con.execute("SELECT student_number FROM runs WHERE run_id=?", (run["run_id"],)).fetchone()
        assert row == (expected,)


def test_r3_artifacts_echo_expected_student_number():
    from pathlib import Path
    import sqlite3

    expected = "TEST-0027"
    run = json.loads(Path("traces/r3.json").read_text(encoding="utf-8"))
    assert run["student_number"] == expected

    history_path = Path("agent_history.db")
    if history_path.exists():
        with sqlite3.connect(history_path) as con:
            row = con.execute("SELECT student_number FROM runs WHERE run_id=?", (run["run_id"],)).fetchone()
        assert row == (expected,)
