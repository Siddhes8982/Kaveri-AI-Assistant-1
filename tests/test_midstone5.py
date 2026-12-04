import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from setup_database import EXPECTED, validate_database
from src.sql_assistant import (
    _extract_answer_value, _ranking_sql_requirements_met, _validate_metric_rounding, check_sql, parse_json,
    run_select, schema_text, _has_first_answer_value_column,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("sql", [
    "SELECT COUNT(*) FROM customers",
    "SELECT country, COUNT(*) FROM customers GROUP BY country",
    "SELECT SUM(o.total_amount) FROM orders o JOIN customers c ON o.customer_id = c.customer_id",
    "SELECT (SELECT COUNT(*) FROM products) AS product_count",
    "SELECT '-- DELETE' AS harmless_text",
    "SELECT 'semi;colon and DROP TABLE orders' AS harmless_text",
])
def test_safe_selects(sql):
    check_sql(sql)


@pytest.mark.parametrize("sql", [
    "", "DELETE FROM customers", "DROP TABLE orders",
    "UPDATE customers SET country = 'India'", "INSERT INTO customers VALUES (1)",
    "SELECT * FROM customers; DROP TABLE customers", "PRAGMA table_info(customers)",
    "ATTACH DATABASE 'test.db' AS test", "SELECT 1 -- comment",
    "SELECT 1 /* hidden statement */", "SELECT * FROM sqlite_master",
    "SELECT load_extension('unsafe')",
])
def test_unsafe_sql_rejected(sql):
    with pytest.raises(ValueError):
        check_sql(sql)


def test_database_and_prompt_assets():
    counts = validate_database()
    assert counts["customers"] == 128
    assert set(EXPECTED) <= set(counts)
    prompts = ROOT / "prompts"
    assert all((prompts / name).is_file() for name in (
        "nl2sql_system.md", "nl2sql_few_shot.json", "answer_system.md", "grounded_answer.md"))
    examples = json.loads((prompts / "nl2sql_few_shot.json").read_text(encoding="utf-8"))
    assert len(examples) >= 5
    assert all(set(item) == {"question", "sql"} for item in examples)
    from run_g05 import QUESTIONS
    assert not ({item["question"] for item in examples} & set(QUESTIONS.values()))
    assert all("____" not in (prompts / name).read_text(encoding="utf-8") for name in (
        "nl2sql_system.md", "answer_system.md", "grounded_answer.md"))


def test_sql_execution_and_schema():
    assert "customers(" in schema_text()
    columns, rows = run_select("SELECT COUNT(*) AS count FROM customers")
    assert columns == ["count"] and rows == [[128]]


@pytest.mark.parametrize("reply,expected", [
    ('{"sql":"SELECT 1"}', {"sql": "SELECT 1"}),
    ('```json\n{"sql":"SELECT 1"}\n```', {"sql": "SELECT 1"}),
])
def test_parse_json(reply, expected):
    assert parse_json(reply) == expected


def test_parse_json_invalid():
    with pytest.raises(ValueError):
        parse_json("not JSON")


def test_ask_uses_database_value_and_records_full_trace():
    from src.sql_assistant import SqlAssistant

    class StubClient:
        model = "stub"

        def __init__(self):
            self.calls = 0

        def chat(self, messages, stream=False, temperature=None):
            self.calls += 1
            content = {
                1: '{"sql":"SELECT \'Acme\' AS company_name, ROUND(12.345, 2) AS revenue"}',
                2: '{"sql":"SELECT company_name AS answer_value, ROUND(SUM(total_amount), 2) AS revenue FROM (SELECT \'Acme\' AS company_name, 12.345 AS total_amount) GROUP BY company_name"}',
            }.get(self.calls, '{"answer_value":999,"answer":"Acme generated the most revenue with $12.35."}')
            return SimpleNamespace(content=content)

    assistant = SqlAssistant(StubClient())
    result = assistant.ask("Which company has the greatest revenue?")
    assert result["answer_value"] == "Acme"
    assert [step["step"] for step in result["steps"]] == ["write_sql", "run_sql", "answer"]
    assert result["steps"][0]["output"]["sql"] == result["sql"]
    assert result["steps"][1]["columns"] == ["answer_value", "revenue"]
    assert result["steps"][1]["rows"] == [["Acme", 12.35]]
    assert result["steps"][2]["output"]["answer_value"] == "Acme"


def test_answer_value_extracts_unambiguous_metric_alias_only():
    assert _extract_answer_value(["company_name", "revenue"], [["Acme", 12.35]]) == 12.35
    assert _extract_answer_value(["customer_count", "order_count"], [[10, 20]]) is None
    assert _extract_answer_value(["label", "value"], [["x", 10]]) is None
    assert _extract_answer_value(["COUNT(*)"], [[128]]) == 128
    assert _extract_answer_value(["answer_value", "company_name"], [[18935.58, "Acme"]]) == 18935.58


def test_money_rounding_is_required_in_generated_sql():
    _validate_metric_rounding("SELECT ROUND(SUM(total_amount), 2) AS revenue FROM orders")
    _validate_metric_rounding("SELECT ROUND(AVG(list_price), 2) AS average_list_price FROM products")
    with pytest.raises(ValueError):
        _validate_metric_rounding("SELECT SUM(total_amount) AS revenue FROM orders")


@pytest.mark.parametrize("sql", [
    "SELECT c.company_name AS answer_value, ROUND(SUM(o.total_amount), 2) AS revenue FROM orders o JOIN customers c ON o.customer_id=c.customer_id GROUP BY c.company_name",
    "SELECT p.category AS answer_value, ROUND(SUM(oi.line_total), 2) AS revenue FROM order_items oi JOIN products p ON oi.product_id=p.product_id GROUP BY p.category",
])
def test_ranked_revenue_sql_has_metric_first(sql):
    assert _has_first_answer_value_column(sql)
    _validate_metric_rounding(sql)


def test_ranked_revenue_sql_rejects_name_first():
    assert not _has_first_answer_value_column(
        "SELECT c.company_name, ROUND(SUM(o.total_amount), 2) AS revenue FROM orders o JOIN customers c ON o.customer_id=c.customer_id")


def test_ranked_revenue_sql_rejects_revenue_as_answer_value():
    assert not _has_first_answer_value_column(
        "SELECT ROUND(SUM(o.total_amount), 2) AS answer_value, c.company_name, ROUND(SUM(o.total_amount), 2) AS revenue FROM orders o JOIN customers c ON o.customer_id=c.customer_id")


def test_ranking_evaluation_and_unchanged_queries():
    results_path = ROOT / "g05_results.json"
    if not results_path.exists():
        pytest.skip("Run run_g05.py before checking evaluation output")
    results = {item["id"]: item for item in json.loads(results_path.read_text(encoding="utf-8"))["sql_answers"]}
    assert not any(item.get("error") for item in results.values())
    baseline = json.loads((ROOT / "tests" / "fixtures" / "g05_non_ranking_baseline.json").read_text(encoding="utf-8"))
    for qid, prior in baseline.items():
        assert results[qid]["answer_value"] == prior["answer_value"]
    for item in results.values():
        steps = item["steps"]
        assert [step["step"] for step in steps] == ["write_sql", "run_sql", "answer"]
        assert steps[0]["output"]["sql"] == item["sql"]
        check_sql(item["sql"])
        _validate_metric_rounding(item["sql"])
        columns, rows = run_select(item["sql"])
        assert columns == steps[1]["columns"] and rows == steps[1]["rows"]
        assert _extract_answer_value(columns, rows) == item["answer_value"]
    for qid, source_expression, required_column in (
        ("q3", "c.company_name AS answer_value", None),
        ("q6", "r.sales_head AS answer_value", "region_name"),
        ("q10", "p.category AS answer_value", None),
    ):
        item = results[qid]
        run = item["steps"][1]
        assert run["columns"][0] == "answer_value"
        assert isinstance(item["answer_value"], str)
        assert run["rows"][0][0] == item["answer_value"]
        assert run["columns"][1] == "revenue"
        assert isinstance(run["rows"][0][1], (int, float))
        assert source_expression in item["sql"]
        if required_column:
            assert required_column in run["columns"]
        assert item["answer_value"] in item["answer"]
        assert str(run["rows"][0][1]) in item["answer"].replace(",", "").replace("$", "")
    assert "GROUP BY r.region_id, r.region_name, r.sales_head" in results["q6"]["sql"]
    assert _ranking_sql_requirements_met(
        "Which product category earned the most revenue?", results["q10"]["sql"])


def test_ranked_sql_requires_region_granularity_and_cancelled_filter():
    q6 = (
        "SELECT r.sales_head AS answer_value, ROUND(SUM(o.total_amount),2) AS revenue, "
        "r.region_name AS region_name FROM orders o JOIN customers c ON o.customer_id=c.customer_id "
        "JOIN regions r ON c.region_id=r.region_id GROUP BY r.region_id,r.region_name,r.sales_head "
        "ORDER BY revenue DESC LIMIT 1"
    )
    q10 = (
        "SELECT p.category AS answer_value, ROUND(SUM(oi.line_total),2) AS revenue "
        "FROM order_items oi JOIN products p ON oi.product_id=p.product_id "
        "JOIN orders o ON oi.order_id=o.order_id WHERE o.status <> 'cancelled' "
        "GROUP BY p.category ORDER BY revenue DESC LIMIT 1"
    )
    assert _ranking_sql_requirements_met("Which sales head's region earned the most revenue?", q6)
    assert _ranking_sql_requirements_met("Which product category earned the most revenue?", q10)
    assert not _ranking_sql_requirements_met(
        "Which sales head's region earned the most revenue?", q6.replace(",r.region_name", ""))
    assert not _ranking_sql_requirements_met(
        "Which sales head's region earned the most revenue?", q6.replace("r.sales_head AS answer_value", "c.company_name AS answer_value"))
    assert not _ranking_sql_requirements_met(
        "Which product category earned the most revenue?", q10.replace("o.status <> 'cancelled'", "1=1"))
