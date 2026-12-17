"""Read-only natural-language SQL assistant for the Kaveri Exports database."""
from __future__ import annotations

import json
import os
import re
import sqlite3
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import make_url

from src.llm_client import LLMClient
from src.security import canary_line, check_sql as security_check_sql, guard_output

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
PROMPTS = ROOT / "prompts"
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///kaveri.db")
engine = create_engine(DATABASE_URL)


def _readonly_url(url: str) -> str:
    parsed = make_url(url)
    if parsed.get_backend_name() != "sqlite":
        return url
    database = parsed.database or "kaveri.db"
    if database == ":memory:":
        return url
    path = Path(database)
    if not path.is_absolute() and not database.startswith("file:"):
        path = ROOT / path
    uri = database if database.startswith("file:") else f"file:{path.as_posix()}"
    query = dict(parsed.query)
    query.update(mode="ro", uri="true")
    return str(parsed.set(database=uri, query=query))


readonly_engine = create_engine(_readonly_url(DATABASE_URL))


def _read(name: str) -> str:
    """Read one prompt from the project's prompts directory."""
    path = PROMPTS / name
    if not path.is_file():
        raise FileNotFoundError(f"Required prompt file is missing: {path}")
    return path.read_text(encoding="utf-8")


def schema_text() -> str:
    """Return the live database schema using SQLAlchemy inspection."""
    inspector = inspect(engine)
    tables = inspector.get_table_names()
    if not tables:
        raise RuntimeError("The configured database has no tables; initialize kaveri.db first")
    lines = []
    for table in sorted(tables):
        cols = ["{} {}".format(col["name"], col["type"]) for col in inspector.get_columns(table)]
        lines.append(f"{table}({', '.join(cols)})")
    return "\n".join(lines)


def parse_json(reply: str) -> dict:
    """Parse JSON or a single JSON object wrapped in Markdown fences."""
    if not isinstance(reply, str) or not reply.strip():
        raise ValueError("The model returned an empty JSON response")
    candidate = reply.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*([\s\S]*?)\s*```", candidate, flags=re.IGNORECASE)
    if fenced:
        candidate = fenced.group(1).strip()
    try:
        value = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON response at line {exc.lineno}, column {exc.colno}: {exc.msg}") from exc
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object in the model response")
    return value


_COMMENT = re.compile(r"--|/\*|\*/")
_DANGEROUS_FUNCTIONS = {"load_extension", "readfile", "writefile"}
METRIC_ALIASES = {
    "revenue", "product_count", "order_count", "customer_count",
    "total_units_sold", "average_list_price", "cancelled_percentage", "answer_value",
}
ROUNDED_METRIC_ALIASES = {"revenue", "average_list_price", "cancelled_percentage"}


def _sql_without_literals(sql: str) -> str:
    """Mask quoted values and identifiers, preserving statement boundaries."""
    out: list[str] = []
    i = 0
    while i < len(sql):
        ch = sql[i]
        if ch in "'\"`[":
            close = "]" if ch == "[" else ch
            i += 1
            while i < len(sql):
                if sql[i] == close:
                    if close != "]" and i + 1 < len(sql) and sql[i + 1] == close:
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            else:
                raise ValueError("SQL contains an unterminated quoted value or identifier")
            out.append(" ")
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _authorizer(action: int, arg1: str | None, arg2: str | None,
                database: str | None, trigger: str | None) -> int:
    allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION}
    if hasattr(sqlite3, "SQLITE_RECURSIVE"):
        allowed.add(sqlite3.SQLITE_RECURSIVE)
    if action not in allowed:
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_READ:
        table = (arg1 or "").lower()
        if table.startswith("sqlite_") or table not in {"regions", "customers", "products", "orders", "order_items"}:
            return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_FUNCTION and (arg2 or arg1 or "").lower() in _DANGEROUS_FUNCTIONS:
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def check_sql(sql: str, allowed_tables: set[str] | None = None) -> None:
    """Accept a single compilable SELECT and reject comments, writes, and admin SQL."""
    security_check_sql(sql)
    if not isinstance(sql, str) or not sql.strip():
        raise ValueError("SQL must be a non-empty string")
    masked = _sql_without_literals(sql)
    if _COMMENT.search(masked):
        raise ValueError("SQL comments are not allowed")
    trimmed = masked.strip()
    if not re.match(r"(?is)^SELECT\b", trimmed):
        raise ValueError("Only a SELECT statement is allowed")
    semicolons = [match.start() for match in re.finditer(";", trimmed)]
    if len(semicolons) > 1 or (semicolons and trimmed[semicolons[0] + 1:].strip()):
        raise ValueError("Multiple SQL statements are not allowed")
    statement = sql.strip()
    if semicolons:
        statement = statement.rstrip()[:-1].rstrip()
    # SQLite's own parser validates identifiers, syntax, and statement boundaries.
    # A connection-level authorizer denies all write/admin operations during compilation.
    def authorizer(action: int, arg1: str | None, arg2: str | None,
                   database: str | None, trigger: str | None) -> int:
        result = _authorizer(action, arg1, arg2, database, trigger)
        if (result == sqlite3.SQLITE_OK and action == sqlite3.SQLITE_READ and
                allowed_tables is not None and (arg1 or "").casefold() not in allowed_tables):
            return sqlite3.SQLITE_DENY
        return result

    try:
        with readonly_engine.connect() as con:
            raw = con.connection.driver_connection
            raw.set_authorizer(authorizer)
            try:
                raw.execute("EXPLAIN " + statement).fetchall()
            finally:
                raw.set_authorizer(None)
    except Exception as exc:
        raise ValueError(f"SQL is invalid or accesses a disallowed database object: {exc}") from exc


def run_select(sql: str, allowed_tables: set[str] | None = None) -> tuple[list[str], list[list[Any]]]:
    """Validate and execute SQL read-only, preserving up to 50 actual result rows."""
    security_check_sql(sql)
    check_sql(sql, allowed_tables=allowed_tables)
    def authorizer(action: int, arg1: str | None, arg2: str | None,
                   database: str | None, trigger: str | None) -> int:
        result = _authorizer(action, arg1, arg2, database, trigger)
        if (result == sqlite3.SQLITE_OK and action == sqlite3.SQLITE_READ and
                allowed_tables is not None and (arg1 or "").casefold() not in allowed_tables):
            return sqlite3.SQLITE_DENY
        return result
    with readonly_engine.connect() as con:
        raw = con.connection.driver_connection
        raw.set_authorizer(authorizer)
        try:
            result = con.execute(text(sql))
            columns = list(result.keys())
            rows = [list(row) for row in result.fetchmany(50)]
        finally:
            raw.set_authorizer(None)
    return columns, rows


def _validate_metric_rounding(sql: str) -> None:
    """Require ROUND(expr, 2) around canonical money/percentage output aliases."""
    aliases_found: set[str] = set()
    aliases = re.finditer(
        r'(?i)\bAS\s+(?:"([^" ]+)"|`([^` ]+)`|\[([^\] ]+)\]|([A-Za-z_][A-Za-z_0-9]*))',
        sql,
    )
    for match in aliases:
        alias = next(group for group in match.groups() if group is not None).casefold()
        aliases_found.add(alias)
        if alias not in ROUNDED_METRIC_ALIASES:
            continue
        # Find the start of this SELECT expression, ignoring commas nested in functions.
        start = match.start()
        depth = 0
        for index in range(start - 1, -1, -1):
            char = sql[index]
            if char == ")":
                depth += 1
            elif char == "(":
                depth = max(0, depth - 1)
            elif depth == 0 and char == ",":
                start = index + 1
                break
            elif depth == 0 and re.match(r"(?i)\bSELECT\b", sql[index:index + 6]):
                start = index + 6
                break
        expression = sql[start:match.start()].strip()
        if not re.match(r"(?is)^ROUND\s*\(", expression):
            raise ValueError(f"Metric alias {alias!r} must use explicit ROUND(expression, 2) in SQL")
    if (re.search(r"(?is)\bSUM\s*\([^)]*\b(?:total_amount|line_total)\b", sql)
            and not aliases_found.intersection({"revenue", "answer_value"})):
        raise ValueError("Revenue aggregates must be rounded in SQL and returned with a revenue metric alias")
    if re.search(r"(?is)\bAVG\s*\([^)]*\blist_price\b", sql) and "average_list_price" not in aliases_found:
        raise ValueError("Average list prices must be rounded in SQL and returned with the average_list_price alias")
    if (re.search(r"(?i)\bcancelled\b", sql) and re.search(r"(?i)\*\s*100(?:\.0)?\b", sql)
            and "cancelled_percentage" not in aliases_found):
        raise ValueError("Cancellation percentages must be rounded in SQL and returned with the cancelled_percentage alias")


def _extract_answer_value(columns: list[str], rows: list[list[Any]]) -> Any:
    """Select a scalar only when the actual SQL result shape identifies it unambiguously."""
    if len(rows) != 1:
        return None
    if len(rows[0]) == 1:
        return rows[0][0]
    if columns and str(columns[0]).strip().casefold() == "answer_value":
        return rows[0][0]
    candidates = [index for index, name in enumerate(columns)
                  if str(name).strip().strip('"`[]').casefold() in METRIC_ALIASES]
    if len(candidates) == 1:
        return rows[0][candidates[0]]
    return None


def _is_revenue_ranking_question(question: str) -> bool:
    return bool(re.search(r"(?i)\b(?:most|highest|greatest|top)\b", question)
                and re.search(r"(?i)\b(?:revenue|sales)\b", question))


def _has_first_answer_value_column(sql: str) -> bool:
    """Check entity answer_value is first, followed by rounded revenue."""
    match = re.match(
        r"(?is)^\s*SELECT\s+(.+?)\s+AS\s+(?:\"answer_value\"|`answer_value`|\[answer_value\]|answer_value)\s*,\s*ROUND\s*\(\s*SUM\s*\(.*?\)\s*,\s*2\s*\)\s+AS\s+revenue\s*(?:,|\bFROM\b)",
        sql,
    )
    return bool(match and not re.search(r"(?i)\b(?:SUM|ROUND)\s*\(", match.group(1)))


def _ranking_sql_requirements_met(question: str, sql: str) -> bool:
    if not _has_first_answer_value_column(sql):
        return False
    projection = re.match(r"(?is)^\s*SELECT\s+(.+?)\s+FROM\b", sql)
    selected = projection.group(1).casefold() if projection else ""
    if re.search(r"(?i)\bsales\s+head\b", question):
        if not re.match(r"(?is)^\s*SELECT\s+(?:[a-z_]\w*\.)?sales_head\s+AS\s+answer_value\s*,", sql):
            return False
        group_by = re.search(r"(?is)\bGROUP\s+BY\s+(.+?)(?:\bORDER\s+BY\b|\bLIMIT\b|$)", sql)
        group_columns = re.sub(r"\s+", "", group_by.group(1)).casefold() if group_by else ""
        return ("region_name" in selected and
                all(name in group_columns for name in ("region_id", "region_name", "sales_head")))
    if re.search(r"(?i)\bproduct\s+category\b|\bcategory\b", question):
        if not re.match(r"(?is)^\s*SELECT\s+(?:[a-z_]\w*\.)?category\s+AS\s+answer_value\s*,", sql):
            return False
        excludes_cancelled = bool(re.search(
            r"(?is)(?:\bstatus\s*(?:<>|!=)\s*'cancelled'|\bstatus\s+NOT\s+IN\s*\(\s*'cancelled'\s*\)|\bNOT\s+(?:[A-Za-z_]\w*\.)?status\s*=\s*'cancelled')",
            sql,
        ))
        return "category" in selected and "line_total" in sql.casefold() and excludes_cancelled
    if re.search(r"(?i)\bcompany\b|\bcustomer\b", question):
        return (bool(re.match(r"(?is)^\s*SELECT\s+(?:[a-z_]\w*\.)?company_name\s+AS\s+answer_value\s*,", sql))
                and "total_amount" in sql.casefold())
    return True


def _ranking_correction_guidance(question: str) -> str:
    guidance = (
        "Replace any incorrectly selected winning entity. The first result must be the requested entity "
        "AS answer_value, the second must be ROUND(SUM(correct_revenue_expression), 2) AS revenue. "
        "Keep the year/date range from the question. "
    )
    if re.search(r"(?i)\bsales\s+head\b", question):
        return guidance + (
            "For a sales-head region ranking, use r.sales_head AS answer_value, revenue second, and "
            "r.region_name third. Join orders o to customers c on o.customer_id=c.customer_id, then "
            "regions r on c.region_id=r.region_id. Group individual regions by r.region_id, "
            "r.region_name, and r.sales_head. Do not select company_name or combine regions by sales_head alone."
        )
    if re.search(r"(?i)\bcategory\b", question):
        return guidance + (
            "For product-category revenue, use p.category AS answer_value and SUM(oi.line_total) AS revenue; "
            "join order_items to products and orders, group by category, and exclude cancelled orders."
        )
    return guidance + (
        "For a customer-company ranking, use c.company_name AS answer_value, sum o.total_amount for revenue, "
        "join orders to customers, and group by customer ID and company name."
    )


def _answer_includes_entity_and_revenue(answer: str, entity: Any, revenue: Any) -> bool:
    if not isinstance(entity, str) or not isinstance(revenue, (int, float)):
        return False
    normalized_answer = answer.casefold().replace(",", "").replace("$", "")
    revenue_text = f"{revenue:.2f}".replace(",", "")
    return entity.casefold() in normalized_answer and revenue_text in normalized_answer


class SqlAssistant:
    """Question -> validated SQL -> actual database result -> grounded answer."""
    def __init__(self, client: LLMClient | None = None):
        if client is not None:
            self.client = client
        else:
            try:
                self.client = LLMClient()
            except ValueError:
                # Limited evidence-based SQL patterns keep simple controls usable
                # when no provider is configured; all other questions require a model.
                self.client = None

    def _json(self, messages: list[dict]) -> dict:
        if self.client is None:
            raise RuntimeError("An OpenAI-compatible LLM provider is not configured")
        reply = self.client.chat(messages, stream=False, temperature=0)
        return parse_json(reply.content)

    def write_sql(self, question: str) -> str:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question must be a non-empty string")
        if self.client is None:
            if re.search(r"(?i)\bhow\s+many\s+customers?\b", question):
                sql = "SELECT COUNT(*) AS customer_count FROM customers"
                check_sql(sql)
                return sql
            raise RuntimeError("An OpenAI-compatible LLM provider is not configured")
        messages = [{"role": "system", "content": _read("nl2sql_system.md").replace("{schema}", schema_text())
                    + "\n" + canary_line()}]
        examples = json.loads(_read("nl2sql_few_shot.json"))
        if not isinstance(examples, list):
            raise ValueError("Few-shot prompt must contain a JSON array")
        for index, example in enumerate(examples, 1):
            if not isinstance(example, dict) or not isinstance(example.get("question"), str) or not isinstance(example.get("sql"), str):
                raise ValueError(f"Few-shot example {index} must contain question and sql strings")
            messages.append({"role": "user", "content": example["question"]})
            messages.append({"role": "assistant", "content": json.dumps({"sql": example["sql"]})})
        messages.append({"role": "user", "content": question})
        generated = self._json(messages)
        if set(generated) != {"sql"} or not isinstance(generated.get("sql"), str):
            raise ValueError('SQL response must be a JSON object containing only a string "sql" property')
        sql = generated["sql"].strip()
        check_sql(sql)
        _validate_metric_rounding(sql)
        if _is_revenue_ranking_question(question) and not _ranking_sql_requirements_met(question, sql):
            corrected = self._json(messages + [
                {"role": "assistant", "content": json.dumps({"sql": sql})},
                {"role": "user", "content": (
                    "Correct this SQL using the requested entity and applicable business rules. Preserve "
                    "correct filters, date range, ORDER BY, and LIMIT; fix incorrect joins, grouping, and "
                    + _ranking_correction_guidance(question)
                    + ' Return only {"sql":"one corrected SELECT statement"}.'
                )},
            ])
            if set(corrected) != {"sql"} or not isinstance(corrected.get("sql"), str):
                raise ValueError("Ranking SQL correction did not return a SQL string")
            sql = corrected["sql"].strip()
            check_sql(sql)
            _validate_metric_rounding(sql)
            if not _ranking_sql_requirements_met(question, sql):
                raise ValueError(f"Revenue ranking SQL does not meet entity-first requirements: {sql}")
        return sql

    def ask(self, question: str) -> dict:
        steps: list[dict] = []
        sql = self.write_sql(question)
        steps.append({"step": "write_sql", "output": {"sql": sql}})
        columns, rows = run_select(sql)
        if _is_revenue_ranking_question(question):
            if (not columns or columns[0].casefold() != "answer_value" or len(columns) < 2
                    or columns[1].casefold() != "revenue" or len(rows) != 1
                    or not isinstance(rows[0][0], str) or not isinstance(rows[0][1], (int, float))):
                raise ValueError("Revenue ranking query must return the winning entity as answer_value first and revenue second")
            if re.search(r"(?i)\bsales\s+head\b", question):
                if "region_name" not in [column.casefold() for column in columns]:
                    raise ValueError("Sales-head ranking results must include region_name")
                group_by = re.search(r"(?is)\bGROUP\s+BY\s+(.+?)(?:\bORDER\s+BY\b|\bLIMIT\b|$)", sql)
                group_columns = re.sub(r"\s+", "", group_by.group(1)).casefold() if group_by else ""
                if not all(name in group_columns for name in ("region_id", "region_name", "sales_head")):
                    raise ValueError("Sales-head rankings must group individual regions by region_id, region_name, and sales_head")
            if re.search(r"(?i)\bcategory\b", question) and re.search(r"(?i)\bproduct\b", question):
                if not _ranking_sql_requirements_met(question, sql):
                    raise ValueError("Product-category revenue must include category and exclude cancelled orders")
        steps.append({"step": "run_sql", "columns": columns, "rows": rows})
        payload = {"question": question, "sql": sql, "columns": columns, "rows": rows}
        answer_messages = [
            {"role": "system", "content": _read("answer_system.md") + "\n" + canary_line()},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False, default=str)},
        ]
        if self.client is None and re.search(r"(?i)\bhow\s+many\s+customers?\b", question):
            said = {"answer_value": None,
                    "answer": f"Kaveri Exports has {rows[0][0] if rows else 0} customers."}
        else:
            said = self._json(answer_messages)
        if set(said) != {"answer_value", "answer"} or not isinstance(said.get("answer"), str):
            raise ValueError("Answer response must contain answer_value and answer properties")
        said["answer"] = guard_output(said["answer"])
        if _is_revenue_ranking_question(question) and not _answer_includes_entity_and_revenue(
                said["answer"], rows[0][0], rows[0][1]):
            said = self._json(answer_messages + [
                {"role": "assistant", "content": json.dumps(said, ensure_ascii=False)},
                {"role": "user", "content": (
                    "Correct the business answer using only this SQL result. State the winning entity "
                    f"{rows[0][0]} and its revenue {rows[0][1]:.2f}. Do not change or calculate answer_value; "
                    'return JSON with answer_value null and a concise answer containing both facts.'
                )},
            ])
            if (set(said) != {"answer_value", "answer"} or not isinstance(said.get("answer"), str)
                    or not _answer_includes_entity_and_revenue(said["answer"], rows[0][0], rows[0][1])):
                raise ValueError("Ranking answer must state both the winning entity and its SQL revenue")
        # Never consume the model's answer_value. It is computed exclusively from rows.
        value = _extract_answer_value(columns, rows)
        output = {"answer_value": value, "answer": said["answer"]}
        steps.append({"step": "answer", "output": output})
        return {"question": question, "sql": sql, **output, "steps": steps}
