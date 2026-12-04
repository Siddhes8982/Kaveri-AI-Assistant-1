"""NL -> SQL as a LangChain chain that remembers the conversation (MIDSTONE 7, P3).

prompt (schema of the tables Chroma picks + definitions + history) -> model ->
JSON {"sql"} -> safety check -> run read-only -> answer. The history holds each
earlier question and the SQL that answered it, so "And in 2023?" is read as
"the same question, for 2023".
"""
from __future__ import annotations

import json
import re

from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from sqlalchemy import inspect

from src import schema_index                                   # midstone 6
from src.lc import chat_model                                  # this folder: lc.py
from src.sql_assistant import _read, engine, parse_json, run_select   # midstone 5

FOLLOW_UP = ("Earlier questions in this conversation are above, each with the SQL that answered "
             "it. A follow-up such as 'And in 2023?' or 'from them' refers to them: keep the same "
             "filters and change only what the new question changes.")


def _needs_cancelled_order_filter(sql: str) -> bool:
    """Require explicit cancelled-order exclusion for order-item revenue aggregates."""
    if not re.search(r"(?is)\bSUM\s*\(\s*(?:[A-Za-z_]\w*\s*\.\s*)?line_total\s*\)", sql):
        return False
    return not bool(re.search(
        r"(?is)(?:\b[A-Za-z_]\w*\s*\.\s*)?status\s*(?:<>|!=|IS\s+NOT)\s*'cancelled'"
        r"|\b[A-Za-z_]\w*\s*\.\s*status\s+NOT\s+IN\s*\(\s*'cancelled'\s*\)"
        r"|\bNOT\s*\(\s*(?:[A-Za-z_]\w*\s*\.\s*)?status\s*=\s*'cancelled'\s*\)", sql))


def schema_for(tables: list[str]) -> str:
    insp = inspect(engine)
    return "\n".join(f"{t}({', '.join(c['name'] + ' ' + str(c['type']) for c in insp.get_columns(t))})"
                     for t in tables)


def _few_shot() -> list:
    msgs = []
    for ex in json.loads(_read("nl2sql_few_shot.json")):
        msgs += [HumanMessage(ex["question"]), AIMessage(json.dumps({"sql": ex["sql"]}))]
    return msgs


class SqlChain:
    def __init__(self, llm=None):
        self.llm = llm or chat_model()
        self.history = InMemoryChatMessageHistory()
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", "{system}"),
            MessagesPlaceholder("examples"),
            MessagesPlaceholder("history"),
            ("human", "{question}"),
        ])
        self.chain = self.prompt | self.llm | StrOutputParser()

    def _tables(self, question: str) -> list[str]:
        prior_questions = [m.content for m in self.history.messages if isinstance(m, HumanMessage)]
        # Query Chroma with the conversation context so ellipsis such as "from them"
        # and "that year" can contribute to schema selection. Prior turns' own
        # retrieved tables are retained for simple follow-ups such as "And in 2023?".
        tables = set(schema_index.tables_for("\n".join([*prior_questions, question])))
        for prior_question in prior_questions:
            tables |= set(schema_index.tables_for(prior_question))
        return sorted(tables)

    def ask(self, question: str) -> dict:
        tables = self._tables(question)
        if not tables:
            raise ValueError("The MIDSTONE 6 schema retriever returned no tables for this question")
        allowed_tables = {table.casefold() for table in tables}
        # The schema text is passed as a variable, never parsed as a template: its braces stay literal.
        system = _read("nl2sql_system.md").replace("{schema}", schema_for(tables)) + "\n\n" + FOLLOW_UP
        inputs = {"system": system, "examples": _few_shot(), "history": self.history.messages,
                  "question": question}
        sql = str(parse_json(self.chain.invoke(inputs)).get("sql", "")).strip().rstrip(";")
        if _needs_cancelled_order_filter(sql):
            inputs["question"] = (f"{question}\n\nValidation feedback: this is order-item revenue. "
                                  "The business rule requires excluding orders whose status is cancelled. "
                                  "Filter by the order status column; total_amount > 0 is not an equivalent "
                                  'substitute. Return only corrected SQL as JSON: {"sql": "SELECT ..."}.' )
            sql = str(parse_json(self.chain.invoke(inputs)).get("sql", "")).strip().rstrip(";")
            if _needs_cancelled_order_filter(sql):
                raise ValueError("The model did not apply the required cancelled-order filter")
        try:
            cols, rows = run_select(sql, allowed_tables=allowed_tables)
        except ValueError:              # check_sql refused it: never 'repair' that
            raise
        except Exception as e:          # one repair, with the database's own error
            error = str(getattr(e, "orig", e)).split("\n")[0]
            inputs["question"] = (f"{question}\n\nYour query was: {sql}\nIt failed with: {error}\n"
                                  "Join through the tables the columns belong to, and reply with the "
                                  'corrected query as JSON: {"sql": "..."}')
            sql = str(parse_json(self.chain.invoke(inputs)).get("sql", "")).strip().rstrip(";")
            cols, rows = run_select(sql, allowed_tables=allowed_tables)
        answer_column = next((i for i, column in enumerate(cols)
                              if str(column).casefold() == "answer_value"), None)
        if len(rows) == 1 and answer_column is not None:
            value = rows[0][answer_column]
        else:
            value = rows[0][0] if len(rows) == 1 and len(rows[0]) == 1 else rows
        # Store the database result along with the query so follow-up turns are grounded
        # in actual results, not a model-generated summary.
        self.history.add_user_message(question)
        self.history.add_ai_message(json.dumps({"sql": sql, "answer_value": value,
                                               "answer": f"{value}"}, default=str))
        return {"question": question, "sql": sql, "tables": tables, "answer_value": value,
                "answer": f"{value}" if not isinstance(value, list) else f"{len(rows)} rows"}
