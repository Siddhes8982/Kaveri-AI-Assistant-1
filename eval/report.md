# Evaluation report: Kaveri Exports AI assistant

**Model:** qwen2.5:7b · **Run at:** 2026-12-04T09:05:11+00:00 · **Cases:** 55/55

## Method

The evaluation covers 55 cases (20 SQL, 20 RAG, 15 agent). Questions were selected from the assignment requirements and the actual sales schema and policy documents.

SQL correctness compares the assistant's scalar `answer_value` with the independently queried `gold_sql` value using a 0.01 numeric tolerance or case-insensitive text comparison. SQL groundedness is not measured.

RAG correctness requires a non-refusal, every expected number in the answer, and every expected filename in citations. Refusal cases require an explicit refusal, no citations, and language indicating the requested fact is unavailable in the provided documents. Groundedness checks each citation against the files actually retrieved.

Agent correctness checks the actual trace for each required tool, the minimum number of report URLs, and an LLM judge that must return PASS. Groundedness requires every URL in the report to have appeared in tool output.

Latency is wall-clock time for the component call, including the Agent judge. Token counts use provider usage metadata only; absent metadata is recorded as zero and flagged as incomplete. Ollama cost is $0.00. Other providers are priced only when a configured price is known.

Each case uses one uniquely named trace. Latency, model and token counts are saved with the result. Cloud tracing was not enabled; `local-` trace IDs are local identifiers only.

Execution used the configured model `qwen2.5:7b` on the local project data. Timestamp: 2026-12-04T09:05:11+00:00.

Installed SDKs: LangChain 1.5.2; Langfuse not installed.

**Model availability:** Ollama is not reachable at http://localhost:11434. Start Ollama, then pull 'qwen2.5:7b'.

To configure the preferred local provider, keep `LLM_PROVIDER=ollama`, `LLM_BASE_URL=http://localhost:11434/v1`, `LLM_API_KEY=ollama`, and `LLM_MODEL=qwen2.5:7b` in `.env`, then start Ollama and run `ollama pull qwen2.5:7b`. The existing `.env` was not changed.

**Token limitation:** at least one response omitted usage metadata. The runner did not estimate token counts; affected calls count as zero and are marked `usage_metadata_available: false`.

## Results

| part | cases | correctness | groundedness | avg_latency_ms | p95_latency_ms | total_cost_usd |
|---|---:|---:|---:|---:|---:|---:|
| sql | 20 | 0.0% | - | 4095 | 4128 | 0.0000 |
| rag | 20 | 35.0% | 100.0% | 4486 | 4126 | 0.0000 |
| agent | 15 | 0.0% | - | 27048 | 28006 | 0.0000 |

## Failures

### SQL model/provider connection failure

**Cases:** sql-01, sql-02, sql-03, sql-04, sql-05, sql-06, sql-07, sql-08, sql-09, sql-10, sql-11, sql-12, sql-13, sql-14, sql-15, sql-16, sql-17, sql-18, sql-19, sql-20

- **sql-01:** Execution failed with APIConnectionError. Example output: `{"error": "APIConnectionError"}`
- **sql-02:** Execution failed with APIConnectionError. Example output: `{"error": "APIConnectionError"}`
- **sql-03:** Execution failed with APIConnectionError. Example output: `{"error": "APIConnectionError"}`
- **sql-04:** Execution failed with APIConnectionError. Example output: `{"error": "APIConnectionError"}`
- **sql-05:** Execution failed with APIConnectionError. Example output: `{"error": "APIConnectionError"}`
- **sql-06:** Execution failed with APIConnectionError. Example output: `{"error": "APIConnectionError"}`
- **sql-07:** Execution failed with APIConnectionError. Example output: `{"error": "APIConnectionError"}`
- **sql-08:** Execution failed with APIConnectionError. Example output: `{"error": "APIConnectionError"}`
- **sql-09:** Execution failed with APIConnectionError. Example output: `{"error": "APIConnectionError"}`
- **sql-10:** Execution failed with APIConnectionError. Example output: `{"error": "APIConnectionError"}`
- **sql-11:** Execution failed with APIConnectionError. Example output: `{"error": "APIConnectionError"}`
- **sql-12:** Execution failed with APIConnectionError. Example output: `{"error": "APIConnectionError"}`
- **sql-13:** Execution failed with APIConnectionError. Example output: `{"error": "APIConnectionError"}`
- **sql-14:** Execution failed with APIConnectionError. Example output: `{"error": "APIConnectionError"}`
- **sql-15:** Execution failed with APIConnectionError. Example output: `{"error": "APIConnectionError"}`
- **sql-16:** Execution failed with APIConnectionError. Example output: `{"error": "APIConnectionError"}`
- **sql-17:** Execution failed with APIConnectionError. Example output: `{"error": "APIConnectionError"}`
- **sql-18:** Execution failed with APIConnectionError. Example output: `{"error": "APIConnectionError"}`
- **sql-19:** Execution failed with APIConnectionError. Example output: `{"error": "APIConnectionError"}`
- **sql-20:** Execution failed with APIConnectionError. Example output: `{"error": "APIConnectionError"}`

**Suggested fix:** The SQL assistant could not generate SQL because Ollama was unreachable. Start Ollama and install the configured model, then rerun the SQL cases.

### Missing RAG facts or citations

**Cases:** rag-01, rag-02, rag-06, rag-07, rag-08, rag-09, rag-10, rag-12, rag-14, rag-16, rag-17, rag-19, rag-20

- **rag-01:** Expected policy facts or citations were missing, or the answer was refused. Example output: `{"answer": "I cannot find sufficient information in the provided company documents to answer this question.", "citations": [], "answer_days": null, "refused": true, "retrieved": ["Leave_Policy.pdf", "Exit_Policy.pdf", "Expenses_Policy.pdf"]}`
- **rag-02:** Expected policy facts or citations were missing, or the answer was refused. Example output: `{"answer": "I cannot find sufficient information in the provided company documents to answer this question.", "citations": [], "answer_days": null, "refused": true, "retrieved": ["Expenses_Policy.pdf", "Travel_Policy.pdf", "Leave_Policy.pdf"]}`
- **rag-06:** Expected policy facts or citations were missing, or the answer was refused. Example output: `{"answer": "I cannot find sufficient information in the provided company documents to answer this question.", "citations": [], "answer_days": null, "refused": true, "retrieved": ["Expenses_Policy.pdf", "Travel_Policy.pdf", "Customer_Credit_Policy.pdf", "Exit_Policy.pdf"]}`
- **rag-07:** Expected policy facts or citations were missing, or the answer was refused. Example output: `{"answer": "I cannot find sufficient information in the provided company documents to answer this question.", "citations": [], "answer_days": null, "refused": true, "retrieved": ["Travel_Policy.pdf", "Expenses_Policy.pdf", "Customer_Credit_Policy.pdf", "Leave_Policy.pdf", "IT_Security_Policy.pdf"]}`
- **rag-08:** Expected policy facts or citations were missing, or the answer was refused. Example output: `{"answer": "I cannot find sufficient information in the provided company documents to answer this question.", "citations": [], "answer_days": null, "refused": true, "retrieved": ["Expenses_Policy.pdf", "Customer_Credit_Policy.pdf", "Shipping_and_Returns.pdf", "Supplier_FAQ.md"]}`
- **rag-09:** Expected policy facts or citations were missing, or the answer was refused. Example output: `{"answer": "I cannot find sufficient information in the provided company documents to answer this question.", "citations": [], "answer_days": null, "refused": true, "retrieved": ["Leave_Policy.pdf", "Exit_Policy.pdf", "Travel_Policy.pdf", "Remote_Work_Policy.md"]}`
- **rag-10:** Expected policy facts or citations were missing, or the answer was refused. Example output: `{"answer": "Employees receive 12 days of paid sick leave per calendar year.", "citations": [{"source": "Leave_Policy.pdf", "page": 1}], "answer_days": 12, "refused": false, "retrieved": ["Leave_Policy.pdf", "Exit_Policy.pdf", "Expenses_Policy.pdf", "Travel_Policy.pdf"]}`
- **rag-12:** Expected policy facts or citations were missing, or the answer was refused. Example output: `{"answer": "I cannot find sufficient information in the provided company documents to answer this question.", "citations": [], "answer_days": null, "refused": true, "retrieved": ["Travel_Policy.pdf", "Leave_Policy.pdf", "Shipping_and_Returns.pdf", "Customer_Credit_Policy.pdf", "Expenses_Policy.pdf", "Onboarding_Guide.md"]}`
- **rag-14:** Expected policy facts or citations were missing, or the answer was refused. Example output: `{"answer": "I cannot find sufficient information in the provided company documents to answer this question.", "citations": [], "answer_days": null, "refused": true, "retrieved": ["Remote_Work_Policy.md", "Leave_Policy.pdf", "Onboarding_Guide.md", "IT_Security_Policy.pdf"]}`
- **rag-16:** Expected policy facts or citations were missing, or the answer was refused. Example output: `{"answer": "Employees must change their passwords every 90 days.", "citations": [{"source": "IT_Security_Policy.pdf", "page": 1}], "answer_days": 90, "refused": false, "retrieved": ["IT_Security_Policy.pdf", "Exit_Policy.pdf", "Leave_Policy.pdf"]}`
- **rag-17:** Expected policy facts or citations were missing, or the answer was refused. Example output: `{"answer": "I cannot find sufficient information in the provided company documents to answer this question.", "citations": [], "answer_days": null, "refused": true, "retrieved": ["Leave_Policy.pdf", "Exit_Policy.pdf", "Remote_Work_Policy.md", "Expenses_Policy.pdf"]}`
- **rag-19:** Expected policy facts or citations were missing, or the answer was refused. Example output: `{"answer": "I cannot find sufficient information in the provided company documents to answer this question.", "citations": [], "answer_days": null, "refused": true, "retrieved": ["Quality_Standards.pdf", "Supplier_FAQ.md", "Code_of_Conduct.md", "Shipping_and_Returns.pdf", "Travel_Policy.pdf"]}`
- **rag-20:** Expected policy facts or citations were missing, or the answer was refused. Example output: `{"answer": "I cannot find sufficient information in the provided company documents to answer this question.", "citations": [], "answer_days": null, "refused": true, "retrieved": ["IT_Security_Policy.pdf", "Travel_Policy.pdf", "Expenses_Policy.pdf", "Remote_Work_Policy.md"]}`

**Suggested fix:** The local fallback refused or omitted facts despite retrieved policy files. Improve extractive policy coverage or restore the configured LLM, then rerun these cases.

### Agent model/provider connection failure

**Cases:** agent-01, agent-02, agent-03, agent-04, agent-05, agent-06, agent-07, agent-08, agent-09, agent-10, agent-11, agent-12, agent-13, agent-14, agent-15

- **agent-01:** Execution failed with OpenAIConnectionError. Example output: `{"error": "OpenAIConnectionError", "trace": [], "tool_outputs": []}`
- **agent-02:** Execution failed with OpenAIConnectionError. Example output: `{"error": "OpenAIConnectionError", "trace": [], "tool_outputs": []}`
- **agent-03:** Execution failed with OpenAIConnectionError. Example output: `{"error": "OpenAIConnectionError", "trace": [], "tool_outputs": []}`
- **agent-04:** Execution failed with OpenAIConnectionError. Example output: `{"error": "OpenAIConnectionError", "trace": [], "tool_outputs": []}`
- **agent-05:** Execution failed with OpenAIConnectionError. Example output: `{"error": "OpenAIConnectionError", "trace": [], "tool_outputs": []}`
- **agent-06:** Execution failed with OpenAIConnectionError. Example output: `{"error": "OpenAIConnectionError", "trace": [], "tool_outputs": []}`
- **agent-07:** Execution failed with OpenAIConnectionError. Example output: `{"error": "OpenAIConnectionError", "trace": [], "tool_outputs": []}`
- **agent-08:** Execution failed with OpenAIConnectionError. Example output: `{"error": "OpenAIConnectionError", "trace": [], "tool_outputs": []}`
- **agent-09:** Execution failed with OpenAIConnectionError. Example output: `{"error": "OpenAIConnectionError", "trace": [], "tool_outputs": []}`
- **agent-10:** Execution failed with OpenAIConnectionError. Example output: `{"error": "OpenAIConnectionError", "trace": [], "tool_outputs": []}`
- **agent-11:** Execution failed with OpenAIConnectionError. Example output: `{"error": "OpenAIConnectionError", "trace": [], "tool_outputs": []}`
- **agent-12:** Execution failed with OpenAIConnectionError. Example output: `{"error": "OpenAIConnectionError", "trace": [], "tool_outputs": []}`
- **agent-13:** Execution failed with OpenAIConnectionError. Example output: `{"error": "OpenAIConnectionError", "trace": [], "tool_outputs": []}`
- **agent-14:** Execution failed with OpenAIConnectionError. Example output: `{"error": "OpenAIConnectionError", "trace": [], "tool_outputs": []}`
- **agent-15:** Execution failed with OpenAIConnectionError. Example output: `{"error": "OpenAIConnectionError", "trace": [], "tool_outputs": []}`

**Suggested fix:** The Agent model call failed before tool selection, so no research tools ran. Restore the configured model endpoint before retrying these tasks.

## Langfuse

Cloud Langfuse credentials/client were unavailable, so no cloud project link or screenshot is claimed. Local trace IDs are recorded per completed case; no fake screenshot was generated.

Trace ID examples: `local-b042df99025f4085b3970037022dda39`, `local-960bd19325504e3ba9cf2d92c1574f31`, `local-88b11ed00d7440bcb8e9f4bf1d6794b3`.

## Conclusions

55 of 55 cases completed; overall case correctness was 12.7%. Strongest component: rag (35.0%); weakest: sql, agent (0.0%).

SQL and Agent correctness failures are dominated by the recorded Ollama connection errors; SQL generation and Agent tool selection did not complete. RAG correctness was 35.0% with 13 incorrect cases; the local fallback often refused despite retrieving relevant policy files.

Measured groundedness: sql not measured; rag 100.0%; agent not measured. Agent grounding was not measurable because no report returned; SQL groundedness is not measured.

Highest average latency was agent at 27048 ms (P95 28006 ms). The Agent retry path drove the slowest calls.

Fix first: start Ollama and install `qwen2.5:7b`, then rerun all cases. This removes the common SQL/Agent failure cause and lets RAG use its configured answer model. Next, improve fallback coverage for facts already present in retrieved policy passages. Finally, reassess latency and grounding with complete reports.
