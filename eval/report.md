# Evaluation report: Kaveri Exports AI assistant

**Model:** qwen2.5:7b · **Run at:** 2026-12-04T09:39:12+00:00 · **Cases:** 55/55

## Method

The evaluation covers 55 cases (20 SQL, 20 RAG, 15 agent). Questions were selected from the assignment requirements and the actual sales schema and policy documents.

SQL correctness compares the assistant's scalar `answer_value` with the independently queried `gold_sql` value using a 0.01 numeric tolerance or case-insensitive text comparison. SQL groundedness is not measured.

RAG correctness requires a non-refusal, every expected number in the answer, and every expected filename in citations. Refusal cases require an explicit refusal, no citations, and language indicating the requested fact is unavailable in the provided documents. Groundedness checks each citation against the files actually retrieved.

Agent correctness checks the actual trace for each required tool, the minimum number of report URLs, and an LLM judge that must return PASS. Groundedness requires every URL in the report to have appeared in tool output.

Latency is wall-clock time for the component call, including the Agent judge. Token counts use provider usage metadata only; absent metadata is recorded as zero and flagged as incomplete. Ollama cost is $0.00. Other providers are priced only when a configured price is known.

Each case uses one uniquely named trace. Latency, model and token counts are saved with the result. Langfuse cloud tracing is enabled.

Execution used the configured model `qwen2.5:7b` on the local project data. Timestamp: 2026-12-04T09:39:12+00:00.

Installed SDKs: LangChain 1.5.2; Langfuse 5.3.0.

**Model availability:** Configured model 'qwen2.5:7b' is not installed in Ollama. Run: ollama pull qwen2.5:7b

Ollama was running, but `qwen2.5:7b` was not installed. Requests to the configured model endpoint failed: all SQL calls returned `InternalServerError`, and all Agent calls returned `OpenAIAPIError` before tools ran. RAG used its extractive fallback when generation failed; those answers were scored against the policy facts and citations, with no model-backed success inferred.

To configure the preferred local provider, keep `LLM_PROVIDER=ollama`, `LLM_BASE_URL=http://localhost:11434/v1`, `LLM_API_KEY=ollama`, and `LLM_MODEL=qwen2.5:7b` in `.env`, then start Ollama and run `ollama pull qwen2.5:7b`. The existing `.env` was not changed.

**Token limitation:** at least one response omitted usage metadata. The runner did not estimate token counts; affected calls count as zero and are marked `usage_metadata_available: false`.

## Results

| part | cases | correctness | groundedness | avg_latency_ms | p95_latency_ms | total_cost_usd |
|---|---:|---:|---:|---:|---:|---:|
| sql | 20 | 0.0% | - | 127 | 25 | 0.0000 |
| rag | 20 | 35.0% | 100.0% | 957 | 44 | 0.0000 |
| agent | 15 | 0.0% | - | 6973 | 9450 | 0.0000 |

## Failures

### SQL model/provider connection failure

**Cases:** sql-01, sql-02, sql-03, sql-04, sql-05, sql-06, sql-07, sql-08, sql-09, sql-10, sql-11, sql-12, sql-13, sql-14, sql-15, sql-16, sql-17, sql-18, sql-19, sql-20

- **sql-01:** Execution failed with InternalServerError. Example output: `{"error": "InternalServerError"}`
- **sql-02:** Execution failed with InternalServerError. Example output: `{"error": "InternalServerError"}`
- **sql-03:** Execution failed with InternalServerError. Example output: `{"error": "InternalServerError"}`
- **sql-04:** Execution failed with InternalServerError. Example output: `{"error": "InternalServerError"}`
- **sql-05:** Execution failed with InternalServerError. Example output: `{"error": "InternalServerError"}`
- **sql-06:** Execution failed with InternalServerError. Example output: `{"error": "InternalServerError"}`
- **sql-07:** Execution failed with InternalServerError. Example output: `{"error": "InternalServerError"}`
- **sql-08:** Execution failed with InternalServerError. Example output: `{"error": "InternalServerError"}`
- **sql-09:** Execution failed with InternalServerError. Example output: `{"error": "InternalServerError"}`
- **sql-10:** Execution failed with InternalServerError. Example output: `{"error": "InternalServerError"}`
- **sql-11:** Execution failed with InternalServerError. Example output: `{"error": "InternalServerError"}`
- **sql-12:** Execution failed with InternalServerError. Example output: `{"error": "InternalServerError"}`
- **sql-13:** Execution failed with InternalServerError. Example output: `{"error": "InternalServerError"}`
- **sql-14:** Execution failed with InternalServerError. Example output: `{"error": "InternalServerError"}`
- **sql-15:** Execution failed with InternalServerError. Example output: `{"error": "InternalServerError"}`
- **sql-16:** Execution failed with InternalServerError. Example output: `{"error": "InternalServerError"}`
- **sql-17:** Execution failed with InternalServerError. Example output: `{"error": "InternalServerError"}`
- **sql-18:** Execution failed with InternalServerError. Example output: `{"error": "InternalServerError"}`
- **sql-19:** Execution failed with InternalServerError. Example output: `{"error": "InternalServerError"}`
- **sql-20:** Execution failed with InternalServerError. Example output: `{"error": "InternalServerError"}`

**Suggested fix:** The SQL assistant returned InternalServerError before producing a query or answer. Ollama was running but the configured qwen2.5:7b model was absent; install that model, then rerun the SQL cases.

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

**Suggested fix:** The extractive fallback omitted required facts or citations despite retrieving policy files. Restore the configured model for generation and improve fallback coverage, then rerun these cases.

### Agent model/provider connection failure

**Cases:** agent-01, agent-02, agent-03, agent-04, agent-05, agent-06, agent-07, agent-08, agent-09, agent-10, agent-11, agent-12, agent-13, agent-14, agent-15

- **agent-01:** Execution failed with OpenAIAPIError. Example output: `{"error": "OpenAIAPIError", "trace": [], "tool_outputs": []}`
- **agent-02:** Execution failed with OpenAIAPIError. Example output: `{"error": "OpenAIAPIError", "trace": [], "tool_outputs": []}`
- **agent-03:** Execution failed with OpenAIAPIError. Example output: `{"error": "OpenAIAPIError", "trace": [], "tool_outputs": []}`
- **agent-04:** Execution failed with OpenAIAPIError. Example output: `{"error": "OpenAIAPIError", "trace": [], "tool_outputs": []}`
- **agent-05:** Execution failed with OpenAIAPIError. Example output: `{"error": "OpenAIAPIError", "trace": [], "tool_outputs": []}`
- **agent-06:** Execution failed with OpenAIAPIError. Example output: `{"error": "OpenAIAPIError", "trace": [], "tool_outputs": []}`
- **agent-07:** Execution failed with OpenAIAPIError. Example output: `{"error": "OpenAIAPIError", "trace": [], "tool_outputs": []}`
- **agent-08:** Execution failed with OpenAIAPIError. Example output: `{"error": "OpenAIAPIError", "trace": [], "tool_outputs": []}`
- **agent-09:** Execution failed with OpenAIAPIError. Example output: `{"error": "OpenAIAPIError", "trace": [], "tool_outputs": []}`
- **agent-10:** Execution failed with OpenAIAPIError. Example output: `{"error": "OpenAIAPIError", "trace": [], "tool_outputs": []}`
- **agent-11:** Execution failed with OpenAIAPIError. Example output: `{"error": "OpenAIAPIError", "trace": [], "tool_outputs": []}`
- **agent-12:** Execution failed with OpenAIAPIError. Example output: `{"error": "OpenAIAPIError", "trace": [], "tool_outputs": []}`
- **agent-13:** Execution failed with OpenAIAPIError. Example output: `{"error": "OpenAIAPIError", "trace": [], "tool_outputs": []}`
- **agent-14:** Execution failed with OpenAIAPIError. Example output: `{"error": "OpenAIAPIError", "trace": [], "tool_outputs": []}`
- **agent-15:** Execution failed with OpenAIAPIError. Example output: `{"error": "OpenAIAPIError", "trace": [], "tool_outputs": []}`

**Suggested fix:** The Agent model call returned OpenAIAPIError before tool selection, and the actual traces contain no research tool calls. Install the configured qwen2.5:7b model before retrying these tasks.

## Langfuse

Project host: https://cloud.langfuse.com. Each Cloud trace is named by case ID and stores input, output, scores, and model/usage/latency metadata.
Cloud trace verification: 55/55 trace IDs were found through the Langfuse Observations API.

Trace ID examples: `327e3a8fe257977fb9fde14b98188ccb`, `0ead0a5cbc0a103eca16ddd6c35728e7`, `f2ac672bfbcff085be2188da8475bed4`.
Langfuse project: https://cloud.langfuse.com/project/cmx8qjvdd04mbad0e27xtme8v
Example trace: https://cloud.langfuse.com/project/cmx8qjvdd04mbad0e27xtme8v/traces/327e3a8fe257977fb9fde14b98188ccb
Trace screenshot: unavailable. The Cloud trace view requires an authenticated Langfuse UI session; the available headless browser did not open an authenticated trace, so no screenshot was created.

## Conclusions

55 of 55 cases completed; overall case correctness was 12.7%. Strongest component: rag (35.0%); weakest: sql, agent (0.0%).

Ollama was reachable, but the configured qwen2.5:7b model was missing. SQL calls returned InternalServerError, while Agent calls returned OpenAIAPIError before tool selection; neither component completed its model task. RAG correctness was 35.0% with 13 incorrect cases; its extractive fallback sometimes refused or omitted required facts/citations despite retrieving policy files.

Measured groundedness: sql not measured; rag 100.0%; agent not measured. Agent grounding was not measurable because no report returned; SQL groundedness is not measured.

Highest average latency was agent at 6973 ms (P95 9450 ms). The Agent retry path drove the slowest calls.

Fix first: install `qwen2.5:7b` in the running Ollama service, then rerun all cases. This addresses the shared model availability failure in SQL and Agent and allows RAG to use its configured answer model. Next, improve fallback coverage for facts already present in retrieved policy passages. Finally, reassess latency and grounding with complete reports.
