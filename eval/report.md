# Evaluation report: Kaveri Exports AI assistant

**Model:** qwen2.5:7b · **Run at:** 2026-12-04T08:45:47+00:00 · **Cases:** 0/55

## Method

The evaluation covers 55 cases (20 SQL, 20 RAG, 15 agent). Questions were selected from the assignment requirements and the actual sales schema and policy documents.

SQL correctness compares the assistant's scalar `answer_value` with the independently queried `gold_sql` value using a 0.01 numeric tolerance or case-insensitive text comparison. SQL groundedness is not measured.

RAG correctness requires a non-refusal, every expected number in the answer, and every expected filename in citations. Refusal cases require an explicit refusal, no citations, and language indicating the requested fact is unavailable in the provided documents. Groundedness checks each citation against the files actually retrieved.

Agent correctness checks the actual trace for each required tool, the minimum number of report URLs, and an LLM judge that must return PASS. Groundedness requires every URL in the report to have appeared in tool output.

Latency is wall-clock time for the component call, including the Agent judge. Token counts use provider usage metadata only; absent metadata is recorded as zero and flagged as incomplete. Ollama cost is $0.00. Other providers are priced only when a configured price is known.

Each case uses one uniquely named trace. Latency, model and token counts are saved with the result. Cloud tracing was not enabled; `local-` trace IDs are local identifiers only.

Execution used the configured model `qwen2.5:7b` on the local project data. Timestamp: 2026-12-04T08:45:47+00:00.

Installed SDKs: LangChain 1.5.2; Langfuse not installed.

**Execution blocked:** Configured model 'qwen2.5:7b' is not installed in Ollama. Run: ollama pull qwen2.5:7b

To configure the preferred local provider, keep `LLM_PROVIDER=ollama`, `LLM_BASE_URL=http://localhost:11434/v1`, `LLM_API_KEY=ollama`, and `LLM_MODEL=qwen2.5:7b` in `.env`, then start Ollama and run `ollama pull qwen2.5:7b`. The existing `.env` was not changed.

## Results

| part | cases | correctness | groundedness | avg_latency_ms | p95_latency_ms | total_cost_usd |
|---|---:|---:|---:|---:|---:|---:|
| sql | 0 | - | - | - | - | n/a |
| rag | 0 | - | - | - | - | n/a |
| agent | 0 | - | - | - | - | n/a |

## Failures

No failures were recorded among the completed cases.
## Langfuse

Cloud Langfuse credentials/client were unavailable, so no cloud project link or screenshot is claimed. Local trace IDs are recorded per completed case; no fake screenshot was generated.

No cases completed, so there are no trace ID examples.

## Conclusions

No component performance can be concluded because no evaluation cases completed.

Fix the model/provider availability issue first, then run the full evaluation. Results below are intentionally empty rather than fabricated.
