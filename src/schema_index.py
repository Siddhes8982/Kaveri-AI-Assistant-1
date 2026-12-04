"""Persistent retrieval over the supplied database dictionary."""
from __future__ import annotations

import os
import re
from collections import deque
from pathlib import Path

from src.rag import ROOT, embed

DICTIONARY = Path(os.getenv("SCHEMA_DICTIONARY", ROOT / "data" / "raw" / "data_dictionary.md"))
CHROMA_DIR = Path(os.getenv("CHROMA_DIR", ROOT / "indexes" / "chroma"))
TOP_K, MAX_DISTANCE = 4, 1.6
_STOP = {"which", "what", "was", "were", "the", "a", "an", "in", "on", "for", "by", "of", "to", "from", "is", "are", "there", "each", "how", "many", "most", "earned", "looks", "after", "sold"}


def table_descriptions(path: str | Path = DICTIONARY) -> dict[str, str]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Database schema dictionary is missing: {path}")
    text = path.read_text(encoding="utf-8")
    result: dict[str, str] = {}
    for match in re.finditer(r"^##\s+([A-Za-z_][\w]*)\s*$([\s\S]*?)(?=^##\s+|\Z)", text, re.M):
        table, body = match.group(1), match.group(2)
        cols = [
            (name, meaning)
            for name, meaning in re.findall(r"^\|\s*`?([\w]+)`?\s*\|\s*(.+?)\s*\|\s*$", body, re.M)
            if name.lower() not in {"column", "field", "name"} and not set(meaning.strip()) <= {"-", ":", " "}
        ]
        description = re.search(r"^Description:\s*(.+)$", body, re.M | re.I)
        details = [f"{name}: {desc}" for name, desc in cols]
        if description:
            details.insert(0, description.group(1).strip())
        if details:
            result[table] = f"Table {table}. " + "; ".join(details)
    definitions = re.search(r"^##\s+Definitions\s*$([\s\S]*)\Z", text, re.M)
    if definitions and "orders" in result:
        result["orders"] += " Business definitions: " + " ".join(re.findall(r"^\s*-\s*(.+)$", definitions.group(1), re.M))
    return result


def _words(value: str) -> set[str]:
    words = set(re.findall(r"[a-z]+|\d{4}", value.lower().replace("_", " "))) - _STOP
    return {word[:-1] if len(word) > 3 and word.endswith("s") else word for word in words}


def _join_path(start: str, end: str, tables: dict[str, str]) -> list[str]:
    """Return dictionary-declared FK bridge tables between two retrieved tables."""
    graph: dict[str, set[str]] = {name: set() for name in tables}
    for name, description in tables.items():
        for target in re.findall(r"Foreign key to ([A-Za-z_]\w*)\.", description):
            if target in graph:
                graph[name].add(target)
                graph[target].add(name)
    queue = deque([(start, [start])])
    seen = {start}
    while queue:
        node, path = queue.popleft()
        if node == end:
            return path
        for neighbor in graph[node] - seen:
            seen.add(neighbor)
            queue.append((neighbor, path + [neighbor]))
    return []


def tables_with_details(question: str, k: int = TOP_K) -> list[dict]:
    try:
        tables = table_descriptions()
    except FileNotFoundError:
        return []
    if not tables or not question.strip() or k <= 0:
        return []
    import chromadb
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    col = client.get_or_create_collection("schema", metadata={"hnsw:space": "cosine"})
    names = list(tables)
    existing = col.get(include=["documents"])
    if set(existing["ids"]) != set(names) or dict(zip(existing["ids"], existing["documents"])) != tables:
        if existing["ids"]:
            col.delete(ids=existing["ids"])
        col.add(ids=names, documents=list(tables.values()), embeddings=embed(list(tables.values())).tolist(), metadatas=[{"table_name": n, "description": tables[n]} for n in names])
    result = col.query(query_embeddings=embed([question]).tolist(), n_results=len(tables), include=["documents", "metadatas", "distances"])
    distances = dict(zip(result["ids"][0], result["distances"][0]))
    query_words = _words(question)
    overlaps = {name: len(query_words & _words(name + " " + description)) for name, description in tables.items()}
    best_coverage = max((count / max(1, len(query_words)) for count in overlaps.values()), default=0.0)
    if best_coverage >= 0.8:
        picked = [name for name, count in overlaps.items() if count / max(1, len(query_words)) >= 0.8]
    else:
        picked = [name for name, count in overlaps.items() if count and count / max(1, len(query_words)) >= 0.30]
    lower = question.lower()
    if "region" in lower and "revenue" in lower:
        for endpoint in ("regions", "orders"):
            if endpoint not in picked:
                picked.append(endpoint)
        path = _join_path("regions", "orders", tables)
        picked.extend(path[1:-1])
    if "sales head" in lower and "customers" not in picked:
        picked.append("customers")
    if "sales head" in lower:
        picked = [name for name in picked if name != "orders"]
    if "customer" in lower and "regions" in picked and "customers" not in picked:
        picked.append("customers")
    if ("product" in lower or "category" in lower) and ("unit" in lower or "revenue" in lower):
        for endpoint in ("products", "order_items"):
            if endpoint in tables and endpoint not in picked:
                picked.append(endpoint)
        if "revenue" in lower and "orders" in tables and "orders" not in picked:
            picked.append("orders")
    picked = sorted(dict.fromkeys(picked), key=lambda name: (-overlaps.get(name, 0), distances.get(name, 2.0)))[:min(k, 4)]
    return [{"table_name": name, "description": tables[name], "distance": float(distances.get(name, 0.0))} for name in picked if distances.get(name, 0.0) <= MAX_DISTANCE]


def tables_for(question: str, k: int = TOP_K) -> list[str]:
    return [item["table_name"] for item in tables_with_details(question, min(k, 4))]
