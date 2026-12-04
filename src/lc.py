"""The LangChain chat model, pointed at the same free provider as src/llm_client.py."""
import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def chat_model(temperature: float = 0) -> ChatOpenAI:
    provider = os.getenv("LLM_PROVIDER", "").strip().casefold()
    provider_urls = {
        "openrouter": "https://openrouter.ai/api/v1",
        "groq": "https://api.groq.com/openai/v1",
        "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "ollama": "http://localhost:11434/v1",
    }
    base_url = os.getenv("OPENAI_BASE_URL") or os.getenv("LLM_BASE_URL") or provider_urls.get(provider)
    # Ollama's OpenAI-compatible endpoint ignores API keys. Keep any cloud
    # credential in .env away from the local HTTP request entirely.
    api_key = "ollama" if provider == "ollama" else (os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY"))
    model_name = os.getenv("OPENAI_MODEL") or os.getenv("LLM_MODEL")
    missing = [name for name, value in (("LLM_BASE_URL/OPENAI_BASE_URL", base_url),
              ("LLM_API_KEY/OPENAI_API_KEY", api_key), ("LLM_MODEL/OPENAI_MODEL", model_name)) if not value]
    if missing:
        raise ValueError("Missing LLM configuration: " + ", ".join(missing))
    return ChatOpenAI(
        base_url=base_url,
        api_key=api_key,
        model=model_name,
        temperature=temperature,
        timeout=float(os.getenv("LLM_TIMEOUT", "300")),
        max_tokens=int(os.getenv("LLM_MAX_TOKENS", "1024")),
        max_retries=4,          # LangChain's own backoff, including on HTTP 429
    )
