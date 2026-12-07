"""Text generation backends (same choices as the course homework).

* OPENROUTER_API_KEY set -> OpenRouter, OpenAI-compatible API via langchain-openai (HW7 7-2.py)
* OPENAI_API_KEY set     -> OpenAI directly
* otherwise              -> local Ollama Llama-3.2-1B-Instruct (HW5 rag_optimized.py)
* LLM_BACKEND=ollama|openai|openrouter forces one of them (keys are also read from the shell)

Keys are read from genai_final/.env (see .env.example). For the A/B/C experiment every
system must use the SAME backend, so the backend is fixed per run.
"""
import os
import time

import ollama
from dotenv import load_dotenv

from .config import LOCAL_LLM, ROOT

load_dotenv(ROOT / ".env")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openai/gpt-4.1-mini")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")


def backend():
    forced = os.getenv("LLM_BACKEND", "").lower()
    if forced == "ollama":
        return "ollama", LOCAL_LLM
    if forced == "openai" and os.getenv("OPENAI_API_KEY"):
        return "openai", OPENAI_MODEL
    if forced == "openrouter" and os.getenv("OPENROUTER_API_KEY"):
        return "openrouter", OPENROUTER_MODEL
    if os.getenv("OPENROUTER_API_KEY"):
        return "openrouter", OPENROUTER_MODEL
    if os.getenv("OPENAI_API_KEY"):
        return "openai", OPENAI_MODEL
    return "ollama", LOCAL_LLM


def chat(system, user, temperature=0.2):
    """Return {"text", "model", "provider", "seconds"}."""
    provider, model = backend()
    started = time.perf_counter()
    if provider == "ollama":
        response = ollama.chat(model=model, messages=[{"role": "system", "content": system},
                                                      {"role": "user", "content": user}],
                               options={"temperature": temperature, "num_ctx": 4096})
        text, served_by = response["message"]["content"], model
    else:
        from langchain_openai import ChatOpenAI  # imported lazily: only needed with an API key
        kwargs = {"api_key": os.getenv("OPENROUTER_API_KEY"), "base_url": "https://openrouter.ai/api/v1"} \
            if provider == "openrouter" else {"api_key": os.getenv("OPENAI_API_KEY")}
        message = ChatOpenAI(model=model, temperature=temperature, **kwargs).invoke(
            [("system", system), ("human", user)])
        text, served_by = message.content, message.response_metadata.get("model_name", model)
    return {"text": text.strip(), "model": served_by, "provider": provider,
            "seconds": round(time.perf_counter() - started, 2)}


def supports_tools():
    """The agent loop needs tool calling, which the local 1B model does not support reliably."""
    return backend()[0] != "ollama"


def chat_model(temperature=0.2):
    """A LangChain chat model for the agent loop (OpenAI or OpenRouter, both support tools)."""
    provider, model = backend()
    if provider == "ollama":
        raise RuntimeError("The agent loop needs an API backend with tool calling: set OPENAI_API_KEY or "
                           "OPENROUTER_API_KEY.")
    from langchain_openai import ChatOpenAI
    kwargs = {"api_key": os.getenv("OPENROUTER_API_KEY"), "base_url": "https://openrouter.ai/api/v1"} \
        if provider == "openrouter" else {"api_key": os.getenv("OPENAI_API_KEY")}
    return ChatOpenAI(model=model, temperature=temperature, **kwargs)
