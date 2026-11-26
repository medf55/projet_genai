"""Couche LLM open source locale via Ollama (Qwen 2.5)."""

from __future__ import annotations

import json
import time
import urllib.request
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_ollama import ChatOllama

from maintidoc_rag.config import Settings


def extract_text_content(content: Any) -> str:
    """Normalise le contenu texte retourné par LangChain."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text", "")
                if text:
                    parts.append(str(text))
        return "\n\n".join(parts).strip()
    return str(content).strip()


def check_ollama_status(base_url: str, timeout: float = 2.0) -> tuple[bool, list[str], str]:
    """Vérifie la disponibilité d'Ollama via `/api/tags` et liste les modèles."""
    url = f"{base_url.rstrip('/')}/api/tags"
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = [str(m.get("name", "")) for m in data.get("models", []) if m.get("name")]
        return True, models, ""
    except Exception as exc:
        return False, [], str(exc)


def create_chat_model(
    settings: Settings,
    model_override: str | None = None,
    temperature: float = 0.0,
) -> BaseChatModel:
    """Instancie le modèle open source local `ChatOllama` (Qwen 2.5)."""
    model_name = model_override or settings.ollama_model
    return ChatOllama(
        model=model_name,
        base_url=settings.ollama_base_url,
        temperature=temperature,
        num_ctx=settings.ollama_num_ctx,
        num_predict=settings.ollama_num_predict,
        repeat_penalty=1.18,
    )


_TRANSIENT_MARKERS = ("503", "500", "unavailable", "timed out", "connection reset")


def invoke_with_retry(
    runnable: Any,
    payload: Any,
    max_attempts: int = 2,
    base_delay: float = 2.0,
) -> Any:
    """Relance un appel Ollama uniquement sur erreur réseau/serveur transitoire."""
    for attempt in range(max_attempts):
        try:
            return runnable.invoke(payload)
        except Exception as exc:
            msg = str(exc).lower()
            is_transient = any(marker in msg for marker in _TRANSIENT_MARKERS)
            if not is_transient or attempt >= max_attempts - 1:
                raise
            time.sleep(base_delay * (attempt + 1))
