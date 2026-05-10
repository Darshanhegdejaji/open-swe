import os
from typing import Literal, TypedDict, Unpack

from langchain.chat_models import init_chat_model

OPENAI_RESPONSES_WS_BASE_URL = "wss://api.openai.com/v1"

# Anthropic SDK default is 2; a 529 burst can outlive that. Bump to give the
# primary provider a fair chance before the fallback middleware kicks in.
DEFAULT_MAX_RETRIES = 6

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")

# OpenAI-compatible local server base URL (LM Studio, vLLM, etc.)
LOCAL_OPENAI_BASE_URL = os.environ.get("LOCAL_OPENAI_BASE_URL", "")


OpenAIReasoningEffort = Literal["none", "low", "medium", "high", "xhigh"]


class OpenAIReasoning(TypedDict, total=False):
    effort: OpenAIReasoningEffort


class ModelKwargs(TypedDict, total=False):
    max_tokens: int | None
    reasoning: OpenAIReasoning | None
    temperature: float | None
    max_retries: int | None


def make_model(model_id: str, **kwargs: Unpack[ModelKwargs]):
    model_kwargs: dict[str, object] = kwargs.copy()

    # --- Ollama local models ---
    if model_id.startswith("ollama:"):
        from langchain_ollama import ChatOllama

        ollama_model = model_id.removeprefix("ollama:")
        return ChatOllama(
            model=ollama_model,
            base_url=OLLAMA_BASE_URL,
            temperature=float(model_kwargs.pop("temperature", 0) or 0),
            num_predict=int(model_kwargs.pop("max_tokens", -1) or -1),
        )

    # --- OpenAI-compatible local servers (LM Studio, vLLM, etc.) ---
    if model_id.startswith("local:"):
        actual_model = model_id.removeprefix("local:")
        base_url = LOCAL_OPENAI_BASE_URL or "http://localhost:1234/v1"
        model_kwargs.pop("reasoning", None)  # reasoning not supported locally
        model_kwargs["openai_api_key"] = "not-needed"
        return init_chat_model(
            model=f"openai:{actual_model}",
            base_url=base_url,
            **model_kwargs,
        )

    # --- Groq cloud models ---
    if model_id.startswith("groq:"):
        from langchain_groq import ChatGroq

        groq_model = model_id.removeprefix("groq:")
        model_kwargs.pop("reasoning", None)  # reasoning not supported on Groq
        return ChatGroq(
            model=groq_model,
            temperature=float(model_kwargs.pop("temperature", 0) or 0),
            max_tokens=int(model_kwargs.pop("max_tokens", 8192) or 8192),
            max_retries=int(model_kwargs.pop("max_retries", DEFAULT_MAX_RETRIES) or DEFAULT_MAX_RETRIES),
        )

    # --- Cloud OpenAI (Responses API) ---
    model_kwargs.setdefault("max_retries", DEFAULT_MAX_RETRIES)
    if model_id.startswith("openai:"):
        model_kwargs["base_url"] = OPENAI_RESPONSES_WS_BASE_URL
        model_kwargs["use_responses_api"] = True

    return init_chat_model(model=model_id, **model_kwargs)


def fallback_model_id_for(primary_model_id: str) -> str | None:
    """Return the cross-provider fallback model id for a given primary, if any.

    Local providers (ollama:, local:, groq:) have no cross-provider fallback.
    Anthropic primaries fall back to OpenAI and vice versa.
    """
    if primary_model_id.startswith(("ollama:", "local:", "groq:")):
        return None
    if primary_model_id.startswith("anthropic:"):
        return "openai:gpt-5.5"
    if primary_model_id.startswith("openai:"):
        return "anthropic:claude-opus-4-5"
    return None

