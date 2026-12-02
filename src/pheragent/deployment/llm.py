"""Provider-agnostic structured LLM client backed by LiteLLM."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel

from .telemetry import set_output, span

DEFAULT_MODEL = "gpt-5.6-terra"


def _litellm():
    import litellm

    return litellm


class LLMError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        status: str = "failed",
        response: str = "",
        usage: dict[str, int] | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.response = response
        self.usage = usage or {}


def _resolve_model(model: str, api_base: str | None) -> str:
    if "/" in model:
        return model
    return f"openai/{model}" if api_base else model


def check_credentials(model: str, *, base_url: str | None = None) -> None:
    """Fail fast when required provider credentials for model are missing."""
    api_base = base_url or os.getenv("OPENAI_BASE_URL")
    resolved = _resolve_model(model, api_base)
    if api_base and resolved.startswith("openai/"):
        if not os.getenv("OPENAI_API_KEY"):
            raise ValueError("OPENAI_API_KEY is required before acquiring deployment sources")
        return
    env_check = _litellm().validate_environment(resolved)
    missing = env_check.get("missing_keys") or []
    if not env_check.get("keys_in_environment", True) and missing:
        raise ValueError(f"{', '.join(missing)} is required for model {model}")
    if (
        "/" not in model
        and not env_check.get("keys_in_environment", False)
        and not os.getenv("OPENAI_API_KEY")
    ):
        raise ValueError("OPENAI_API_KEY is required before acquiring deployment sources")


class LLMClient:
    """Return structurally validated Pydantic output across any LiteLLM provider."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        base_url: str | None = None,
        timeout: float = 120.0,
        max_output_tokens: int | None = 3500,
        reasoning_effort: str | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self.timeout = timeout
        self.max_output_tokens = max_output_tokens
        self.reasoning_effort = reasoning_effort

    def complete[T: BaseModel](
        self,
        response_model: type[T],
        *,
        instructions: str,
        payload: dict[str, Any],
        max_output_tokens: int | None = None,
        max_attempts: int = 2,
        on_attempt: Callable[[dict], None] | None = None,
    ) -> tuple[T, dict[str, int]]:
        if max_attempts < 1:
            raise ValueError("max_attempts must be positive")
        api_base = self.base_url or (
            os.getenv("OPENAI_BASE_URL") if "/" not in self.model else None
        )
        resolved_model = _resolve_model(self.model, api_base)
        output_limit = _minimum(self.max_output_tokens, max_output_tokens)
        name = _schema_name(response_model)
        content = ""
        usage: dict[str, int] = {}
        attempts = 0
        request: dict[str, Any] = {
            "model": resolved_model,
            "messages": [
                {"role": "system", "content": instructions},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            "response_format": response_model,
            "timeout": self.timeout,
            "drop_params": True,
        }
        if api_base:
            request["api_base"] = api_base
        if output_limit is not None:
            request["max_tokens"] = output_limit
        if self.reasoning_effort:
            request["reasoning_effort"] = self.reasoning_effort

        with span(
            f"llm.{name}",
            span_type="LLM",
            input={"instructions": instructions, "payload": payload},
            **{"gen_ai.request.model": self.model},
        ) as active_span:
            try:
                for attempts in range(1, max_attempts + 1):
                    content = ""
                    attempt_usage: dict[str, int] = {}
                    try:
                        response = _litellm().completion(**request)
                        content = _message_content(response)
                        attempt_usage = _extract_usage(getattr(response, "usage", None))
                        for key, amount in attempt_usage.items():
                            usage[key] = usage.get(key, 0) + amount
                        value = response_model.model_validate_json(_strip_json_fences(content))
                    except Exception as exc:
                        if on_attempt:
                            on_attempt(
                                {
                                    "attempt": attempts,
                                    "status": "failed",
                                    "output": content,
                                    "usage": attempt_usage,
                                    "error": str(exc),
                                }
                            )
                        if not isinstance(exc, ValueError) or attempts == max_attempts:
                            raise
                    else:
                        if on_attempt:
                            on_attempt(
                                {
                                    "attempt": attempts,
                                    "status": "succeeded",
                                    "output": content,
                                    "usage": attempt_usage,
                                }
                            )
                        break
            except Exception as exc:
                status = "invalid_response" if isinstance(exc, ValueError) else "failed"
                usage["requests"] = max(attempts, 1, int(usage.get("requests", 0)))
                message = f"{name.replace('_', ' ')} request failed: {exc}"
                set_output(active_span, {"status": status, "error": message}, usage)
                raise LLMError(message, status=status, response=content, usage=usage) from exc

            usage["requests"] = max(attempts, 1, int(usage.get("requests", 0)))
            set_output(active_span, {"status": "succeeded", "response": content}, usage)
            return value, usage


def _message_content(response: Any) -> str:
    choices = getattr(response, "choices", None) or []
    if not choices:
        raise ValueError("LLM response contained no choices")
    message = getattr(choices[0], "message", None)
    content = getattr(message, "content", None)
    if not isinstance(content, str) or not content.strip():
        raise ValueError("LLM response contained empty message content")
    return content


def _strip_json_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    return stripped.strip()


def _extract_usage(raw: Any) -> dict[str, int]:
    if raw is None:
        return {}
    getter = raw.get if isinstance(raw, dict) else lambda k: getattr(raw, k, None)
    inp = getter("prompt_tokens") if getter("prompt_tokens") is not None else getter("input_tokens")
    out = (
        getter("completion_tokens")
        if getter("completion_tokens") is not None
        else getter("output_tokens")
    )
    tot = getter("total_tokens")
    result: dict[str, int] = {}
    if isinstance(inp, int):
        result["input_tokens"] = inp
    if isinstance(out, int):
        result["output_tokens"] = out
    if isinstance(tot, int):
        result["total_tokens"] = tot
    return result


def _minimum(*values: int | None) -> int | None:
    present = [value for value in values if value is not None]
    return min(present) if present else None


def _schema_name(response_model: type[BaseModel]) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", response_model.__name__).lower()
