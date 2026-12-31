"""Provider-agnostic structured LLM client backed by LiteLLM."""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable, Sequence
from typing import Any

from pydantic import BaseModel

from .telemetry import set_output, span

DEFAULT_MODEL = "gpt-5.6-terra"
_RETRY_BACKOFF_SECONDS = 2.0
_DEFAULT_MAX_TRANSPORT_RETRIES = 5
_MAX_BACKOFF_SECONDS = 32.0
_NON_RETRYABLE_MARKERS = (
    "credit_balance_exhausted",
    "insufficient_quota",
    "exceed your available credits",
    "402",
    "invalid_api_key",
    "authentication",
)
_SAFETY_MARKERS = (
    "contentpolicyviolation",
    "content_policy_violation",
    "usage policy",
    "flagged by our safety system",
)
_TRANSIENT_MARKERS = (
    "ratelimit",
    "rate_limit",
    "429",
    "engine_overloaded",
    "apiconnectionerror",
    "serviceunavailable",
    "502",
    "503",
    "bad gateway",
    "payload is not completed",
    "transferencodingerror",
    "chunked",
    "timeout",
    "timed out",
    "temporarily unavailable",
)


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


def format_system_prompt(instructions: str, response_model: type[BaseModel]) -> str:
    """Format the system prompt and compact JSON schema shared across cached turns."""
    schema_hint = json.dumps(
        _compact_schema(response_model.model_json_schema()),
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return (
        f"{instructions.rstrip()}\n\n"
        f"Return one JSON object matching this JSON Schema:\n{schema_hint}"
    )


class LLMClient:
    """Return structurally validated Pydantic output across any LiteLLM provider."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        base_url: str | None = None,
        timeout: float = 120.0,
        max_output_tokens: int | None = None,
        reasoning_effort: str | None = None,
        retry_delay: float = _RETRY_BACKOFF_SECONDS,
        max_transport_retries: int = _DEFAULT_MAX_TRANSPORT_RETRIES,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self.timeout = timeout
        self.max_output_tokens = max_output_tokens
        self.reasoning_effort = reasoning_effort
        self.retry_delay = retry_delay
        self.max_transport_retries = max(0, max_transport_retries)

    def complete[T: BaseModel](
        self,
        response_model: type[T],
        *,
        instructions: str = "",
        system_prompt: str | None = None,
        payload: dict[str, Any] | None = None,
        messages: Sequence[dict[str, str]] | None = None,
        max_output_tokens: int | None = None,
        max_attempts: int = 2,
        on_attempt: Callable[[dict], None] | None = None,
    ) -> tuple[T, dict[str, int]]:
        if max_attempts < 1:
            raise ValueError("max_attempts must be positive")
        if (payload is None) == (messages is None):
            raise ValueError("pass exactly one of payload or messages")
        api_base = self.base_url or (
            os.getenv("OPENAI_BASE_URL") if "/" not in self.model else None
        )
        resolved_model = _resolve_model(self.model, api_base)
        output_limit = _minimum(self.max_output_tokens, max_output_tokens)
        name = _schema_name(response_model)
        content = ""
        usage: dict[str, int] = {}
        attempts = 0
        resolved_system = (
            system_prompt
            if system_prompt is not None
            else format_system_prompt(instructions, response_model)
        )
        request_messages: list[dict[str, Any]] = (
            [{"role": "system", "content": resolved_system}, *messages]
            if messages is not None
            else [
                {"role": "system", "content": resolved_system},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ]
        )
        is_claude = _is_claude_model(resolved_model)
        request: dict[str, Any] = {
            "model": resolved_model,
            "timeout": self.timeout,
            "drop_params": True,
        }
        if not is_claude:
            request["response_format"] = {"type": "json_object"}
        if api_base:
            request["api_base"] = api_base
        if output_limit is not None:
            request["max_tokens"] = output_limit
        elif is_claude:
            # Cap default output reservation so OpenRouter doesn't reserve 64k-128k tokens/call.
            request["max_tokens"] = 16384
        if self.reasoning_effort:
            request["reasoning_effort"] = self.reasoning_effort

        span_input = (
            {"instructions": instructions or resolved_system, "messages": list(messages)}
            if messages is not None
            else {"instructions": instructions or resolved_system, "payload": payload}
        )
        saw_content_policy = False
        with span(
            f"llm.{name}",
            span_type="LLM",
            input=span_input,
            **{"gen_ai.request.model": self.model},
        ) as active_span:
            try:
                model_attempts = 0
                transport_retries = 0
                attempt_messages = request_messages
                while True:
                    attempts += 1
                    content = ""
                    attempt_usage: dict[str, int] = {}
                    call_request = {
                        **request,
                        "messages": (
                            _with_claude_cache_control(attempt_messages)
                            if is_claude
                            else attempt_messages
                        ),
                    }
                    try:
                        response = _litellm().completion(**call_request)
                        content = _message_content(response)
                        attempt_usage = _extract_usage(getattr(response, "usage", None))
                        for key, amount in attempt_usage.items():
                            usage[key] = usage.get(key, 0) + amount
                        value = response_model.model_validate_json(_strip_json_fences(content))
                    except Exception as exc:
                        is_safety = _is_safety_filter_error(exc)
                        is_transport = _is_transient_transport_error(exc)
                        if is_safety:
                            saw_content_policy = True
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
                        if is_transport:
                            transport_retries += 1
                            if transport_retries > self.max_transport_retries:
                                raise
                            if self.retry_delay > 0:
                                delay = min(
                                    _MAX_BACKOFF_SECONDS,
                                    self.retry_delay * (2 ** (transport_retries - 1)),
                                )
                                time.sleep(delay)
                            continue
                        model_attempts += 1
                        if not (isinstance(exc, ValueError) or is_safety) or (
                            model_attempts >= max_attempts
                        ):
                            raise
                        if is_safety:
                            if self.retry_delay > 0:
                                time.sleep(self.retry_delay)
                        else:
                            # Feed validation error back without mutating caller history.
                            feedback = (
                                f"Invalid JSON for {name}: {exc}\n"
                                "Return only one valid JSON object matching the schema."
                            )
                            attempt_messages = [
                                *request_messages,
                                *([{"role": "assistant", "content": content}] if content else []),
                                {"role": "user", "content": feedback},
                            ]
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
                status = (
                    "content_policy"
                    if saw_content_policy or _is_safety_filter_error(exc)
                    else "invalid_response"
                    if isinstance(exc, ValueError)
                    else "failed"
                )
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


def _is_claude_model(model: str) -> bool:
    return "claude" in model.lower()


def _with_claude_cache_control(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mark system prompt and latest message ephemeral for Anthropic/OpenRouter KV caching."""
    if not messages:
        return messages
    breakpoints = {0, len(messages) - 1}
    return [
        {**msg, "cache_control": {"type": "ephemeral"}} if idx in breakpoints else msg
        for idx, msg in enumerate(messages)
    ]


def _strip_json_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        return stripped
    if stripped.startswith("```"):
        stripped = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", stripped)
        return re.sub(r"\s*```$", "", stripped).strip()
    start, end = stripped.find("{"), stripped.rfind("}")
    if start != -1 and end > start:
        return stripped[start : end + 1].strip()
    return stripped


def _nested_int(obj: Any, *keys: str) -> int | None:
    cur = obj
    for key in keys:
        if cur is None:
            return None
        cur = cur.get(key) if isinstance(cur, dict) else getattr(cur, key, None)
    return cur if isinstance(cur, int) and not isinstance(cur, bool) else None


def _extract_usage(raw: Any) -> dict[str, int]:
    if raw is None:
        return {}
    inp = _nested_int(raw, "prompt_tokens")
    if inp is None:
        inp = _nested_int(raw, "input_tokens")
    out = _nested_int(raw, "completion_tokens")
    if out is None:
        out = _nested_int(raw, "output_tokens")
    tot = _nested_int(raw, "total_tokens")
    cached = _nested_int(raw, "prompt_tokens_details", "cached_tokens")
    if cached is None:
        cached = _nested_int(raw, "input_tokens_details", "cached_tokens")
    if cached is None:
        cached = _nested_int(raw, "cached_tokens")
    if cached is None:
        cached = _nested_int(raw, "cache_read_input_tokens")
    reasoning = _nested_int(raw, "completion_tokens_details", "reasoning_tokens")
    if reasoning is None:
        reasoning = _nested_int(raw, "output_tokens_details", "reasoning_tokens")
    if reasoning is None:
        reasoning = _nested_int(raw, "reasoning_tokens")
    result: dict[str, int] = {}
    if inp is not None:
        result["input_tokens"] = inp
    if out is not None:
        result["output_tokens"] = out
    if cached is not None:
        result["cached_tokens"] = cached
    if reasoning is not None:
        result["reasoning_tokens"] = reasoning
    if tot is not None:
        result["total_tokens"] = tot
    return result


def _minimum(*values: int | None) -> int | None:
    present = [value for value in values if value is not None]
    return min(present) if present else None


def _is_safety_filter_error(exc: Exception) -> bool:
    text = f"{type(exc).__name__}: {exc}".casefold()
    return any(marker in text for marker in _SAFETY_MARKERS)


def _is_transient_transport_error(exc: Exception) -> bool:
    text = f"{type(exc).__name__}: {exc}".casefold()
    if any(marker in text for marker in _NON_RETRYABLE_MARKERS) or _is_safety_filter_error(exc):
        return False
    return any(marker in text for marker in _TRANSIENT_MARKERS)


def _is_retryable_provider_error(exc: Exception) -> bool:
    return _is_safety_filter_error(exc) or _is_transient_transport_error(exc)


def _compact_schema(node: Any) -> Any:
    """Strip verbose Pydantic schema metadata so the prompt schema hint stays small."""
    if isinstance(node, dict):
        return {
            key: _compact_schema(val)
            for key, val in node.items()
            if key not in {"title", "default", "additionalProperties"}
        }
    if isinstance(node, list):
        return [_compact_schema(item) for item in node]
    return node


def _schema_name(response_model: type[BaseModel]) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", response_model.__name__).lower()
