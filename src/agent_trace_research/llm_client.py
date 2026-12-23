"""Multi-provider LLM client with usage tracking and safe .env loading."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import json
import os
import re
import time
from typing import Any

from dotenv import load_dotenv
import httpx
from pydantic import BaseModel

from agent_trace_research.otel import TraceRecorder

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class _ProviderSpec:
    name: str
    endpoint: str
    api_key_env: str
    model_env: str
    default_model: str


_PROVIDERS: dict[str, _ProviderSpec] = {
    "groq": _ProviderSpec(
        name="groq",
        endpoint="https://api.groq.com/openai/v1/chat/completions",
        api_key_env="GROQ_API_KEY",
        model_env="GROQ_MODEL",
        default_model="openai/gpt-oss-120b",
    ),
    "openai": _ProviderSpec(
        name="openai",
        endpoint="https://api.openai.com/v1/chat/completions",
        api_key_env="OPENAI_API_KEY",
        model_env="OPENAI_MODEL",
        default_model="gpt-6-luna",
    ),
    "anthropic": _ProviderSpec(
        name="anthropic",
        endpoint="https://api.anthropic.com/v1/messages",
        api_key_env="ANTHROPIC_API_KEY",
        model_env="ANTHROPIC_MODEL",
        default_model="claude-haiku-5-5",
    ),
}

SUPPORTED_PROVIDERS: tuple[str, ...] = tuple(_PROVIDERS.keys())


class LLMResponse(BaseModel):
    """Normalized response returned by LLMClient calls."""

    text: str
    provider: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    raw_json: dict[str, Any] | None = None


class UsageTracker(BaseModel):
    """Accumulates token and call counts across LLM invocations."""

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def record(self, response: LLMResponse) -> None:
        """Add usage metrics from a single LLMResponse."""
        self.calls += 1
        self.prompt_tokens += response.prompt_tokens
        self.completion_tokens += response.completion_tokens
        self.total_tokens += response.total_tokens

    def reset(self) -> None:
        """Zero out all accumulated usage counters."""
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0


def _extract_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object from raw text, stripping think blocks and code fences."""
    cleaned = _THINK_BLOCK_RE.sub("", text).strip()
    if not cleaned:
        raise ValueError("Cannot parse JSON object from empty model response.")

    try:
        direct = json.loads(cleaned)
        if isinstance(direct, dict):
            return direct
    except json.JSONDecodeError:
        pass

    for match in _CODE_FENCE_RE.finditer(cleaned):
        candidate = match.group(1).strip()
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue

    decoder = json.JSONDecoder()
    for idx, ch in enumerate(cleaned):
        if ch != "{":
            continue
        try:
            parsed, _ = decoder.raw_decode(cleaned, idx)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue

    raise ValueError("Model response did not contain a valid JSON object.")


def _extract_openai_text(payload: dict[str, Any]) -> str:
    """Extract assistant text from OpenAI/Groq chat completions payload."""
    choices = payload.get("choices") or []
    if not choices:
        return ""
    message = choices[0].get("message") or {}
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            item.get("text", "")
            for item in content
            if isinstance(item, dict) and isinstance(item.get("text"), str)
        ]
        return "".join(parts)
    return ""


def _extract_anthropic_text(payload: dict[str, Any]) -> str:
    """Extract assistant text from Anthropic Messages API payload."""
    blocks = payload.get("content") or []
    parts: list[str] = []
    for block in blocks:
        if isinstance(block, dict) and isinstance(block.get("text"), str):
            if block.get("type") in (None, "text"):
                parts.append(block["text"])
    return "".join(parts)


class LLMClient:
    """Unified httpx-based client for Groq, OpenAI, and Anthropic chat completions."""

    def __init__(
        self,
        provider: str | None = None,
        *,
        default_provider: str | None = None,
        model: str | None = None,
        transport: httpx.BaseTransport | None = None,
        timeout: float = 30.0,
        tracker: UsageTracker | None = None,
        tracer: TraceRecorder | None = None,
        load_env: bool = True,
        api_keys: dict[str, str] | None = None,
    ) -> None:
        if load_env:
            load_dotenv(override=False)

        chosen = provider or default_provider or os.getenv("LLM_PROVIDER") or "groq"
        if chosen not in _PROVIDERS:
            raise ValueError(
                f"Unsupported provider '{chosen}'. Expected one of {SUPPORTED_PROVIDERS}."
            )

        self.default_provider = chosen
        self._default_model = model
        self._has_custom_transport = transport is not None
        self._client = httpx.Client(transport=transport, timeout=timeout)
        self.tracker = tracker or UsageTracker()
        self._tracer = tracer
        self._api_keys = dict(api_keys or {})

    def close(self) -> None:
        """Close the underlying httpx Client."""
        self._client.close()

    def __enter__(self) -> LLMClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _resolve_provider(self, provider: str | None) -> _ProviderSpec:
        name = provider or self.default_provider
        if name not in _PROVIDERS:
            raise ValueError(
                f"Unsupported provider '{name}'. Expected one of {SUPPORTED_PROVIDERS}."
            )
        return _PROVIDERS[name]

    def _resolve_model(self, spec: _ProviderSpec, model: str | None) -> str:
        if model:
            return model
        if self._default_model and spec.name == self.default_provider:
            return self._default_model
        return os.getenv(spec.model_env) or spec.default_model

    def _resolve_api_key(self, spec: _ProviderSpec) -> str:
        key = self._api_keys.get(spec.name) or os.getenv(spec.api_key_env)
        if key:
            return key
        if self._has_custom_transport:
            return "mock-transport-key"
        raise ValueError(
            f"Missing API key environment variable '{spec.api_key_env}' for provider '{spec.name}'."
        )

    def _build_request(
        self,
        spec: _ProviderSpec,
        resolved_model: str,
        api_key: str,
        messages: list[dict[str, str]],
        max_tokens: int,
        temperature: float,
    ) -> tuple[dict[str, str], dict[str, Any]]:
        if spec.name == "anthropic":
            system_parts = [
                m["content"] for m in messages if m.get("role") == "system" and m.get("content")
            ]
            chat_messages = [
                {"role": m["role"], "content": m["content"]}
                for m in messages
                if m.get("role") != "system"
            ]
            headers = {
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            }
            body: dict[str, Any] = {
                "model": resolved_model,
                "messages": chat_messages,
                "max_tokens": max_tokens,
            }
            if not (
                any(tag in resolved_model for tag in ("-5-5", "-5", "haiku-5", "sonnet-5", "opus-5", "fable-5"))
                and temperature == 0.0
            ):
                body["temperature"] = temperature
            if system_parts:
                body["system"] = "\n\n".join(system_parts)
            return headers, body

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        body: dict[str, Any] = {
            "model": resolved_model,
            "messages": messages,
        }
        if spec.name == "openai":
            body["max_completion_tokens"] = max(256, max_tokens)
            # Newer OpenAI reasoning/luna models reject non-default temperature=0.0.
            if not (
                resolved_model.startswith(("gpt-5", "gpt-6", "o1", "o3", "o4"))
                and temperature == 0.0
            ):
                body["temperature"] = temperature
        else:
            body["temperature"] = temperature
            if spec.name == "groq" and not self._has_custom_transport:
                if "gpt-oss" in resolved_model:
                    body["max_tokens"] = min(max_tokens, 1024)
                    body["reasoning_effort"] = "low"
                else:
                    body["max_tokens"] = min(max_tokens, 320)
            else:
                body["max_tokens"] = max_tokens
        return headers, body

    def _parse_response(
        self,
        spec: _ProviderSpec,
        resolved_model: str,
        data: dict[str, Any],
        latency_ms: float,
    ) -> LLMResponse:
        usage = data.get("usage") or {}
        if spec.name == "anthropic":
            text = _extract_anthropic_text(data)
            prompt_tokens = int(usage.get("input_tokens", 0) or 0)
            completion_tokens = int(usage.get("output_tokens", 0) or 0)
            total_tokens = int(usage.get("total_tokens", prompt_tokens + completion_tokens) or 0)
        else:
            text = _extract_openai_text(data)
            prompt_tokens = int(usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0)
            completion_tokens = int(
                usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0
            )
            total_tokens = int(usage.get("total_tokens", prompt_tokens + completion_tokens) or 0)

        return LLMResponse(
            text=text,
            provider=spec.name,
            model=str(data.get("model") or resolved_model),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_ms=latency_ms,
            raw_json=data,
        )

    def _post_with_retries(
        self,
        spec: _ProviderSpec,
        headers: dict[str, str],
        body: dict[str, Any],
    ) -> httpx.Response:
        """Send POST request, retrying 429 rate limits and stripping unsupported temperature."""
        payload = dict(body)
        max_attempts = 6 if not self._has_custom_transport else 2
        for attempt in range(max_attempts):
            resp = self._client.post(spec.endpoint, headers=headers, json=payload)
            if resp.status_code == 400 and "temperature" in payload:
                try:
                    msg = json.dumps(resp.json()).lower()
                except Exception:
                    msg = resp.text.lower()
                if "temperature" in msg:
                    payload.pop("temperature", None)
                    continue
            if resp.status_code == 429 and attempt < max_attempts - 1 and not self._has_custom_transport:
                err_lower = resp.text.lower()
                if "otpm" in err_lower or "reduce max_tokens" in err_lower:
                    if "max_tokens" in payload:
                        payload["max_tokens"] = max(128, min(int(payload["max_tokens"]), 256) // 2 if int(payload["max_tokens"]) <= 256 else 256)
                retry_after = resp.headers.get("retry-after")
                delay: float | None = None
                if retry_after:
                    try:
                        delay = float(retry_after) + 0.5
                    except ValueError:
                        delay = None
                if delay is None:
                    delay = min(30.0, 5.0 * (attempt + 1))
                time.sleep(min(65.0, max(1.0, delay)))
                continue
            return resp
        return resp

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        provider: str | None = None,
        model: str | None = None,
        max_tokens: int = 256,
        temperature: float = 0.0,
    ) -> LLMResponse:
        """Send a chat completion request to the configured provider."""
        spec = self._resolve_provider(provider)
        resolved_model = self._resolve_model(spec, model)
        api_key = self._resolve_api_key(spec)
        headers, body = self._build_request(
            spec, resolved_model, api_key, messages, max_tokens, temperature
        )

        span_ctx = (
            self._tracer.start_span(
                "chat",
                provider_name=spec.name,
                model=resolved_model,
            )
            if self._tracer is not None
            else nullcontext(None)
        )

        start_ns = time.perf_counter_ns()
        with span_ctx as span:
            resp = self._post_with_retries(spec, headers, body)
            if resp.is_error:
                err_detail = ""
                try:
                    err_obj = resp.json().get("error")
                    if isinstance(err_obj, dict) and err_obj.get("message"):
                        err_detail = f" ({err_obj.get('code', 'error')}: {err_obj['message']})"
                except Exception:
                    pass
                raise RuntimeError(
                    f"LLM API request to provider '{spec.name}' failed with status {resp.status_code}{err_detail}."
                )
            data = resp.json()
            latency_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
            llm_response = self._parse_response(spec, resolved_model, data, latency_ms)
            self.tracker.record(llm_response)
            if span is not None and self._tracer is not None:
                self._tracer.set_span_attributes(
                    span,
                    prompt_tokens=llm_response.prompt_tokens,
                    completion_tokens=llm_response.completion_tokens,
                    total_tokens=llm_response.total_tokens,
                )
            return llm_response

    def complete_json(
        self,
        messages: list[dict[str, str]],
        *,
        provider: str | None = None,
        model: str | None = None,
        max_tokens: int = 256,
        temperature: float = 0.0,
    ) -> tuple[dict[str, Any], LLMResponse]:
        """Complete a prompt and parse a JSON object, retrying once with expanded max_tokens on truncated output."""
        last_err: Exception | None = None
        token_budgets = [max_tokens, min(max(max_tokens * 2, 1024), 2048)]
        for budget in token_budgets:
            response = self.complete(
                messages,
                provider=provider,
                model=model,
                max_tokens=budget,
                temperature=temperature,
            )
            try:
                parsed = _extract_json_object(response.text)
                return parsed, response
            except ValueError as exc:
                last_err = exc
        assert last_err is not None
        raise last_err
