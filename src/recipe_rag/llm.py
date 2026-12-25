"""Thin client for any OpenAI-compatible chat endpoint: structured output, disk cache, cost, latency."""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from dataclasses import dataclass
from functools import lru_cache

from openai import (
    APIConnectionError,
    APIStatusError,
    AuthenticationError,
    BadRequestError,
    OpenAI,
    PermissionDeniedError,
    RateLimitError,
)
from pydantic import BaseModel, ValidationError
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_random_exponential

from . import config

_PRICES = json.loads((config.ROOT / "prices.json").read_text())
PRICES = {**_PRICES["usd_per_million_tokens"], **_PRICES["self_hosted_usd_per_hour"]}

# Provider-specific switches, for example turning off Qwen3 "thinking" on llama-server. The default bounds the cost of one call.
EXTRA_BODY = json.loads(os.environ.get("LLM_EXTRA_BODY", '{"max_tokens": 2200}'))


class LLMUnavailable(RuntimeError):
    """No key is configured, or the provider refused the request for good."""


@dataclass
class Reply[M: BaseModel]:
    parsed: M | None
    text: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    cost_usd: float


def cost(model: str, input_tokens: int, output_tokens: int, latency_s: float) -> float:
    """Hosted models are priced per token. Self-hosted ones cost the machine time they occupy."""
    if model in _PRICES["self_hosted_usd_per_hour"]:
        return latency_s / 3600 * _PRICES["self_hosted_usd_per_hour"][model]
    if model not in PRICES:
        raise KeyError(f"add {model} to prices.json: cost is a reported result, so it is never guessed")
    p = PRICES[model]
    return (input_tokens * p["input"] + output_tokens * p["output"]) / 1e6


@lru_cache(maxsize=1)
def _client() -> OpenAI:
    if not config.llm_api_key():
        raise LLMUnavailable("Set GEMINI_API_KEY (see README, 'Run it yourself').")
    return OpenAI(base_url=config.LLM_BASE_URL, api_key=config.llm_api_key(), timeout=config.LLM_TIMEOUT, max_retries=0)


def _transient(e: BaseException) -> bool:
    return isinstance(e, RateLimitError | APIConnectionError) or (isinstance(e, APIStatusError) and e.status_code >= 500)


_pace_lock = threading.Lock()
_next_call = 0.0


def _pace() -> None:
    """Spread calls evenly to stay under a per-minute quota."""
    global _next_call
    if not config.LLM_CALLS_PER_MINUTE:
        return
    with _pace_lock:
        wait = _next_call - time.monotonic()
        _next_call = max(time.monotonic(), _next_call) + 60 / config.LLM_CALLS_PER_MINUTE
    if wait > 0:
        time.sleep(wait)


@retry(retry=retry_if_exception(_transient), wait=wait_random_exponential(min=1, max=60),
       stop=stop_after_attempt(config.LLM_ATTEMPTS), reraise=True)
def _call(model: str, messages: list[dict], schema: dict, name: str):
    _pace()
    start = time.perf_counter()
    try:
        r = _client().chat.completions.create(
            model=model, messages=messages, temperature=0, extra_body=EXTRA_BODY,
            response_format={"type": "json_schema", "json_schema": {"name": name, "schema": schema}})
    except BadRequestError:  # endpoint without schema support: the schema is also in the prompt
        start = time.perf_counter()
        r = _client().chat.completions.create(model=model, messages=messages, extra_body=EXTRA_BODY, response_format={"type": "json_object"})
    return r, time.perf_counter() - start


def strict_schema(kind: type[BaseModel]) -> dict:
    """JSON schema with every field required: models tend to leave out a field that has a default."""
    schema = kind.model_json_schema()
    for part in (schema, *schema.get("$defs", {}).values()):
        if "properties" in part:
            part["required"] = list(part["properties"])
            part["additionalProperties"] = False
    return schema


def parse_json[T: BaseModel](text: str, kind: type[T]) -> T | None:
    m = re.search(r"\{.*\}", text, re.S)
    try:
        return kind.model_validate_json(m[0]) if m else None
    except ValidationError:
        return None


def complete[T: BaseModel](model: str, system: str, user: str, kind: type[T], use_cache: bool = True) -> Reply[T]:
    """One structured completion. Latency excludes retries and is stored with the cached reply."""
    schema = strict_schema(kind)
    messages = [{"role": "system", "content": f"{system}\n\nReply with JSON matching this schema:\n{json.dumps(schema)}"},
                {"role": "user", "content": user}]
    key = hashlib.sha256(json.dumps([config.LLM_BASE_URL, model, messages]).encode()).hexdigest()
    path = config.CACHE / "llm" / key[:2] / f"{key}.json"
    if use_cache and path.exists():
        hit = json.loads(path.read_text())
    else:
        try:
            r, latency = _call(model, messages, schema, kind.__name__)
        except (RateLimitError, AuthenticationError, PermissionDeniedError) as e:
            raise LLMUnavailable(f"{type(e).__name__}: {e}"[:300]) from e
        hit = {"text": r.choices[0].message.content or "", "in": r.usage.prompt_tokens,
               "out": r.usage.completion_tokens, "latency": latency}
        if use_cache:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(hit))
    return Reply(parse_json(hit["text"], kind), hit["text"], hit["in"], hit["out"], hit["latency"],
                 cost(model, hit["in"], hit["out"], hit["latency"]))
