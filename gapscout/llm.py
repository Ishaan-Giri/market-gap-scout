"""Gemini wrapper: JSON output, disk cache, call budget, rate limit, retries."""
import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Protocol, TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)

RETRY_CODES = {429, 500, 502, 503, 504}


class BudgetExceeded(RuntimeError):
    pass


class LLMError(RuntimeError):
    """Gemini could not be reached or refused the request."""


def _network_error(exc: Exception) -> bool:
    return type(exc).__module__.partition(".")[0] in ("httpx", "httpx2")


class LLM(Protocol):
    def ask(self, prompt: str, schema: type[T], system: str = "") -> T: ...


class GeminiLLM:
    def __init__(self, model: str, cache_dir: Path, max_calls: int,
                 requests_per_minute: int = 10, client=None,
                 sleep=time.sleep, clock=time.monotonic):
        if client is None:
            key = os.environ.get("GEMINI_API_KEY")
            if not key:
                raise RuntimeError("GEMINI_API_KEY is not set. Copy .env.example to .env and add it.")
            from google import genai
            # v1 does not serve the "-latest" model aliases; newer SDKs default to it.
            client = genai.Client(api_key=key, http_options={"api_version": "v1beta"})
        self.client = client
        self.model = model
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_calls = max_calls
        self.interval = 60.0 / max(requests_per_minute, 1)
        self._sleep, self._clock = sleep, clock
        self._lock = threading.Lock()
        self._next_slot = 0.0
        self.stats = {"calls": 0, "cache_hits": 0, "retries": 0,
                      "prompt_tokens": 0, "output_tokens": 0}

    def _cache_path(self, prompt: str, schema: type[BaseModel], system: str) -> Path:
        key = json.dumps([self.model, system, prompt, schema.model_json_schema()], sort_keys=True)
        return self.cache_dir / (hashlib.sha256(key.encode()).hexdigest() + ".json")

    def _wait_for_slot(self):
        with self._lock:
            now = self._clock()
            wait = max(0.0, self._next_slot - now)
            self._next_slot = max(now, self._next_slot) + self.interval
        if wait:
            self._sleep(wait)

    def _call(self, prompt: str, schema: type[BaseModel], system: str) -> str:
        delay = 5.0
        for attempt in range(5):
            if self.stats["calls"] >= self.max_calls:
                raise BudgetExceeded(f"LLM call budget of {self.max_calls} used up")
            self._wait_for_slot()
            self.stats["calls"] += 1
            try:
                response = self.client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config={
                        "system_instruction": system or None,
                        "temperature": 0.0,
                        "response_mime_type": "application/json",
                        "response_schema": schema,
                    },
                )
            except Exception as exc:
                code, offline = getattr(exc, "code", None), _network_error(exc)
                if (code not in RETRY_CODES and not offline) or attempt == 4:
                    if isinstance(code, int) or offline:
                        raise LLMError(f"Gemini request failed: {exc}") from exc
                    raise
                self.stats["retries"] += 1
                self._sleep(delay)
                delay *= 2
                continue
            usage = getattr(response, "usage_metadata", None)
            self.stats["prompt_tokens"] += getattr(usage, "prompt_token_count", 0) or 0
            self.stats["output_tokens"] += getattr(usage, "candidates_token_count", 0) or 0
            return response.text or ""
        raise RuntimeError("unreachable")

    def ask(self, prompt: str, schema: type[T], system: str = "") -> T:
        path = self._cache_path(prompt, schema, system)
        if path.exists():
            self.stats["cache_hits"] += 1
            return schema.model_validate_json(path.read_text())
        error = None
        for _ in range(2):
            text = self._call(prompt, schema, system)
            try:
                result = schema.model_validate_json(text)
            except ValidationError as exc:
                error = exc
                continue
            path.write_text(text)
            return result
        raise RuntimeError(f"model returned invalid JSON for {schema.__name__}: {error}")
