"""An OpenAI-compatible chat client on urllib."""

import http.client
import json
import os
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any

RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524, 529})
MAX_BACKOFF_SECONDS = 60.0


class ServiceError(RuntimeError):
    """A model service that failed or refused a request."""


@dataclass(frozen=True)
class Reply:
    """One choice of a completion. Token counts are the request's usage, carried on the first choice only, so a
    sum over replies is the request's total."""

    text: str
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    provider: str


class ChatClient:
    """POSTs ``{base_url}/chat/completions``. Retries a 429, a 5xx, a timeout or a dropped connection with
    exponential backoff and jitter; raises ``ServiceError`` once ``max_retries`` retries fail, and at once on any
    other 4xx. The API key is read from ``os.environ[api_key_env]`` and never appears in an error."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key_env: str | None = None,
        extra_body: dict[str, Any] | None = None,
        timeout: float = 120,
        max_retries: int = 4,
    ):
        if not base_url or not model:
            raise ValueError("ChatClient needs a base_url and a model; pass both for a local server.")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.extra_body = dict(extra_body or {})
        self.timeout = timeout
        self.max_retries = max_retries
        self._api_key = ""
        if api_key_env:
            self._api_key = os.environ.get(api_key_env, "")
            if not self._api_key:
                raise ValueError(f"{api_key_env} is not set: export it (or load .env) before calling {self.base_url}.")

    def complete(
        self,
        messages: list[dict],
        *,
        max_tokens: int,
        temperature: float,
        n: int = 1,
        seed: int | None = None,
    ) -> list[Reply]:
        """Return ``n`` replies for ``messages``; raises ``ServiceError`` when the service fails or returns fewer."""
        body = {
            **self.extra_body,
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "n": n,
        }
        if seed is not None:
            body["seed"] = seed
        payload = self._post(json.dumps(body).encode())
        choices = payload.get("choices") or []
        if len(choices) < n:
            raise ServiceError(f"{self.model} at {self.base_url} returned {len(choices)} choices for n={n}.")
        usage = payload.get("usage") or {}
        provider = payload.get("provider") or urllib.parse.urlparse(self.base_url).hostname or ""
        return [
            Reply(
                text=(choice.get("message") or {}).get("content") or "",
                finish_reason=choice.get("finish_reason") or "",
                prompt_tokens=int(usage.get("prompt_tokens") or 0) if i == 0 else 0,
                completion_tokens=int(usage.get("completion_tokens") or 0) if i == 0 else 0,
                provider=provider,
            )
            for i, choice in enumerate(choices[:n])
        ]

    def _redact(self, text: str) -> str:
        return text.replace(self._api_key, "***") if self._api_key else text

    def _post(self, data: bytes) -> dict:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        url = f"{self.base_url}/chat/completions"
        last = ""
        for attempt in range(self.max_retries + 1):
            if attempt:
                time.sleep(min(MAX_BACKOFF_SECONDS, 2.0**attempt) * (0.5 + random.random()))
            request = urllib.request.Request(url, data=data, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    payload = json.loads(response.read().decode())
            except urllib.error.HTTPError as err:
                body = self._redact(err.read().decode(errors="replace"))[:300]
                if err.code not in RETRYABLE_STATUS:
                    raise ServiceError(f"{url} refused the request with HTTP {err.code}: {body}") from None
                last = f"HTTP {err.code}: {body}"
                continue
            # OSError covers every socket failure (a dropped route, a reset, a timeout); HTTPException a cut-off body.
            except (OSError, http.client.HTTPException, json.JSONDecodeError) as err:
                last = self._redact(f"{type(err).__name__}: {err}")[:300]
                continue
            # A router can answer 200 with the upstream's error in the body.
            error = payload.get("error")
            if error:
                code = error.get("code") if isinstance(error, dict) else None
                last = self._redact(f"error in body: {json.dumps(error)}")[:300]
                if isinstance(code, int) and code not in RETRYABLE_STATUS and 400 <= code < 500:
                    raise ServiceError(f"{url} refused the request: {last}")
                continue
            return payload
        raise ServiceError(f"{url} failed after {self.max_retries} retries; last error: {last}")
