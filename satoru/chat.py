"""An OpenAI-compatible chat client on urllib, the endpoint presets the package uses, and an order-preserving
thread pool for concurrent calls."""

import argparse
import http.client
import json
import os
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from satoru.model import ServiceError

RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524, 529})
MAX_BACKOFF_SECONDS = 60.0


@dataclass(frozen=True)
class Reply:
    """One choice of a completion. Token counts are the request's usage, carried on the first choice only, so a
    sum over replies is the request's total."""

    text: str
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    provider: str


@dataclass(frozen=True)
class Endpoint:
    """A preset: where a role's model is served and the request fields it needs. ``pins_provider`` marks a router
    whose provider must be named per run, so a score never silently mixes providers."""

    base_url: str
    model: str
    api_key_env: str | None
    extra_body: dict[str, Any] = field(default_factory=dict)
    pins_provider: bool = False


ENDPOINTS: dict[str, Endpoint] = {
    "nebius": Endpoint(
        base_url="https://api.tokenfactory.nebius.com/v1",
        model="deepseek-ai/DeepSeek-V4.1-Flash-1017",
        api_key_env="NEBIUS_API_KEY",
        extra_body={"reasoning_effort": "none"},
    ),
    "openrouter": Endpoint(
        base_url="https://openrouter.ai/api/v1",
        model="qwen/qwen4-35b-a3b",
        api_key_env="OPENROUTER_API_KEY",
        extra_body={
            "reasoning": {"effort": "none"},
            "provider": {"quantizations": ["fp8"], "allow_fallbacks": False},
        },
        pins_provider=True,
    ),
    "vllm": Endpoint(
        base_url="",
        model="",
        api_key_env=None,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    ),
    "plain": Endpoint(base_url="", model="", api_key_env=None),
}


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


def build_client(
    preset: str,
    *,
    base_url: str | None = None,
    model: str | None = None,
    api_key_env: str | None = None,
    provider: str | None = None,
    timeout: float = 120,
    max_retries: int = 6,
) -> ChatClient:
    """A client for an ``ENDPOINTS`` preset; ``base_url``, ``model`` and ``api_key_env`` override the preset's.
    Raises ``ValueError`` when a preset that pins its provider gets none, or one that does not gets one."""
    endpoint = ENDPOINTS[preset]
    extra_body = dict(endpoint.extra_body)
    if endpoint.pins_provider != bool(provider):
        raise ValueError(
            f"preset {preset!r} {'needs' if endpoint.pins_provider else 'takes no'} provider to pin; got {provider!r}."
        )
    if provider:
        extra_body["provider"] = {**extra_body["provider"], "order": [provider]}
    return ChatClient(
        base_url or endpoint.base_url,
        model or endpoint.model,
        api_key_env=api_key_env if api_key_env is not None else endpoint.api_key_env,
        extra_body=extra_body,
        timeout=timeout,
        max_retries=max_retries,
    )


def map_ordered[T, R](fn: Callable[[T], R], items: Iterable[T], *, concurrency: int) -> Iterator[R]:
    """Yield ``fn(item)`` for every item in input order, running up to ``concurrency`` calls at once. An exception
    from ``fn`` is raised when its result is reached."""
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        yield from pool.map(fn, items)


def map_complete(
    client: ChatClient,
    message_lists: list[list[dict]],
    *,
    concurrency: int,
    max_tokens: int,
    temperature: float,
    n: int = 1,
    seed: int | None = None,
) -> list[list[Reply] | ServiceError]:
    """``client.complete`` over every message list, in input order; a failed call yields its ``ServiceError``
    in its place, so one failure does not lose the rest."""

    def complete_one(messages: list[dict]) -> list[Reply] | ServiceError:
        try:
            return client.complete(messages, max_tokens=max_tokens, temperature=temperature, n=n, seed=seed)
        except ServiceError as err:
            return err

    return list(map_ordered(complete_one, message_lists, concurrency=concurrency))


def add_endpoint_args(parser: argparse.ArgumentParser, role: str, *, default_preset: str, url_preset: str) -> None:
    """Add ``--<role>-preset``, ``-url``, ``-model``, ``-key-env`` and ``-provider`` flags to ``parser``. With no
    preset named, a role uses ``url_preset`` when ``--<role>-url`` is given and ``default_preset`` otherwise."""
    group = parser.add_argument_group(f"{role} endpoint")
    group.add_argument(f"--{role}-preset", choices=sorted(ENDPOINTS))
    parser.set_defaults(**{f"_{role}_presets": (default_preset, url_preset)})
    group.add_argument(f"--{role}-url", help="base URL of an OpenAI-compatible server; overrides the preset's")
    group.add_argument(f"--{role}-model", help="model id; overrides the preset's")
    group.add_argument(f"--{role}-key-env", help="environment variable that holds the API key")
    group.add_argument(f"--{role}-provider", help="the one provider to pin on a router preset (openrouter)")


def build_role_client(args: argparse.Namespace, role: str) -> ChatClient:
    """The client the ``add_endpoint_args`` flags of ``role`` describe."""
    values = vars(args)
    default_preset, url_preset = values[f"_{role}_presets"]
    preset = values[f"{role}_preset"] or (url_preset if values[f"{role}_url"] else default_preset)
    return build_client(
        preset,
        base_url=values[f"{role}_url"],
        model=values[f"{role}_model"],
        api_key_env=values[f"{role}_key_env"],
        provider=values[f"{role}_provider"],
    )
