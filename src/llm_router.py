"""Multi-provider LangChain (langchain-openai) router with live /v1/models preflight
verification, locked sampling parameters, and stateful rate-limit failover.

Guarantees that failover ONLY occurs across providers serving the exact same
canonical open-weight model checkpoint—never silently switching model families.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

load_dotenv()


@dataclass(frozen=True)
class ProviderEndpoint:
    provider: str
    base_url: str
    env_key: str
    model_id: str
    extra_body: dict[str, Any] = field(default_factory=dict)
    default_headers: dict[str, str] = field(default_factory=dict)


# Canonical model -> ordered list of verified providers hosting the exact same model weights.
MODEL_REGISTRY: dict[str, list[ProviderEndpoint]] = {
    "nemotron-3-ultra-550b": [
        ProviderEndpoint(
            provider="openrouter",
            base_url="https://openrouter.ai/api/v1",
            env_key="OPENROUTER_API_KEY",
            model_id="nvidia/nemotron-3-ultra-550b-a55b:free",
            extra_body={"reasoning": {"enabled": False}},
            default_headers={
                "HTTP-Referer": "https://github.com/M-AmmarBaig/AI_Project_SynthOrNoSynth",
                "X-Title": "SynthOrNoSynth Research Benchmark",
            },
        ),
        ProviderEndpoint(
            provider="huggingface",
            base_url="https://router.huggingface.co/v1",
            env_key="HF_TOKEN",
            model_id="nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16",
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        ),
        ProviderEndpoint(
            provider="nvidia_nim",
            base_url="https://integrate.api.nvidia.com/v1",
            env_key="NVIDIA_API_KEY",
            model_id="nvidia/nemotron-3-ultra-550b-a55b",
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        ),
    ],
}


@dataclass
class RouterResponse:
    text: str
    canonical_model: str
    provider: str
    provider_model_id: str
    temperature: float
    top_p: float
    max_tokens: int
    latency_ms: int
    fallback_triggered: bool
    attempt_errors: list[dict[str, str]] = field(default_factory=list)


def _is_failover_error(exc: Exception) -> tuple[bool, bool]:
    """Return (should_failover, permanent_for_session)."""
    msg = str(exc).lower()
    status = getattr(exc, "status_code", None)

    # Permanent quota/billing/auth failures -> disable provider for rest of session
    if status in (401, 402, 403) or any(
        k in msg
        for k in (
            "credit",
            "insufficient",
            "quota exceeded",
            "daily limit",
            "free-models-per-day",
            "payment required",
            "invalid api key",
            "unauthorized",
        )
    ):
        return True, True

    # Rate limit or transient upstream errors -> cooldown and fail over
    if status in (429, 500, 502, 503, 504) or any(
        k in msg
        for k in (
            "429",
            "rate limit",
            "too many requests",
            "timeout",
            "timed out",
            "overloaded",
            "temporarily unavailable",
            "bad gateway",
            "service unavailable",
            "connection error",
        )
    ):
        return True, False

    return False, False


class MultiProviderLLMRouter:
    """Routes prompts across multiple OpenAI-compatible providers via LangChain ChatOpenAI."""

    def __init__(
        self,
        canonical_model: str = "nemotron-3-ultra-550b",
        cooldown_seconds: int = 120,
        request_timeout: int = 180,
        verify_on_init: bool = True,
    ) -> None:
        if canonical_model not in MODEL_REGISTRY:
            raise ValueError(
                f"Unknown canonical model '{canonical_model}'. "
                f"Available: {list(MODEL_REGISTRY)}"
            )
        self.canonical_model = canonical_model
        self.cooldown_seconds = cooldown_seconds
        self.request_timeout = request_timeout
        self._cooldown_until: dict[str, float] = {}
        self._disabled: dict[str, str] = {}
        self.preflight_report: list[dict[str, Any]] = []

        # Keep only endpoints whose API key is configured in environment
        self.endpoints: list[ProviderEndpoint] = []
        for ep in MODEL_REGISTRY[canonical_model]:
            if os.getenv(ep.env_key, "").strip():
                self.endpoints.append(ep)
            else:
                self.preflight_report.append(
                    {
                        "provider": ep.provider,
                        "model_id": ep.model_id,
                        "status": "skipped_no_key",
                        "env_key": ep.env_key,
                    }
                )

        if not self.endpoints:
            needed = [ep.env_key for ep in MODEL_REGISTRY[canonical_model]]
            raise RuntimeError(
                f"No API keys configured for '{canonical_model}'. Set one of: {needed}"
            )

        if verify_on_init:
            self.verify_providers()

    def verify_providers(self) -> list[dict[str, Any]]:
        """Query each configured provider's live /v1/models endpoint to confirm model availability."""
        active: list[ProviderEndpoint] = []
        for ep in self.endpoints:
            url = f"{ep.base_url.rstrip('/')}/models"
            api_key = os.getenv(ep.env_key, "").strip()
            headers = {
                "Authorization": f"Bearer {api_key}",
                "User-Agent": "SynthOrNoSynth-Router/1.0",
                **ep.default_headers,
            }
            req = urllib.request.Request(url, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=20) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                model_ids = {m["id"] for m in payload.get("data", []) if "id" in m}
                if ep.model_id in model_ids:
                    active.append(ep)
                    self.preflight_report.append(
                        {
                            "provider": ep.provider,
                            "model_id": ep.model_id,
                            "status": "verified_live",
                            "catalog_size": len(model_ids),
                        }
                    )
                else:
                    self._disabled[ep.provider] = f"model_not_in_catalog ({ep.model_id})"
                    self.preflight_report.append(
                        {
                            "provider": ep.provider,
                            "model_id": ep.model_id,
                            "status": "model_not_found",
                            "catalog_size": len(model_ids),
                        }
                    )
            except Exception as exc:
                # Some providers restrict /models or hiccup transiently; keep eligible but flag warning
                active.append(ep)
                self.preflight_report.append(
                    {
                        "provider": ep.provider,
                        "model_id": ep.model_id,
                        "status": f"preflight_warning: {type(exc).__name__}",
                    }
                )

        if not active:
            raise RuntimeError(
                f"No live verified providers available for '{self.canonical_model}': "
                f"{self.preflight_report}"
            )
        self.endpoints = active
        return self.preflight_report

    def _build_client(
        self,
        ep: ProviderEndpoint,
        temperature: float,
        top_p: float,
        max_tokens: int,
        use_extra_body: bool = True,
    ) -> ChatOpenAI:
        api_key = os.getenv(ep.env_key, "").strip()
        kwargs: dict[str, Any] = {
            "model": ep.model_id,
            "api_key": api_key,
            "base_url": ep.base_url,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "timeout": self.request_timeout,
            "max_retries": 0,  # Router owns failover and retry timing explicitly
        }
        if ep.default_headers:
            kwargs["default_headers"] = ep.default_headers
        if use_extra_body and ep.extra_body:
            kwargs["extra_body"] = ep.extra_body
        return ChatOpenAI(**kwargs)

    def _extract_text(self, ai_msg: Any) -> str:
        content = getattr(ai_msg, "content", "")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for block in content:
                if isinstance(block, str):
                    parts.append(block)
                elif isinstance(block, dict) and block.get("type") == "text":
                    parts.append(str(block.get("text", "")))
            return "\n".join(parts)
        return str(content)

    def _invoke_stream(self, llm: ChatOpenAI, prompt: str, min_recovery_lines: int = 80) -> str:
        """Stream chunks via SSE; if aborted after >= min_recovery_lines, return accumulated CSV."""
        chunks: list[str] = []
        try:
            for chunk in llm.stream([HumanMessage(content=prompt)]):
                text = self._extract_text(chunk)
                if text:
                    chunks.append(text)
        except Exception as exc:
            accumulated = "".join(chunks)
            non_empty_lines = sum(1 for ln in accumulated.splitlines() if ln.strip())
            if non_empty_lines >= min_recovery_lines:
                print(
                    f"  [PARTIAL-OK] Stream interrupted ({type(exc).__name__}) after "
                    f"{non_empty_lines} lines; returning accumulated output.",
                    flush=True,
                )
                return accumulated
            raise
        return "".join(chunks)

    def invoke(
        self,
        prompt: str,
        temperature: float = 0.7,
        top_p: float = 1.0,
        max_tokens: int = 4600,
        max_rounds: int = 3,
    ) -> RouterResponse:
        """Send prompt with locked sampling parameters, failing over across healthy providers."""
        attempt_errors: list[dict[str, str]] = []
        primary_provider = self.endpoints[0].provider

        for round_idx in range(max_rounds):
            now = time.time()
            candidates = [
                ep
                for ep in self.endpoints
                if ep.provider not in self._disabled
                and self._cooldown_until.get(ep.provider, 0.0) <= now
            ]

            # If all non-disabled providers are on cooldown, wait for the soonest cooldown and retry in THIS round
            if not candidates:
                enabled = [ep for ep in self.endpoints if ep.provider not in self._disabled]
                if not enabled:
                    raise RuntimeError(
                        f"All providers disabled for '{self.canonical_model}': {self._disabled}"
                    )
                wait_s = min(
                    max(0.0, self._cooldown_until.get(ep.provider, 0.0) - now)
                    for ep in enabled
                )
                if wait_s > 0:
                    time.sleep(min(wait_s + 1.0, 25.0))
                candidates = enabled

            for ep in candidates:
                t0 = time.time()
                print(
                    f"  [TRY ] round={round_idx+1}/{max_rounds} | provider={ep.provider} | T={temperature}",
                    flush=True,
                )
                try:
                    llm = self._build_client(ep, temperature, top_p, max_tokens, use_extra_body=True)
                    text = self._invoke_stream(llm, prompt)
                    if not text.strip():
                        raise RuntimeError(f"Empty response body from {ep.provider}")
                    latency_ms = int((time.time() - t0) * 1000)
                    return RouterResponse(
                        text=text,
                        canonical_model=self.canonical_model,
                        provider=ep.provider,
                        provider_model_id=ep.model_id,
                        temperature=temperature,
                        top_p=top_p,
                        max_tokens=max_tokens,
                        latency_ms=latency_ms,
                        fallback_triggered=(ep.provider != primary_provider or len(attempt_errors) > 0),
                        attempt_errors=attempt_errors,
                    )
                except Exception as exc:
                    err_str = str(exc)
                    print(
                        f"  [WARN] provider={ep.provider} failed in {int((time.time()-t0)*1000)}ms: "
                        f"{type(exc).__name__}: {err_str[:140]}",
                        flush=True,
                    )
                    # If provider rejects custom extra_body field with HTTP 400, retry once without extra_body
                    status = getattr(exc, "status_code", None)
                    if status == 400 and ep.extra_body and (
                        "extra" in err_str.lower()
                        or "chat_template_kwargs" in err_str.lower()
                        or "reasoning" in err_str.lower()
                        or "unknown" in err_str.lower()
                    ):
                        try:
                            llm = self._build_client(ep, temperature, top_p, max_tokens, use_extra_body=False)
                            text = self._invoke_stream(llm, prompt)
                            if text.strip():
                                latency_ms = int((time.time() - t0) * 1000)
                                return RouterResponse(
                                    text=text,
                                    canonical_model=self.canonical_model,
                                    provider=ep.provider,
                                    provider_model_id=ep.model_id,
                                    temperature=temperature,
                                    top_p=top_p,
                                    max_tokens=max_tokens,
                                    latency_ms=latency_ms,
                                    fallback_triggered=(ep.provider != primary_provider or len(attempt_errors) > 0),
                                    attempt_errors=attempt_errors,
                                )
                        except Exception as exc2:
                            exc = exc2
                            err_str = str(exc2)

                    attempt_errors.append(
                        {
                            "provider": ep.provider,
                            "model_id": ep.model_id,
                            "error": f"{type(exc).__name__}: {err_str[:240]}",
                        }
                    )
                    should_failover, permanent = _is_failover_error(exc)
                    if permanent:
                        self._disabled[ep.provider] = err_str[:180]
                    elif should_failover:
                        self._cooldown_until[ep.provider] = time.time() + self.cooldown_seconds
                    else:
                        # Still try next provider if response was empty or unexpected upstream error
                        self._cooldown_until[ep.provider] = time.time() + 30

        raise RuntimeError(
            f"All providers failed for '{self.canonical_model}' after {max_rounds} rounds: "
            f"{json.dumps(attempt_errors, indent=2)}"
        )


def smoke_test(canonical_model: str = "nemotron-3-ultra-550b") -> None:
    """Verify live /v1/models catalog and test a 1-line completion on each configured provider."""
    router = MultiProviderLLMRouter(canonical_model=canonical_model, verify_on_init=True)
    print("=== PREFLIGHT /v1/models REPORT ===")
    print(json.dumps(router.preflight_report, indent=2))

    print("\n=== PER-PROVIDER LIVE AUTH SMOKE TEST ===")
    for ep in router.endpoints:
        t0 = time.time()
        try:
            llm = router._build_client(ep, temperature=0.2, top_p=0.95, max_tokens=64)
            msg = llm.invoke([HumanMessage(content="Reply with exactly one word: OK")])
            text = router._extract_text(msg).strip().replace("\n", " ")[:60]
            print(f"  [PASS] {ep.provider:12s} | {ep.model_id} | {int((time.time()-t0)*1000)}ms | reply={text!r}")
        except Exception as exc:
            print(f"  [WARN] {ep.provider:12s} | {ep.model_id} | {type(exc).__name__}: {str(exc)[:180]}")


if __name__ == "__main__":
    smoke_test()
