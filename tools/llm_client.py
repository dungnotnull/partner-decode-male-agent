"""
Unified LLM client: Claude (primary) → OpenAI (fallback) → Ollama (offline).
Exponential backoff 1s/2s/4s. Streaming support. PRIVACY_MODE env var.
Cost tracking per call via MemoryManager.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from pathlib import Path
from typing import AsyncGenerator, List, Optional

logger = logging.getLogger(__name__)

COST_PER_1K = {
    "claude-opus-4-8":         {"input": 0.015,  "output": 0.075},
    "claude-sonnet-4-6":       {"input": 0.003,  "output": 0.015},
    "claude-haiku-4-5-20251001": {"input": 0.00025, "output": 0.00125},
    "gpt-4o":                  {"input": 0.005,  "output": 0.015},
    "gpt-4o-mini":             {"input": 0.00015,"output": 0.0006},
    "llama3":                  {"input": 0.0,    "output": 0.0},
    "mistral":                 {"input": 0.0,    "output": 0.0},
}

PRIVACY_MODE = os.getenv("PRIVACY_MODE", "0") == "1"


class UnifiedLLMClient:
    def __init__(self, memory_manager=None):
        self._memory = memory_manager
        self._providers = self._build_provider_chain()

    def _build_provider_chain(self) -> list:
        if PRIVACY_MODE:
            return ["ollama"]
        chain = []
        if os.getenv("ANTHROPIC_API_KEY"):
            chain.append("claude")
        if os.getenv("OPENAI_API_KEY"):
            chain.append("openai")
        chain.append("ollama")  # always last fallback
        return chain

    def complete(
        self,
        prompt: str,
        system: str = "",
        max_tokens: int = 400,
        temperature: float = 0.3,
    ) -> str:
        for provider in self._providers:
            try:
                result = self._call_with_retry(provider, prompt, system, max_tokens, temperature)
                if result:
                    self._log_cost(provider, prompt, result)
                    return result
            except Exception as exc:
                logger.debug("Provider %s failed: %s", provider, exc)
        return ""

    def complete_sync(self, prompt: str, system: str = "", max_tokens: int = 400) -> str:
        return self.complete(prompt, system, max_tokens)

    async def stream(
        self,
        prompt: str,
        system: str = "",
        max_tokens: int = 400,
    ) -> AsyncGenerator[str, None]:
        for provider in self._providers:
            try:
                async for chunk in self._stream_provider(provider, prompt, system, max_tokens):
                    yield chunk
                return
            except Exception as exc:
                logger.debug("Streaming provider %s failed: %s", provider, exc)

    # ------------------------------------------------------------------
    # Provider implementations
    # ------------------------------------------------------------------

    def _call_with_retry(
        self,
        provider: str,
        prompt: str,
        system: str,
        max_tokens: int,
        temperature: float,
    ) -> str:
        delays = [1, 2, 4]
        for attempt, delay in enumerate(delays + [None], 1):
            try:
                if provider == "claude":
                    return self._call_claude(prompt, system, max_tokens, temperature)
                elif provider == "openai":
                    return self._call_openai(prompt, system, max_tokens, temperature)
                elif provider == "ollama":
                    return self._call_ollama(prompt, system, max_tokens)
                else:
                    return ""
            except Exception as exc:
                if delay is None:
                    raise
                logger.debug("Attempt %d for %s failed: %s. Retrying in %ds", attempt, provider, exc, delay)
                time.sleep(delay)
        return ""

    def _call_claude(self, prompt: str, system: str, max_tokens: int, temperature: float) -> str:
        import anthropic
        client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
        model = os.getenv("CLAUDE_MODEL", "claude-opus-4-8")
        messages = [{"role": "user", "content": prompt}]
        kwargs = {"model": model, "max_tokens": max_tokens, "messages": messages}
        if system:
            kwargs["system"] = system
        response = client.messages.create(**kwargs)
        return response.content[0].text if response.content else ""

    def _call_openai(self, prompt: str, system: str, max_tokens: int, temperature: float) -> str:
        import openai
        client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        model = os.getenv("OPENAI_MODEL", "gpt-4o")
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return response.choices[0].message.content or ""

    def _call_ollama(self, prompt: str, system: str, max_tokens: int) -> str:
        import urllib.request, json
        base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        model = os.getenv("OLLAMA_MODEL", "llama3")
        payload = json.dumps({
            "model": model,
            "prompt": prompt,
            "system": system,
            "stream": False,
            "options": {"num_predict": max_tokens},
        }).encode()
        req = urllib.request.Request(
            f"{base}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read())
            return data.get("response", "")

    async def _stream_provider(
        self,
        provider: str,
        prompt: str,
        system: str,
        max_tokens: int,
    ) -> AsyncGenerator[str, None]:
        if provider == "claude":
            async for chunk in self._stream_claude(prompt, system, max_tokens):
                yield chunk
        elif provider == "openai":
            async for chunk in self._stream_openai(prompt, system, max_tokens):
                yield chunk
        elif provider == "ollama":
            async for chunk in self._stream_ollama(prompt, system, max_tokens):
                yield chunk

    async def _stream_claude(self, prompt, system, max_tokens):
        import anthropic
        client = anthropic.AsyncAnthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
        model = os.getenv("CLAUDE_MODEL", "claude-opus-4-8")
        messages = [{"role": "user", "content": prompt}]
        kwargs = {"model": model, "max_tokens": max_tokens, "messages": messages}
        if system:
            kwargs["system"] = system
        async with client.messages.stream(**kwargs) as stream:
            async for text in stream.text_stream:
                yield text

    async def _stream_openai(self, prompt, system, max_tokens):
        import openai
        client = openai.AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"])
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        async for chunk in await client.chat.completions.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4o"),
            messages=messages,
            max_tokens=max_tokens,
            stream=True,
        ):
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    async def _stream_ollama(self, prompt, system, max_tokens):
        import aiohttp, json
        base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        model = os.getenv("OLLAMA_MODEL", "llama3")
        payload = {"model": model, "prompt": prompt, "system": system, "stream": True,
                   "options": {"num_predict": max_tokens}}
        async with aiohttp.ClientSession() as session:
            async with session.post(f"{base}/api/generate", json=payload) as resp:
                async for line in resp.content:
                    if line.strip():
                        data = json.loads(line)
                        if "response" in data:
                            yield data["response"]

    def _log_cost(self, provider: str, prompt: str, response: str):
        if self._memory is None:
            return
        model = os.getenv("CLAUDE_MODEL", "claude-opus-4-8") if provider == "claude" else \
                os.getenv("OPENAI_MODEL", "gpt-4o") if provider == "openai" else "llama3"
        in_tok = len(prompt) // 4
        out_tok = len(response) // 4
        rates = COST_PER_1K.get(model, {"input": 0.0, "output": 0.0})
        cost = (in_tok * rates["input"] + out_tok * rates["output"]) / 1000.0
        try:
            self._memory.log_llm_cost(provider, model, "empathy_report", in_tok, out_tok, cost)
        except Exception:
            pass
