import pytest
from app.llm import (
    LLMProvider,
    LLMRouter,
    LLMOutput,
    RateLimitedError,
    LLMTimeoutError,
    LLMUpstreamError,
)


class StubProvider:
    def __init__(self, name: str, result: LLMOutput | Exception):
        self.name = name
        self._result = result
        self.calls = 0

    def generate(self, message: str, history: list[dict], pending_items: list[dict], rag_context: list[str]) -> LLMOutput:
        self.calls += 1
        if isinstance(self._result, Exception):
            raise self._result
        return self._result


def test_llm_router_uses_primary_when_healthy():
    expected = LLMOutput(
        reply="Halo! Ada yang bisa dibantu?",
        intent="greeting",
        model="gemini-2.5-flash",
    )
    primary = StubProvider("gemini", expected)
    fallback = StubProvider("groq", expected)
    router = LLMRouter(primary=primary, fallback=fallback)

    res = router.generate("halo", [], [], [])
    assert res.model == "gemini-2.5-flash"
    assert primary.calls == 1
    assert fallback.calls == 0


def test_llm_router_falls_back_to_groq_on_rate_limit():
    fallback_out = LLMOutput(
        reply="Siap, saya catat.",
        intent="order",
        model="llama-3.3-70b-versatile",
    )
    primary = StubProvider("gemini", RateLimitedError("429 from Gemini"))
    fallback = StubProvider("groq", fallback_out)
    router = LLMRouter(primary=primary, fallback=fallback)

    res = router.generate("mau kirim baju", [], [], [])
    assert res.model == "llama-3.3-70b-versatile"
    assert primary.calls == 1
    assert fallback.calls == 1


def test_llm_router_raises_when_both_providers_fail():
    primary = StubProvider("gemini", RateLimitedError("429"))
    fallback = StubProvider("groq", LLMTimeoutError("timeout"))
    router = LLMRouter(primary=primary, fallback=fallback)

    with pytest.raises((RateLimitedError, LLMTimeoutError, LLMUpstreamError)):
        router.generate("halo", [], [], [])
