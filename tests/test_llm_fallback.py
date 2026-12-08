import httpx
import pytest
from app.config import Settings
from app.llm import (
    LLMProvider,
    LLMRouter,
    GeminiProvider,
    GroqProvider,
    LLMOutput,
    NineRouterProvider,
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
        model="gemini/gemini-2.5-flash",
    )
    primary = StubProvider("ninerouter", expected)
    fallback = StubProvider("groq", expected)
    router = LLMRouter(primary=primary, fallback=fallback)

    res = router.generate("halo", [], [], [])
    assert res.model == "gemini/gemini-2.5-flash"
    assert primary.calls == 1
    assert fallback.calls == 0


def test_llm_router_falls_back_on_rate_limit():
    fallback_out = LLMOutput(
        reply="Siap, saya catat.",
        intent="order",
        model="llama-3.3-70b-versatile",
    )
    primary = StubProvider("ninerouter", RateLimitedError("429 from 9router"))
    fallback = StubProvider("groq", fallback_out)
    router = LLMRouter(primary=primary, fallback=fallback)

    res = router.generate("mau kirim baju", [], [], [])
    assert res.model == "llama-3.3-70b-versatile"
    assert primary.calls == 1
    assert fallback.calls == 1


def test_llm_router_raises_when_both_providers_fail():
    primary = StubProvider("ninerouter", RateLimitedError("429"))
    fallback = StubProvider("groq", LLMTimeoutError("timeout"))
    router = LLMRouter(primary=primary, fallback=fallback)

    with pytest.raises((RateLimitedError, LLMTimeoutError, LLMUpstreamError)):
        router.generate("halo", [], [], [])


def test_ninerouter_provider_success(monkeypatch):
    def fake_post(url, headers=None, json=None, timeout=None):
        assert url == "http://localhost:20128/v1/chat/completions"
        assert headers["Authorization"] == "Bearer nr-secret"
        assert json["model"] == "gemini/gemini-2.5-flash"
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": '{"reply":"Halo!","intent":"greeting","items":[],"escalate":false,"escalation_reason":null}'
                        }
                    }
                ]
            },
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    provider = NineRouterProvider(api_key="nr-secret", base_url="http://localhost:20128/v1/")
    out = provider.generate("halo", [], [], [])
    assert out.reply == "Halo!"
    assert out.intent == "greeting"
    assert out.model == "gemini/gemini-2.5-flash"


def test_ninerouter_provider_handles_429_and_timeout(monkeypatch):
    def fake_429(*args, **kwargs):
        return httpx.Response(429, text="rate limited")

    monkeypatch.setattr(httpx, "post", fake_429)
    provider = NineRouterProvider(api_key="nr-secret", retry_delay=0.0)
    with pytest.raises(RateLimitedError):
        provider.generate("halo", [], [], [])

    def fake_timeout(*args, **kwargs):
        raise httpx.TimeoutException("timed out")

    monkeypatch.setattr(httpx, "post", fake_timeout)
    with pytest.raises(LLMTimeoutError):
        provider.generate("halo", [], [], [])


def test_ninerouter_provider_strips_markdown_fences_and_uses_response_model(monkeypatch):
    def fake_post(url, headers=None, json=None, timeout=None):
        return httpx.Response(
            200,
            json={
                "model": "gemini/gemini-2.5-flash-lite",
                "choices": [
                    {
                        "message": {
                            "content": '```json\n{"reply":"Halo!","intent":"greeting","items":[],"escalate":false,"escalation_reason":null}\n```'
                        }
                    }
                ],
            },
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    provider = NineRouterProvider(api_key="nr-secret", model="my-combo")
    out = provider.generate("halo", [], [], [])
    assert out.reply == "Halo!"
    assert out.model == "gemini/gemini-2.5-flash-lite"


def test_ninerouter_provider_parses_sse_event_stream(monkeypatch):
    sse_body = (
        'data: {"model":"gemini-4-hydrogen","choices":[{"delta":{"role":"assistant"}}]}\n\n'
        'data: {"model":"gemini-4-hydrogen","choices":[{"delta":{"content":"{\\"reply\\":\\"Halo!\\","}}]}\n\n'
        'data: {"model":"gemini-4-hydrogen","choices":[{"delta":{"content":"\\"intent\\":\\"greeting\\",\\"items\\":[],\\"escalate\\":false,\\"escalation_reason\\":null}"}}]}\n\n'
        "data: [DONE]\n\n"
    )

    def fake_post(url, headers=None, json=None, timeout=None):
        assert json["stream"] is False
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=sse_body)

    monkeypatch.setattr(httpx, "post", fake_post)
    provider = NineRouterProvider(api_key="nr-secret", model="ag/gemini-4-hydrogen-low")
    out = provider.generate("halo", [], [], [])
    assert out.reply == "Halo!"
    assert out.intent == "greeting"
    assert out.model == "gemini-4-hydrogen"


def test_llm_router_from_settings_selects_ninerouter_as_primary():
    settings = Settings(
        ninerouter_api_key="nr-key",
        ninerouter_base_url="http://localhost:20128/v1",
        ninerouter_model="gemini/gemini-2.5-flash",
        gemini_api_key="gem-key",
        groq_api_key="groq-key",
    )
    router = LLMRouter.from_settings(settings)
    assert isinstance(router.primary, NineRouterProvider)
    assert len(router.providers) == 3
    assert isinstance(router.providers[1], GeminiProvider)
    assert isinstance(router.providers[2], GroqProvider)


def test_llm_router_3_tier_chain_falls_back_to_third_provider():
    class FailProvider:
        def generate(self, message, history, pending_items, rag_context):
            raise LLMUpstreamError("down")

    class ThirdProvider:
        def generate(self, message, history, pending_items, rag_context):
            return LLMOutput(reply="Dari Groq", intent="faq", items=[], escalate=False, model="openai/gpt-oss-20b")

    router = LLMRouter(providers=[FailProvider(), FailProvider(), ThirdProvider()])
    out = router.generate("halo", [], [], [])
    assert out.reply == "Dari Groq"
    assert out.model == "openai/gpt-oss-20b"
