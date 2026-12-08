from fastapi.testclient import TestClient
import httpx
import pytest
from app.config import Settings, get_settings
from app.llm import (
    CosmosProvider,
    GeminiProvider,
    GroqProvider,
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
from app.main import create_app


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
        _env_file=None,
        ninerouter_api_key="nr-key",
        ninerouter_base_url="http://localhost:20128/v1",
        ninerouter_model="gemini/gemini-2.5-flash",
        gemini_api_key="gem-key",
        groq_api_key="groq-key",
    )
    router = LLMRouter.from_settings(settings)
    assert isinstance(router.primary, NineRouterProvider)
    assert router.fallback is not None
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


def test_cosmos_provider_success_and_error_handling(monkeypatch):
    def fake_post(url, headers=None, json=None, timeout=None):
        assert url == "https://api.cosmosin.io/v1/chat/completions"
        assert headers["Authorization"] == "Bearer cos-secret"
        assert json["model"] == "deepseek-v4-flash"
        assert "FORMAT WAJIB" in json["messages"][1]["content"]
        assert "Balas hanya dalam format JSON valid" in json["messages"][0]["content"]
        return httpx.Response(
            200,
            json={
                "model": "deepseek-v4-flash",
                "choices": [
                    {
                        "message": {
                            "content": '{"reply":"Halo dari Cosmos!","intent":"faq","items":[],"escalate":false,"escalation_reason":null}'
                        }
                    }
                ],
            },
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    provider = CosmosProvider(api_key="cos-secret", model="deepseek-v4-flash", retry_delay=0.0)
    out = provider.generate("tanya ongkir", [], [], [])
    assert out.reply == "Halo dari Cosmos!"
    assert out.intent == "faq"
    assert out.model == "deepseek-v4-flash"

    monkeypatch.setattr(httpx, "post", lambda *a, **kw: httpx.Response(429, text="limit"))
    with pytest.raises(RateLimitedError):
        provider.generate("halo", [], [], [])

    def fake_timeout(*args, **kwargs):
        raise httpx.TimeoutException("timed out")

    monkeypatch.setattr(httpx, "post", fake_timeout)
    with pytest.raises(LLMTimeoutError):
        provider.generate("halo", [], [], [])


def test_settings_deepseek_model_alias():
    settings = Settings(_env_file=None, cosmos_api_key="cos-key", deepseek_model="deepseek-v4-flash-custom")
    assert settings.cosmos_model == "deepseek-v4-flash-custom"


def test_llm_router_from_settings_chain_skips_groq_and_hops_to_gemini():
    settings = Settings(
        _env_file=None,
        ninerouter_api_key="nr-key",
        cosmos_api_key="cos-key",
        cosmos_model="deepseek-v4-flash",
        gemini_api_key="gem-key",
        groq_api_key="",
    )
    router = LLMRouter.from_settings(settings)
    assert isinstance(router.primary, NineRouterProvider)
    assert [type(p) for p in router.fallbacks] == [CosmosProvider, GeminiProvider]
    assert all(not isinstance(p, GroqProvider) for p in [router.primary, *router.fallbacks])

    gemini_out = LLMOutput(reply="Halo dari Gemini fallback!", intent="faq", model="gemini-2.5-flash")
    multi_router = LLMRouter(
        primary=StubProvider("ninerouter", RateLimitedError("429")),
        fallback=StubProvider("cosmos", LLMTimeoutError("timeout")),
        extra_fallbacks=[StubProvider("gemini", gemini_out)],
    )
    res = multi_router.generate("tanya ongkir", [], [], [])
    assert res.model == "gemini-2.5-flash"
    assert multi_router.last_used_fallback is True


def test_health_reports_llm_ok_when_only_cosmos_configured():
    app = create_app(llm_router=LLMRouter(primary=StubProvider("cosmos", LLMOutput(reply="ok", intent="other"))))
    app.dependency_overrides[get_settings] = lambda: Settings(
        _env_file=None,
        internal_api_key="test-internal-key",
        cosmos_api_key="cos-key",
        ninerouter_api_key="",
        gemini_api_key="",
        groq_api_key="",
    )
    client = TestClient(app)
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["llm"] == "ok"


def test_gemini_provider_keeps_client_alive_across_call(monkeypatch):
    import sys
    import types as pytypes

    closed_flags = {"closed_on_call": None}

    class FakeModels:
        def __init__(self, owner):
            self._owner = owner

        def generate_content(self, **kwargs):
            closed_flags["closed_on_call"] = self._owner.closed
            return pytypes.SimpleNamespace(
                parsed=None,
                text='{"reply":"Halo dari Gemini!","intent":"faq","items":[],"escalate":false,"escalation_reason":null}',
            )

    class FakeClient:
        def __init__(self, api_key):
            self.closed = False
            self.models = FakeModels(self)

        def __del__(self):
            self.closed = True

    fake_types_mod = pytypes.SimpleNamespace(GenerateContentConfig=lambda **kw: kw)
    fake_genai_mod = pytypes.SimpleNamespace(Client=FakeClient, types=fake_types_mod)
    fake_google_pkg = pytypes.SimpleNamespace(genai=fake_genai_mod)
    monkeypatch.setitem(sys.modules, "google", fake_google_pkg)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai_mod)
    monkeypatch.setitem(sys.modules, "google.genai.types", fake_types_mod)

    provider = GeminiProvider(api_key="gem-secret", model="gemini-2.5-flash")
    out = provider.generate("Apakah boleh kirim keripik?", [], [], [])
    assert closed_flags["closed_on_call"] is False
    assert out.reply == "Halo dari Gemini!"
    assert out.intent == "faq"


def test_ninerouter_non_retriable_404_skips_retry_and_falls_back_fast(monkeypatch):
    calls = {"count": 0}

    def fake_404(*args, **kwargs):
        calls["count"] += 1
        return httpx.Response(404, json={"error": {"message": "No active credentials"}})

    monkeypatch.setattr(httpx, "post", fake_404)
    primary = NineRouterProvider(api_key="nr-secret", max_retries=2, retry_delay=10.0)
    fallback_out = LLMOutput(reply="Halo dari Cosmos!", intent="faq", model="deepseek-v4-flash")
    router = LLMRouter(primary=primary, fallback=StubProvider("cosmos", fallback_out))

    out = router.generate("tanya ongkir", [], [], [])
    assert calls["count"] == 1
    assert out.model == "deepseek-v4-flash"
    assert router.last_used_fallback is True
