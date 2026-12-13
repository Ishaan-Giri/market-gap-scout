from types import SimpleNamespace

import httpx
import pytest

from gapscout.llm import BudgetExceeded, GeminiLLM, LLMError
from gapscout.models import Competitor, SearchPlan
from gapscout.sources import Fetcher, Sources, mentions, on_topic


class APIError(Exception):
    def __init__(self, code):
        self.code = code


class Client:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.models = self

    def generate_content(self, **kwargs):
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(text=reply, usage_metadata=SimpleNamespace(
            prompt_token_count=10, candidates_token_count=5))


def make(tmp_path, client, max_calls=10):
    return GeminiLLM("m", tmp_path, max_calls, client=client, sleep=lambda s: None)


def test_retries_rate_limits_then_caches(tmp_path):
    llm = make(tmp_path, Client(APIError(429), '{"queries": ["a"]}'))
    assert llm.ask("q", SearchPlan).queries == ["a"]
    assert llm.ask("q", SearchPlan).queries == ["a"]
    assert llm.stats == {"calls": 2, "cache_hits": 1, "retries": 1,
                         "prompt_tokens": 10, "output_tokens": 5}


def test_invalid_json_is_asked_once_more(tmp_path):
    llm = make(tmp_path, Client("not json", '{"queries": []}'))
    assert llm.ask("q", SearchPlan).queries == []
    assert llm.stats["calls"] == 2


def test_budget_and_other_errors_stop(tmp_path):
    with pytest.raises(BudgetExceeded):
        make(tmp_path, Client(), max_calls=0).ask("q", SearchPlan)
    with pytest.raises(LLMError):
        make(tmp_path, Client(APIError(400))).ask("q", SearchPlan)
    with pytest.raises(KeyError):  # a programming error is not dressed up as a Gemini one
        make(tmp_path, Client(KeyError("x"))).ask("q", SearchPlan)


def test_network_errors_are_retried(tmp_path):
    llm = make(tmp_path, Client(httpx.ConnectError("down"), '{"queries": []}'))
    assert llm.ask("q", SearchPlan).queries == []
    assert llm.stats["retries"] == 1


def test_client_uses_the_api_version_that_serves_model_aliases(tmp_path, monkeypatch):
    from google import genai

    seen = {}
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setattr(genai, "Client", lambda **kwargs: seen.update(kwargs))
    GeminiLLM("m", tmp_path, 1)
    assert seen["http_options"] == {"api_version": "v1beta"}


def fetcher(handler):
    return Fetcher(delay=0, client=httpx.Client(transport=httpx.MockTransport(handler)))


def test_robots_rules_are_obeyed():
    def handler(request):
        if request.url.path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\nDisallow: /private")
        return httpx.Response(200, headers={"content-type": "text/html"},
                              text="<html><body><article><p>" + "Plenty of readable words here. " * 20
                                   + "</p></article></body></html>")

    f = fetcher(handler)
    assert f.page("https://x.test/private/a") == ""
    assert "readable words" in f.page("https://x.test/public")


def test_hacker_news_keeps_only_comments_that_name_the_product():
    long = " and it kept getting worse for our whole team over several long weeks of use"

    def handler(request):
        return httpx.Response(200, json={"hits": [
            {"objectID": "1", "comment_text": "<p>Alpha was noisy" + long},
            {"objectID": "2", "comment_text": "Alphabet was noisy" + long},
            {"objectID": "3", "comment_text": "Alpha bad"}]})

    docs = Sources(fetcher=fetcher(handler)).hacker_news(Competitor(name="Alpha"), 10)
    assert [d.url for d in docs] == ["https://news.ycombinator.com/item?id=1"]
    assert mentions("Alpha", "we use alpha.") and not mentions("Alpha", "alphabet soup")


def test_web_pages_skip_vendor_sites_listicles_and_relative_links():
    def handler(request):
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        return httpx.Response(200, headers={"content-type": "text/html"},
                              text="<html><body><article><p>" + "Alpha kept failing on our team. " * 20
                                   + "</p></article></body></html>")

    links = ["/go/v1/abc", "https://docs.alpha.dev/x", "https://rival.dev/blog/a",
             "https://blog.test/alpha-alternatives", "https://forum.test/alpha-broke"]
    sources = Sources(fetcher=fetcher(handler),
                      searcher=lambda q, limit: [{"href": u} for u in links])
    docs = sources.web_pages(Competitor(name="Alpha", website="alpha.dev"), 5,
                             vendor_domains=frozenset({"rival.dev"}))
    assert [d.url for d in docs] == ["https://forum.test/alpha-broke"]


def test_one_app_store_review_is_read():
    def handler(request):
        if request.url.path == "/search":
            return httpx.Response(200, json={"results": [
                {"sellerUrl": "https://alpha.dev", "trackId": 1, "trackViewUrl": "https://apps.test/a"}]})
        return httpx.Response(200, json={"feed": {"entry": {
            "im:rating": {"label": "1"}, "id": {"label": "9"}, "content": {"label": "It crashes."}}}})

    docs = Sources(fetcher=fetcher(handler)).app_store(Competitor(name="Alpha", website="alpha.dev"))
    assert [d.text for d in docs] == ["It crashes."]


def test_web_pages_about_a_namesake_are_dropped():
    market = "AI code review tools"
    assert on_topic(market, "Bito reviews the code in every pull request")
    assert not on_topic(market, "BITO is a bitcoin ETF. Read our review. " + "Fees matter. " * 10
                        + "See the tax code.")

    def handler(request):
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        text = ("Bito code review kept failing on our team. " if request.url.path == "/tool"
                else "Bito is an exchange traded fund holding bitcoin futures. ")
        return httpx.Response(200, headers={"content-type": "text/html"},
                              text="<html><body><article><p>" + text * 20 + "</p></article></body></html>")

    queries = []
    links = ["https://forum.test/etf", "https://forum.test/tool"]
    sources = Sources(fetcher=fetcher(handler),
                      searcher=lambda q, limit: queries.append(q) or [{"href": u} for u in links])
    docs = sources.web_pages(Competitor(name="Bito"), 5, market=market)
    assert [d.url for d in docs] == ["https://forum.test/tool"]
    assert all(q.endswith("code review") for q in queries)
