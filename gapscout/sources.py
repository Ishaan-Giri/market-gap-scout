"""Where evidence comes from: web search, vendor sites, Hacker News, App Store."""
import html
import re
import threading
import time
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

import httpx

from .models import Competitor, Document, stable_id

USER_AGENT = "gapscout/0.1 (research tool)"
MAX_CHARS = 20_000
# Backends that return direct links; some others give relative redirect URLs.
SEARCH_BACKENDS = "google,yahoo,yandex,duckduckgo"
# Comparison pages are marketing by rivals, not feedback from users.
LISTICLE = re.compile(r"alternative|competitor|[-/]vs[-./]|[-/]best-|/top-")
ROUND_QUERIES = {
    1: ['"{name}" review problems', '{name} complaints reddit'],
    2: ['why I stopped using {name}', '{name} frustrating limitations'],
}


# Words too common to tell one market from another.
GENERIC_WORDS = {"ai", "and", "for", "the", "with", "best", "top", "tool", "tools", "software",
                 "app", "apps", "platform", "platforms", "service", "services", "market"}


def market_terms(market: str) -> list[str]:
    return list(dict.fromkeys(w for w in re.findall(r"[a-z0-9]+", market.lower())
                              if len(w) > 2 and w not in GENERIC_WORDS))


def on_topic(market: str, text: str, window: int = 8) -> bool:
    """Do two of the market's words appear close together? Weeds out namesakes of a product."""
    stems = list(dict.fromkeys(t.removesuffix("s") for t in market_terms(market)))
    hits = [(i, stem) for i, word in enumerate(re.findall(r"[a-z0-9]+", text.lower()))
            for stem in stems if word.startswith(stem)]
    need = min(2, len(stems))
    return need == 0 or any(
        len({stem for j, stem in hits[n:n + 20] if j - i <= window}) >= need
        for n, (i, _) in enumerate(hits))


def domain(url: str) -> str:
    host = urlparse(url if "//" in url else f"//{url}").netloc.lower()
    return host.removeprefix("www.")


def strip_html(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text.replace("<p>", "\n"))
    return " ".join(html.unescape(text).split())


def mentions(name: str, text: str) -> bool:
    return re.search(rf"(?<![a-z0-9]){re.escape(name.lower())}(?![a-z0-9])", text.lower()) is not None


class Fetcher:
    """Polite HTTP: obeys robots.txt and waits between hits on the same host."""

    def __init__(self, delay: float = 1.0, client: httpx.Client | None = None):
        self.client = client or httpx.Client(timeout=15, follow_redirects=True,
                                             headers={"User-Agent": USER_AGENT})
        self.delay = delay
        self._robots: dict[str, RobotFileParser] = {}
        self._last: dict[str, float] = {}
        self._lock = threading.Lock()

    def _wait(self, host: str):
        with self._lock:
            now = time.monotonic()
            slot = max(now, self._last.get(host, 0.0) + self.delay)
            self._last[host] = slot
        time.sleep(max(0.0, slot - now))

    def allowed(self, url: str) -> bool:
        parts = urlparse(url)
        base = f"{parts.scheme}://{parts.netloc}"
        parser = self._robots.get(base)
        if parser is None:
            parser = RobotFileParser()
            try:
                response = self.client.get(base + "/robots.txt")
                if response.status_code in (401, 403) or response.status_code >= 500:
                    parser.disallow_all = True
                elif response.status_code >= 400:
                    parser.allow_all = True
                else:
                    parser.parse(response.text.splitlines())
            except httpx.HTTPError:
                parser.disallow_all = True
            self._robots[base] = parser
        return parser.can_fetch(USER_AGENT, url)

    def page(self, url: str) -> str:
        """Readable text of a page, or "" if it is blocked or cannot be read."""
        import trafilatura

        if urlparse(url).scheme not in ("http", "https") or not self.allowed(url):
            return ""
        self._wait(domain(url))
        try:
            response = self.client.get(url)
            response.raise_for_status()
        except httpx.HTTPError:
            return ""
        if "html" not in response.headers.get("content-type", ""):
            return ""
        return (trafilatura.extract(response.text, url=url, include_comments=True) or "")[:MAX_CHARS]

    def json(self, url: str, params: dict | None = None) -> dict:
        """GET from a public JSON API."""
        self._wait(domain(url))
        try:
            response = self.client.get(url, params=params)
            response.raise_for_status()
            return response.json()
        except (httpx.HTTPError, ValueError):
            return {}


class Sources:
    def __init__(self, fetcher: Fetcher | None = None, searcher=None):
        self.fetcher = fetcher or Fetcher()
        self._searcher = searcher

    def search(self, query: str, limit: int = 8) -> list[dict]:
        try:
            if self._searcher is None:
                from ddgs import DDGS
                raw = DDGS().text(query, max_results=limit, backend=SEARCH_BACKENDS)
            else:
                raw = self._searcher(query, limit)
        except Exception as exc:
            # A failed search only means less evidence; the run carries on.
            print(f"  search failed for {query!r}: {type(exc).__name__}")
            return []
        return [{"url": r.get("href", ""), "title": r.get("title", ""), "snippet": r.get("body", "")}
                for r in raw if r.get("href", "").startswith("http")]

    def _doc(self, competitor: str, source: str, url: str, title: str, text: str) -> Document:
        return Document(id=stable_id(competitor, url), competitor=competitor, source=source,
                        url=url, title=title, text=text)

    def site_pages(self, c: Competitor) -> list[Document]:
        if not c.website:
            return []
        home = c.website if "//" in c.website else f"https://{c.website}"
        urls = [home, urljoin(home + "/", "/pricing"), urljoin(home + "/", "/features")]
        docs = []
        for url in urls:
            text = self.fetcher.page(url)
            if text:
                docs.append(self._doc(c.name, "site", url, "", text))
        return docs

    def hacker_news(self, c: Competitor, limit: int, round_no: int = 1) -> list[Document]:
        data = self.fetcher.json("https://hn.algolia.com/api/v1/search",
                                 {"query": c.name, "tags": "comment",
                                  "hitsPerPage": limit, "page": round_no - 1})
        docs = []
        for hit in data.get("hits", []):
            text = strip_html(hit.get("comment_text") or "")
            if len(text.split()) >= 15 and mentions(c.name, text):
                url = f"https://news.ycombinator.com/item?id={hit['objectID']}"
                docs.append(self._doc(c.name, "hn", url, hit.get("story_title") or "", text))
        return docs

    def app_store(self, c: Competitor) -> list[Document]:
        """Reviews, only for an app whose seller site is the competitor's own domain."""
        if not c.website:
            return []
        found = self.fetcher.json("https://itunes.apple.com/search",
                                  {"term": c.name, "entity": "software", "limit": 5, "country": "us"})
        app = next((a for a in found.get("results", [])
                    if a.get("sellerUrl") and domain(a["sellerUrl"]) == domain(c.website)), None)
        if app is None:
            return []
        feed = self.fetcher.json("https://itunes.apple.com/us/rss/customerreviews/"
                                 f"id={app['trackId']}/sortBy=mostRecent/json")
        docs = []
        entries = feed.get("feed", {}).get("entry", [])
        # Apple sends a lone review as an object, not a list of one.
        for entry in [entries] if isinstance(entries, dict) else entries:
            rating = entry.get("im:rating", {}).get("label")
            if rating and int(rating) <= 3:
                url = f"{app['trackViewUrl']}#review-{entry['id']['label']}"
                title = entry.get("title", {}).get("label", "")
                docs.append(self._doc(c.name, "appstore", url, title, entry["content"]["label"]))
        return docs

    def web_pages(self, c: Competitor, limit: int, round_no: int = 1,
                  vendor_domains: frozenset[str] = frozenset(),
                  market: str = "") -> list[Document]:
        """Third-party pages about the product, never a vendor's own site."""
        skip = set(vendor_domains) | ({domain(c.website)} if c.website else set())
        docs, seen = [], set()
        for template in ROUND_QUERIES[min(round_no, 2)]:
            query = " ".join([template.format(name=c.name), *market_terms(market)])
            for hit in self.search(query):
                url = hit["url"]
                if len(docs) >= limit:
                    return docs
                host = domain(url)
                vendor = any(host == d or host.endswith("." + d) for d in skip)
                if url in seen or vendor or LISTICLE.search(url.lower()):
                    continue
                seen.add(url)
                text = self.fetcher.page(url)
                if text and mentions(c.name, text) and on_topic(market, f"{hit['title']} {text}"):
                    docs.append(self._doc(c.name, "web", url, hit["title"], text))
        return docs
