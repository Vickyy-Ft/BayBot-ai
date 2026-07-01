from __future__ import annotations

import html
import json
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass

from .rate_limiter import RateLimiter


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str


class WebResearchService:
    """Web search, page fetching, and Wikipedia lookups."""

    def __init__(self, *, rate_limiter: RateLimiter | None = None) -> None:
        self._limiter: RateLimiter = rate_limiter or RateLimiter()

    def search(self, query: str, *, max_results: int = 5) -> list[SearchResult]:
        """Search the web — tries duckduckgo-search library first, falls back to HTML scrape."""
        self._limiter.acquire("web_search")
        try:
            return self._search_ddgs(query, max_results=max_results)
        except Exception:
            pass
        try:
            return self._search_duckduckgo_html(query, max_results=max_results)
        except Exception:
            pass
        return []

    def _search_ddgs(self, query: str, *, max_results: int = 5) -> list[SearchResult]:
        """Use the duckduckgo-search package (pip install duckduckgo-search)."""
        from duckduckgo_search import DDGS  # type: ignore

        results = []
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=max_results):
                results.append(SearchResult(
                    title=r.get("title", ""),
                    url=r.get("href", r.get("link", "")),
                    snippet=r.get("body", r.get("snippet", "")),
                ))
        return results

    def _search_duckduckgo_html(self, query: str, *, max_results: int = 5) -> list[SearchResult]:
        """Fallback: scrape DuckDuckGo HTML search results."""
        url = "https://duckduckgo.com/html/?" + urllib.parse.urlencode({"q": query})
        req = urllib.request.Request(url, headers={"User-Agent": "Baybot/0.2"})
        with urllib.request.urlopen(req, timeout=15) as response:
            text = response.read().decode("utf-8", errors="replace")
        return self._parse_duckduckgo(text, max_results=max_results)

    # Keep the old name for backward compatibility.
    def search_duckduckgo(self, query: str, *, max_results: int = 5) -> list[SearchResult]:
        return self.search(query, max_results=max_results)

    def fetch_text(self, url: str, *, max_chars: int = 12000) -> str:
        """Fetch a URL and strip HTML to plain text."""
        try:
            return self._fetch_with_requests(url, max_chars=max_chars)
        except Exception:
            return self._fetch_with_urllib(url, max_chars=max_chars)

    def _fetch_with_requests(self, url: str, *, max_chars: int) -> str:
        import requests  # type: ignore

        resp = requests.get(url, timeout=20, headers={"User-Agent": "Baybot/0.2"})
        resp.raise_for_status()
        return self._html_to_text(resp.text, max_chars=max_chars)

    def _fetch_with_urllib(self, url: str, *, max_chars: int) -> str:
        req = urllib.request.Request(url, headers={"User-Agent": "Baybot/0.2"})
        with urllib.request.urlopen(req, timeout=20) as response:
            text = response.read().decode("utf-8", errors="replace")
        return self._html_to_text(text, max_chars=max_chars)

    def wikipedia_summary(self, topic: str, *, sentences: int = 5) -> str:
        """Fetch a summary from the Wikipedia REST API."""
        encoded = urllib.parse.quote(topic.replace(" ", "_"))
        api_url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{encoded}"
        req = urllib.request.Request(api_url, headers={"User-Agent": "Baybot/0.2"})
        try:
            with urllib.request.urlopen(req, timeout=10) as response:
                data = json.loads(response.read().decode("utf-8"))
            extract = data.get("extract", "")
            title = data.get("title", topic)
            page_url = data.get("content_urls", {}).get("desktop", {}).get("page", "")
            if not extract:
                return f"No Wikipedia article found for '{topic}'."
            # Trim to requested sentence count.
            parts = extract.split(". ")
            trimmed = ". ".join(parts[:sentences])
            if not trimmed.endswith("."):
                trimmed += "."
            result = f"**{title}** — {trimmed}"
            if page_url:
                result += f"\n{page_url}"
            return result
        except Exception as exc:
            raise RuntimeError(f"Wikipedia lookup failed for '{topic}': {exc}") from exc

    def _html_to_text(self, raw: str, *, max_chars: int) -> str:
        text = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", raw)
        text = re.sub(r"(?s)<[^>]+>", " ", text)
        text = html.unescape(text)
        text = re.sub(r"\s+", " ", text).strip()
        return text[:max_chars]

    def _parse_duckduckgo(self, text: str, *, max_results: int) -> list[SearchResult]:
        results: list[SearchResult] = []
        blocks = re.split(r'class="result(?:__body)?', text)
        for block in blocks:
            link = re.search(r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>', block)
            if not link:
                continue
            raw_url = html.unescape(link.group(1))
            parsed = urllib.parse.urlparse(raw_url)
            if "duckduckgo.com" in parsed.netloc:
                params = urllib.parse.parse_qs(parsed.query)
                raw_url = params.get("uddg", [raw_url])[0]
            title = re.sub(r"<[^>]+>", "", html.unescape(link.group(2))).strip()
            snippet_match = re.search(r'class="result__snippet"[^>]*>(.*?)</a>|</div>', block)
            snippet = ""
            if snippet_match:
                snippet = re.sub(r"<[^>]+>", "", html.unescape(snippet_match.group(1) or "")).strip()
            results.append(SearchResult(title=title, url=raw_url, snippet=snippet))
            if len(results) >= max_results:
                break
        return results
