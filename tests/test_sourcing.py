from __future__ import annotations

from datetime import UTC, datetime, timedelta
from email.utils import format_datetime

import httpx

from scholar_studio.domain.models import Source
from scholar_studio.sourcing import clean_html, fetch_source
from scholar_studio.storage import InMemoryRepository


def test_clean_html_strips_tags_and_unescapes_entities() -> None:
    raw = "<p>Hello &amp; <b>DeepSeek</b><br/>Line 2</p>"
    assert clean_html(raw) == "Hello & DeepSeek\nLine 2"


async def test_fetch_source_filters_old_and_deduplicates_items() -> None:
    now = datetime.now(UTC)
    fresh_date = format_datetime(now - timedelta(days=1))
    stale_date = format_datetime(now - timedelta(days=40))

    rss_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>AI Feed</title>
  <item>
    <guid>item-fresh-1</guid>
    <title>DeepSeek V4.1 Release</title>
    <link>https://example.com/fresh</link>
    <pubDate>{fresh_date}</pubDate>
    <description>{"Detailed technical writeup about agent tool calling. " * 10}</description>
  </item>
  <item>
    <guid>item-stale-1</guid>
    <title>Very Old News</title>
    <link>https://example.com/old</link>
    <pubDate>{stale_date}</pubDate>
    <description>{"Old content " * 30}</description>
  </item>
</channel></rss>"""

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=rss_xml)

    source = Source(
        name="Mock Feed",
        url="https://example.com/rss.xml",
        role="signal",
        max_age_days=14,
    )
    repo = InMemoryRepository()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        stats1 = await fetch_source(source, repo, client=client)
        stats2 = await fetch_source(source, repo, client=client)

    assert stats1.fetched == 2
    assert stats1.inserted == 1
    assert stats1.too_old == 1
    assert stats2.duplicates == 1
    assert stats2.inserted == 0
