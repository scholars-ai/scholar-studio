"""Async RSS/Atom & web-page sourcing with clean deduplication and bounds."""

from __future__ import annotations

import asyncio
import hashlib
import html as html_lib
import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import feedparser
import httpx
import trafilatura

from scholar_studio.domain.models import RawItem, Source
from scholar_studio.domain.ports import StudioRepository

USER_AGENT = "Mozilla/5.0 (compatible; scholar-studio/0.1; +https://github.com/scholars-ai)"
MAX_CONTENT_CHARS = 16_000
THIN_CONTENT_CHARS = 240


@dataclass(slots=True)
class FetchStats:
    source_name: str
    fetched: int = 0
    inserted: int = 0
    duplicates: int = 0
    too_old: int = 0
    skipped: int = 0
    failed: int = 0


def clean_html(raw_html: str) -> str:
    """Convert HTML fragment/document into clean plain text."""
    if not raw_html:
        return ""
    if len(raw_html) > 1200:
        extracted = trafilatura.extract(raw_html, include_comments=False, include_tables=True)
        if extracted:
            return str(extracted).strip()
    text = re.sub(r"<br\s*/?>|</p>", "\n", raw_html, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", "", text)
    text = html_lib.unescape(text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def entry_published_at(entry: dict[str, Any]) -> datetime | None:
    for key in ("published_parsed", "updated_parsed"):
        st = entry.get(key)
        if not st:
            continue
        try:
            y, mo, d, h, mi, s = (int(x) for x in st[:6])
            return datetime(y, mo, d, h, mi, s, tzinfo=UTC)
        except (TypeError, ValueError):
            continue
    return None


def entry_body(entry: dict[str, Any]) -> str:
    candidates: list[str] = []
    for item in entry.get("content") or []:
        if isinstance(item, dict) and item.get("value"):
            candidates.append(str(item["value"]))
    for key in ("summary", "description"):
        if entry.get(key):
            candidates.append(str(entry[key]))
    return max(candidates, key=len, default="")


def compute_content_hash(entry: dict[str, Any], content: str) -> str:
    guid = entry.get("id") or entry.get("guid")
    if guid:
        return f"guid:{hashlib.sha256(str(guid).encode()).hexdigest()}"
    return f"body:{hashlib.sha256(content.encode()).hexdigest()}"


async def fetch_page_text(
    client: httpx.AsyncClient, url: str, *, request_timeout_seconds: float = 30.0
) -> str:
    try:
        resp = await client.get(url, timeout=request_timeout_seconds, follow_redirects=True)
        resp.raise_for_status()
        extracted = await asyncio.to_thread(
            trafilatura.extract, resp.text, include_comments=False, include_tables=True
        )
        return str(extracted or "").strip()
    except (httpx.HTTPError, ValueError):
        return ""


async def fetch_source(
    source: Source,
    repo: StudioRepository,
    *,
    client: httpx.AsyncClient | None = None,
    request_timeout_seconds: float = 30.0,
) -> FetchStats:
    """Fetch one enabled RSS source and persist deduplicated `RawItem`s."""
    stats = FetchStats(source_name=source.name)
    owns_client = client is None
    http = client or httpx.AsyncClient(headers={"User-Agent": USER_AGENT})

    try:
        resp = await http.get(source.url, timeout=request_timeout_seconds, follow_redirects=True)
        resp.raise_for_status()
        parsed = await asyncio.to_thread(feedparser.parse, resp.content)
        entries: list[dict[str, Any]] = list(parsed.entries)[: source.max_items]
        stats.fetched = len(entries)
        cutoff = datetime.now(UTC) - timedelta(days=source.max_age_days)

        for entry in entries:
            try:
                published = entry_published_at(entry)
                if published is not None and published < cutoff:
                    stats.too_old += 1
                    continue

                title = clean_html(str(entry.get("title") or "")).strip()
                link = str(entry.get("link")) if entry.get("link") else None
                content = clean_html(entry_body(entry))

                needs_page = (
                    source.full_text_mode == "fetch_page" or len(content) < THIN_CONTENT_CHARS
                )
                if source.role == "material" and link and needs_page:
                    page_text = await fetch_page_text(
                        http, link, request_timeout_seconds=request_timeout_seconds
                    )
                    if len(page_text) > len(content):
                        content = page_text

                if not title or not content:
                    stats.skipped += 1
                    continue

                content = content[:MAX_CONTENT_CHARS]
                content_hash = compute_content_hash(entry, content)
                if await repo.raw_item_exists(content_hash):
                    stats.duplicates += 1
                    continue

                saved = await repo.save_raw_item(
                    RawItem(
                        source_id=source.id,
                        source_name=source.name,
                        source_weight=source.weight,
                        title=title,
                        url=link,
                        author=str(entry.get("author")) if entry.get("author") else None,
                        content=content,
                        content_hash=content_hash,
                        published_at=published,
                    )
                )
                if saved is None:
                    stats.duplicates += 1
                else:
                    stats.inserted += 1
            except Exception:  # noqa: BLE001 — isolate single bad entry
                stats.failed += 1
    finally:
        if owns_client:
            await http.aclose()

    return stats
