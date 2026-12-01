"""Pure Python domain tool functions for TopicScout.

ZERO imports from `scholar_runtime` or `langgraph` live here!
When migrating to LangGraph later, you keep 100% of this file untouched and
simply wrap these functions in LangGraph `@tool` / `ToolNode`.
"""

from __future__ import annotations

import json
from uuid import UUID

from pydantic import BaseModel, Field

from scholar_studio.domain.models import RawItem
from scholar_studio.domain.ports import StudioRepository


class SearchRecentTopicsArgs(BaseModel):
    keyword: str = Field(
        default="",
        description="关键词（中英文皆可），留空则返回最近创建的全部选题。",
    )
    limit: int = Field(default=10, ge=1, le=30)


class ReadRawItemArgs(BaseModel):
    raw_item_id: UUID = Field(description="要阅读完整正文的素材 UUID。")
    max_chars: int = Field(default=4000, ge=200, le=12000)


class ListInsightsArgs(BaseModel):
    limit: int = Field(default=5, ge=1, le=20)


async def search_recent_topics(
    repo: StudioRepository,
    args: SearchRecentTopicsArgs,
) -> str:
    """Query recent topics to prevent duplicate or repackaged coverage."""
    topics = await repo.list_recent_topics(
        keyword=args.keyword or None,
        limit=args.limit,
    )
    payload = [
        {
            "id": str(t.id),
            "title": t.title,
            "angle": t.angle,
            "status": t.status,
            "latest_score": t.latest_score,
        }
        for t in topics
    ]
    return json.dumps({"count": len(payload), "topics": payload}, ensure_ascii=False)


def read_raw_item_detail(
    items_by_id: dict[UUID, RawItem],
    args: ReadRawItemArgs,
) -> str:
    """Read the full content of a specific candidate raw item on demand."""
    item = items_by_id.get(args.raw_item_id)
    if item is None:
        return json.dumps(
            {"error": f"raw_item_id {args.raw_item_id} not found in current batch"},
            ensure_ascii=False,
        )
    return json.dumps(
        {
            "id": str(item.id),
            "title": item.title,
            "source_name": item.source_name,
            "source_weight": item.source_weight,
            "url": item.url,
            "published_at": item.published_at.isoformat() if item.published_at else None,
            "content": item.content[: args.max_chars],
        },
        ensure_ascii=False,
    )


async def list_active_topic_insights(
    repo: StudioRepository,
    args: ListInsightsArgs,
) -> str:
    """Fetch validated historical topic/source insights from memory."""
    insights = await repo.list_active_insights(
        kinds=["topic_lesson", "source_lesson"],
        limit=args.limit,
    )
    payload = [
        {
            "kind": ins.kind,
            "content": ins.content,
            "confidence": ins.confidence,
        }
        for ins in insights
    ]
    return json.dumps({"count": len(payload), "insights": payload}, ensure_ascii=False)
