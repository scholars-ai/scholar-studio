"""Pure domain models for scholar-studio (ZERO agent-framework imports)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, Field

Platform = Literal["xiaohongshu", "zhihu", "wechat"]
SourceRole = Literal["material", "signal"]
FullTextMode = Literal["rss_description", "fetch_page"]
RawItemStatus = Literal["new", "scouted", "discarded"]
TopicStatus = Literal["candidate", "approved", "rejected", "written"]
ArticleStatus = Literal["draft", "pending_review", "approved", "published", "rejected"]
InsightKind = Literal["topic_lesson", "writing_lesson", "platform_lesson", "source_lesson"]
InsightStatus = Literal["candidate", "active", "retired"]


class SourceConfig(BaseModel):
    name: str = Field(min_length=1)
    type: str = "rss"
    url: str = Field(min_length=1)
    category: str = "news"
    role: SourceRole = "material"
    full_text_mode: FullTextMode = "rss_description"
    max_items: int = Field(default=20, gt=0)
    max_age_days: int = Field(default=14, gt=0)
    weight: float = Field(default=0.7, ge=0.0, le=1.0)
    enabled: bool = True


class Source(SourceConfig):
    id: UUID = Field(default_factory=uuid4)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class RawItem(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    source_id: UUID
    source_name: str = ""
    source_weight: float = 0.7
    title: str = Field(min_length=1)
    url: str | None = None
    author: str | None = None
    content: str = Field(min_length=1)
    content_hash: str = Field(min_length=1)
    published_at: datetime | None = None
    status: RawItemStatus = "new"
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class TopicDraft(BaseModel):
    """Single candidate topic proposed by TopicScout."""

    title: str = Field(min_length=4, description="具体、自然的中文选题标题")
    angle: str = Field(min_length=6, description="核心切入角度与冲突点")
    summary: str = Field(min_length=10, description="基于素材的要点摘要")
    raw_item_ids: list[UUID] = Field(min_length=1)
    target_platforms: list[Platform] = Field(min_length=1)


class DiscardedMaterial(BaseModel):
    """Explicit record explaining why a raw item was filtered out."""

    raw_item_id: UUID
    reason: str = Field(min_length=2)


class TopicScoutOutput(BaseModel):
    """Structured contract emitted by any TopicScout implementation."""

    topics: list[TopicDraft] = Field(default_factory=list)
    discarded: list[DiscardedMaterial] = Field(default_factory=list)


class Topic(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    title: str
    angle: str
    summary: str
    raw_item_ids: list[UUID] = Field(default_factory=list)
    target_platforms: list[Platform] = Field(default_factory=list)
    status: TopicStatus = "candidate"
    latest_score: float | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class TopicEvaluation(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    topic_id: UUID
    rubric_version: str
    judge_model: str
    dimension_scores: dict[str, float]
    dimension_reasons: dict[str, str] = Field(default_factory=dict)
    total_score: float
    pass_threshold: float
    vetoed_dimension: str | None = None
    passed: bool
    rationale: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class Insight(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    kind: InsightKind
    platform: Platform | None = None
    content: str
    evidence: list[dict[str, Any]] = Field(default_factory=list)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    status: InsightStatus = "candidate"
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class AgentRunRecord(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    run_id: str
    agent_name: str
    prompt_version: str
    model: str
    status: str
    turns: int = 1
    tool_calls_count: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    cost_usd: float | None = None
    latency_ms: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class PlatformConstraints(BaseModel):
    min_characters: int = Field(gt=0)
    max_characters: int = Field(gt=0)
    title_max_characters: int = Field(gt=0)
    min_tags: int = Field(ge=0)
    max_tags: int = Field(ge=0)


class PlatformProfile(BaseModel):
    id: str
    version: str
    platform: Platform
    voice: str
    structure_template: list[str]
    hard_constraints: PlatformConstraints
    style_rules: list[str]
    exemplars: list[str] = Field(default_factory=list)

    @property
    def full_version(self) -> str:
        return f"{self.id}@{self.version}"


class OutlineSection(BaseModel):
    heading: str = Field(min_length=2)
    key_point: str = Field(min_length=4)
    evidence_raw_item_ids: list[UUID] = Field(default_factory=list)


class ArticleOutline(BaseModel):
    title: str = Field(min_length=3)
    hook: str = Field(min_length=5)
    sections: list[OutlineSection] = Field(min_length=2, max_length=6)


class ArticleDraft(BaseModel):
    title: str = Field(min_length=3)
    content_md: str = Field(min_length=50)


class Article(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    topic_id: UUID
    platform: Platform
    version: int = Field(default=1, ge=1)
    title: str
    content_md: str
    status: ArticleStatus = "draft"
    latest_score: float | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class ArticleEvaluation(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    article_id: UUID
    rubric_version: str
    judge_model: str
    dimension_scores: dict[str, float]
    dimension_reasons: dict[str, str] = Field(default_factory=dict)
    total_score: float
    pass_threshold: float
    vetoed_dimension: str | None = None
    passed: bool
    rationale: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
