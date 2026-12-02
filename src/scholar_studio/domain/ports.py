"""Hexagonal architecture Ports (Protocol interfaces).

Business services, FastAPI routes, and CLI depend ONLY on these ports.
Swapping `scholar-runtime` for LangGraph later only requires implementing
`TopicScoutPort` / `TopicJudgePort` in a new adapter file.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable
from uuid import UUID

from scholar_runtime.types import Usage

from scholar_studio.domain.models import (
    AgentRunRecord,
    Article,
    ArticleEvaluation,
    ArticleOutline,
    ArticleStatus,
    Insight,
    InsightKind,
    Platform,
    RawItem,
    RawItemStatus,
    Source,
    SourceConfig,
    Topic,
    TopicEvaluation,
    TopicScoutOutput,
    TopicStatus,
)


@dataclass(frozen=True, slots=True)
class ScoutExecution:
    output: TopicScoutOutput
    usage: Usage
    cost_usd: float | None
    latency_ms: float
    turns: int
    tool_calls: list[str] = field(default_factory=list)
    run_id: str = ""
    prompt_version: str = ""
    model: str = ""


@dataclass(frozen=True, slots=True)
class JudgeExecution:
    evaluation: TopicEvaluation
    usage: Usage
    cost_usd: float | None
    latency_ms: float


@dataclass(frozen=True, slots=True)
class WritingExecution:
    outline: ArticleOutline
    title: str
    content_md: str
    character_count: int
    tag_count: int
    repair_rounds: int
    constraint_violations: list[str]
    usage: Usage
    cost_usd: float | None
    latency_ms: float
    prompt_version: str = ""
    profile_version: str = ""
    model: str = ""


@dataclass(frozen=True, slots=True)
class ArticleJudgeExecution:
    evaluation: ArticleEvaluation
    usage: Usage
    cost_usd: float | None
    latency_ms: float


@runtime_checkable
class StudioRepository(Protocol):
    """Storage port implemented by both PostgresRepository and InMemoryRepository."""

    async def upsert_source(self, source: SourceConfig) -> Source: ...

    async def list_sources(self, *, enabled_only: bool = True) -> list[Source]: ...

    async def raw_item_exists(self, content_hash: str) -> bool: ...

    async def save_raw_item(self, item: RawItem) -> RawItem | None: ...

    async def list_raw_items(
        self,
        *,
        status: RawItemStatus | None = "new",
        limit: int = 50,
    ) -> list[RawItem]: ...

    async def get_raw_item(self, item_id: UUID) -> RawItem | None: ...

    async def list_raw_items_by_ids(self, item_ids: list[UUID]) -> list[RawItem]: ...

    async def update_raw_items_status(
        self, item_ids: list[UUID], status: RawItemStatus
    ) -> None: ...

    async def create_topic(self, topic: Topic) -> Topic: ...

    async def get_topic(self, topic_id: UUID) -> Topic | None: ...

    async def list_topics(
        self,
        *,
        status: TopicStatus | None = None,
        limit: int = 20,
    ) -> list[Topic]: ...

    async def list_recent_topics(
        self,
        *,
        keyword: str | None = None,
        limit: int = 20,
    ) -> list[Topic]: ...

    async def update_topic_score_and_status(
        self,
        topic_id: UUID,
        *,
        status: TopicStatus,
        latest_score: float,
    ) -> None: ...

    async def save_topic_evaluation(self, evaluation: TopicEvaluation) -> TopicEvaluation: ...

    async def next_article_version(self, topic_id: UUID, platform: Platform) -> int: ...

    async def create_article(self, article: Article) -> Article: ...

    async def get_article(self, article_id: UUID) -> Article | None: ...

    async def list_articles(
        self,
        *,
        topic_id: UUID | None = None,
        status: ArticleStatus | None = None,
        limit: int = 20,
    ) -> list[Article]: ...

    async def update_article_score_and_status(
        self,
        article_id: UUID,
        *,
        status: ArticleStatus,
        latest_score: float,
    ) -> None: ...

    async def save_article_evaluation(
        self, evaluation: ArticleEvaluation
    ) -> ArticleEvaluation: ...

    async def list_active_insights(
        self,
        *,
        kinds: list[InsightKind] | None = None,
        platform: Platform | None = None,
        limit: int = 5,
    ) -> list[Insight]: ...

    async def save_insight(self, insight: Insight) -> Insight: ...

    async def record_agent_run(self, run: AgentRunRecord) -> AgentRunRecord: ...


@runtime_checkable
class TopicScoutPort(Protocol):
    """Engine-agnostic port for TopicScout (implemented by scholar-runtime or LangGraph)."""

    async def scout(self, items: list[RawItem]) -> ScoutExecution: ...


@runtime_checkable
class TopicJudgePort(Protocol):
    """Engine-agnostic port for TopicJudge."""

    async def evaluate(self, topic: Topic, materials: list[RawItem]) -> JudgeExecution: ...


@runtime_checkable
class WritingWorkflowPort(Protocol):
    """Engine-agnostic port for the Writing Evaluator-Optimizer Workflow."""

    async def write(
        self,
        topic: Topic,
        platform: Platform,
        materials: list[RawItem],
    ) -> WritingExecution: ...


@runtime_checkable
class ArticleJudgePort(Protocol):
    """Engine-agnostic port for platform-specific ArticleJudge."""

    async def evaluate(
        self,
        article: Article,
        topic: Topic,
        materials: list[RawItem],
    ) -> ArticleJudgeExecution: ...
