"""In-memory StudioRepository for fast offline unit tests and Eval runs."""

from __future__ import annotations

from uuid import UUID

from scholar_studio.domain.models import (
    AgentRunRecord,
    Article,
    ArticleEvaluation,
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
    TopicStatus,
)


class InMemoryRepository:
    """Drop-in `StudioRepository` backed by Python dicts (zero DB required)."""

    def __init__(self) -> None:
        self.sources: dict[str, Source] = {}
        self.raw_items: dict[UUID, RawItem] = {}
        self._hashes: set[str] = set()
        self.topics: dict[UUID, Topic] = {}
        self.topic_evaluations: list[TopicEvaluation] = []
        self.articles: dict[UUID, Article] = {}
        self.article_evaluations: list[ArticleEvaluation] = []
        self.insights: dict[UUID, Insight] = {}
        self.agent_runs: list[AgentRunRecord] = []

    async def upsert_source(self, source: SourceConfig) -> Source:
        existing = self.sources.get(source.name)
        if existing is not None:
            updated = existing.model_copy(update=source.model_dump())
            self.sources[source.name] = updated
            return updated
        created = Source(**source.model_dump())
        self.sources[created.name] = created
        return created

    async def list_sources(self, *, enabled_only: bool = True) -> list[Source]:
        items = list(self.sources.values())
        if enabled_only:
            items = [s for s in items if s.enabled]
        return sorted(items, key=lambda s: s.name)

    async def raw_item_exists(self, content_hash: str) -> bool:
        return content_hash in self._hashes

    async def save_raw_item(self, item: RawItem) -> RawItem | None:
        if item.content_hash in self._hashes:
            return None
        self._hashes.add(item.content_hash)
        self.raw_items[item.id] = item
        return item

    async def list_raw_items(
        self,
        *,
        status: RawItemStatus | None = "new",
        limit: int = 50,
    ) -> list[RawItem]:
        items = list(self.raw_items.values())
        if status is not None:
            items = [item for item in items if item.status == status]
        items.sort(key=lambda i: i.created_at, reverse=True)
        return items[:limit]

    async def get_raw_item(self, item_id: UUID) -> RawItem | None:
        return self.raw_items.get(item_id)

    async def list_raw_items_by_ids(self, item_ids: list[UUID]) -> list[RawItem]:
        return [self.raw_items[i] for i in item_ids if i in self.raw_items]

    async def update_raw_items_status(
        self, item_ids: list[UUID], status: RawItemStatus
    ) -> None:
        for item_id in item_ids:
            if item_id in self.raw_items:
                self.raw_items[item_id] = self.raw_items[item_id].model_copy(
                    update={"status": status}
                )

    async def create_topic(self, topic: Topic) -> Topic:
        self.topics[topic.id] = topic
        return topic

    async def get_topic(self, topic_id: UUID) -> Topic | None:
        return self.topics.get(topic_id)

    async def list_topics(
        self,
        *,
        status: TopicStatus | None = None,
        limit: int = 20,
    ) -> list[Topic]:
        items = sorted(self.topics.values(), key=lambda t: t.created_at, reverse=True)
        if status is not None:
            items = [t for t in items if t.status == status]
        return items[:limit]

    async def list_recent_topics(
        self,
        *,
        keyword: str | None = None,
        limit: int = 20,
    ) -> list[Topic]:
        items = sorted(self.topics.values(), key=lambda t: t.created_at, reverse=True)
        if keyword and keyword.strip():
            tokens = [tok.lower() for tok in keyword.strip().split() if tok]
            filtered = [
                t
                for t in items
                if any(
                    tok in f"{t.title} {t.angle} {t.summary}".lower()
                    for tok in tokens
                )
            ]
            items = filtered
        return items[:limit]

    async def update_topic_score_and_status(
        self,
        topic_id: UUID,
        *,
        status: TopicStatus,
        latest_score: float,
    ) -> None:
        if topic_id in self.topics:
            self.topics[topic_id] = self.topics[topic_id].model_copy(
                update={"status": status, "latest_score": latest_score}
            )

    async def save_topic_evaluation(self, evaluation: TopicEvaluation) -> TopicEvaluation:
        self.topic_evaluations.append(evaluation)
        return evaluation

    async def next_article_version(self, topic_id: UUID, platform: Platform) -> int:
        versions = [
            a.version
            for a in self.articles.values()
            if a.topic_id == topic_id and a.platform == platform
        ]
        return (max(versions) + 1) if versions else 1

    async def create_article(self, article: Article) -> Article:
        self.articles[article.id] = article
        return article

    async def get_article(self, article_id: UUID) -> Article | None:
        return self.articles.get(article_id)

    async def list_articles(
        self,
        *,
        topic_id: UUID | None = None,
        status: ArticleStatus | None = None,
        limit: int = 20,
    ) -> list[Article]:
        items = sorted(self.articles.values(), key=lambda a: a.created_at, reverse=True)
        if topic_id is not None:
            items = [a for a in items if a.topic_id == topic_id]
        if status is not None:
            items = [a for a in items if a.status == status]
        return items[:limit]

    async def update_article_score_and_status(
        self,
        article_id: UUID,
        *,
        status: ArticleStatus,
        latest_score: float,
    ) -> None:
        if article_id in self.articles:
            self.articles[article_id] = self.articles[article_id].model_copy(
                update={"status": status, "latest_score": latest_score}
            )

    async def save_article_evaluation(
        self, evaluation: ArticleEvaluation
    ) -> ArticleEvaluation:
        self.article_evaluations.append(evaluation)
        return evaluation

    async def list_active_insights(
        self,
        *,
        kinds: list[InsightKind] | None = None,
        platform: Platform | None = None,
        limit: int = 5,
    ) -> list[Insight]:
        items = [i for i in self.insights.values() if i.status == "active"]
        if kinds:
            allowed = set(kinds)
            items = [i for i in items if i.kind in allowed]
        if platform is not None:
            items = [i for i in items if i.platform is None or i.platform == platform]
        items.sort(key=lambda i: i.confidence, reverse=True)
        return items[:limit]

    async def save_insight(self, insight: Insight) -> Insight:
        self.insights[insight.id] = insight
        return insight

    async def record_agent_run(self, run: AgentRunRecord) -> AgentRunRecord:
        self.agent_runs.append(run)
        return run
