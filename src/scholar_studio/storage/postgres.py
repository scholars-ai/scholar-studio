"""Async PostgreSQL repository backed by `psycopg_pool.AsyncConnectionPool`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from uuid import UUID

from psycopg import AsyncConnection
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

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
from scholar_studio.paths import migrations_dir


async def apply_migrations(dsn: str, directory: Path | None = None) -> list[str]:
    """Apply all pending `*.sql` files in lexical order idempotently."""
    mig_dir = directory or migrations_dir()
    files = sorted(mig_dir.glob("*.sql"))
    applied: list[str] = []

    async with await AsyncConnection.connect(dsn, autocommit=False) as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                create table if not exists schema_migrations (
                    version text primary key,
                    applied_at timestamptz not null default now()
                )
                """
            )
            await cur.execute("select version from schema_migrations")
            already = {row[0] for row in await cur.fetchall()}

            for sql_file in files:
                version = sql_file.name
                if version in already:
                    continue
                await cur.execute(sql_file.read_text(encoding="utf-8"))
                await cur.execute(
                    "insert into schema_migrations (version) values (%s)",
                    (version,),
                )
                applied.append(version)
        await conn.commit()
    return applied


class PostgresRepository:
    """Async PostgreSQL implementation of `StudioRepository`."""

    def __init__(self, pool: AsyncConnectionPool[Any]) -> None:
        self._pool = pool

    @classmethod
    def from_dsn(cls, dsn: str, *, min_size: int = 1, max_size: int = 8) -> PostgresRepository:
        pool: AsyncConnectionPool[Any] = AsyncConnectionPool(
            conninfo=dsn,
            min_size=min_size,
            max_size=max_size,
            open=False,
            kwargs={"row_factory": dict_row},
        )
        return cls(pool)

    async def open(self) -> None:
        await self._pool.open()

    async def close(self) -> None:
        await self._pool.close()

    async def __aenter__(self) -> PostgresRepository:
        await self.open()
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.close()

    async def upsert_source(self, source: SourceConfig) -> Source:
        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                insert into sources
                    (name, type, url, category, role, full_text_mode,
                     max_items, max_age_days, weight, enabled)
                values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                on conflict (name) do update set
                    type = excluded.type,
                    url = excluded.url,
                    category = excluded.category,
                    role = excluded.role,
                    full_text_mode = excluded.full_text_mode,
                    max_items = excluded.max_items,
                    max_age_days = excluded.max_age_days,
                    weight = excluded.weight,
                    enabled = excluded.enabled,
                    updated_at = now()
                returning id, name, type, url, category, role, full_text_mode,
                          max_items, max_age_days, weight, enabled, created_at
                """,
                (
                    source.name,
                    source.type,
                    source.url,
                    source.category,
                    source.role,
                    source.full_text_mode,
                    source.max_items,
                    source.max_age_days,
                    source.weight,
                    source.enabled,
                ),
            )
            row = await cur.fetchone()
            await conn.commit()
        assert row is not None
        return Source.model_validate(row)

    async def list_sources(self, *, enabled_only: bool = True) -> list[Source]:
        where = "where enabled = true" if enabled_only else ""
        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                f"""
                select id, name, type, url, category, role, full_text_mode,
                       max_items, max_age_days, weight, enabled, created_at
                from sources {where}
                order by name asc
                """
            )
            rows = await cur.fetchall()
        return [Source.model_validate(r) for r in rows]

    async def raw_item_exists(self, content_hash: str) -> bool:
        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "select 1 from raw_items where content_hash = %s limit 1",
                (content_hash,),
            )
            return (await cur.fetchone()) is not None

    async def save_raw_item(self, item: RawItem) -> RawItem | None:
        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                insert into raw_items
                    (id, source_id, title, url, author, content, content_hash,
                     published_at, status)
                values (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                on conflict (content_hash) do nothing
                returning id, source_id, title, url, author, content, content_hash,
                          published_at, status, created_at
                """,
                (
                    item.id,
                    item.source_id,
                    item.title,
                    item.url,
                    item.author,
                    item.content,
                    item.content_hash,
                    item.published_at,
                    item.status,
                ),
            )
            row = await cur.fetchone()
            await conn.commit()
        if row is None:
            return None
        return RawItem.model_validate(
            {
                **row,
                "source_name": item.source_name,
                "source_weight": item.source_weight,
            }
        )

    async def list_raw_items(
        self,
        *,
        status: RawItemStatus | None = "new",
        limit: int = 50,
    ) -> list[RawItem]:
        params: list[Any] = []
        where = ""
        if status is not None:
            where = "where r.status = %s"
            params.append(status)
        params.append(limit)
        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                f"""
                select r.id, r.source_id, s.name as source_name, s.weight as source_weight,
                       r.title, r.url, r.author, r.content, r.content_hash,
                       r.published_at, r.status, r.created_at
                from raw_items r
                join sources s on s.id = r.source_id
                {where}
                order by r.created_at desc
                limit %s
                """,
                tuple(params),
            )
            rows = await cur.fetchall()
        return [RawItem.model_validate(r) for r in rows]

    async def get_raw_item(self, item_id: UUID) -> RawItem | None:
        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                select r.id, r.source_id, s.name as source_name, s.weight as source_weight,
                       r.title, r.url, r.author, r.content, r.content_hash,
                       r.published_at, r.status, r.created_at
                from raw_items r
                join sources s on s.id = r.source_id
                where r.id = %s
                """,
                (item_id,),
            )
            row = await cur.fetchone()
        return None if row is None else RawItem.model_validate(row)

    async def list_raw_items_by_ids(self, item_ids: list[UUID]) -> list[RawItem]:
        if not item_ids:
            return []
        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                select r.id, r.source_id, s.name as source_name, s.weight as source_weight,
                       r.title, r.url, r.author, r.content, r.content_hash,
                       r.published_at, r.status, r.created_at
                from raw_items r
                join sources s on s.id = r.source_id
                where r.id = any(%s)
                order by r.created_at asc
                """,
                (item_ids,),
            )
            rows = await cur.fetchall()
        return [RawItem.model_validate(r) for r in rows]

    async def update_raw_items_status(
        self, item_ids: list[UUID], status: RawItemStatus
    ) -> None:
        if not item_ids:
            return
        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "update raw_items set status = %s where id = any(%s)",
                (status, item_ids),
            )
            await conn.commit()

    async def create_topic(self, topic: Topic) -> Topic:
        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                insert into topics
                    (id, title, angle, summary, raw_item_ids, target_platforms,
                     status, latest_score)
                values (%s, %s, %s, %s, %s, %s, %s, %s)
                returning id, title, angle, summary, raw_item_ids, target_platforms,
                          status, latest_score, created_at
                """,
                (
                    topic.id,
                    topic.title,
                    topic.angle,
                    topic.summary,
                    topic.raw_item_ids,
                    list(topic.target_platforms),
                    topic.status,
                    topic.latest_score,
                ),
            )
            row = await cur.fetchone()
            await conn.commit()
        assert row is not None
        return Topic.model_validate(row)

    async def get_topic(self, topic_id: UUID) -> Topic | None:
        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                select id, title, angle, summary, raw_item_ids, target_platforms,
                       status, latest_score, created_at
                from topics where id = %s
                """,
                (topic_id,),
            )
            row = await cur.fetchone()
        return None if row is None else Topic.model_validate(row)

    async def list_topics(
        self,
        *,
        status: TopicStatus | None = None,
        limit: int = 20,
    ) -> list[Topic]:
        params: list[Any] = []
        where = ""
        if status is not None:
            where = "where status = %s"
            params.append(status)
        params.append(limit)
        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                f"""
                select id, title, angle, summary, raw_item_ids, target_platforms,
                       status, latest_score, created_at
                from topics
                {where}
                order by created_at desc
                limit %s
                """,
                tuple(params),
            )
            rows = await cur.fetchall()
        return [Topic.model_validate(r) for r in rows]

    async def list_recent_topics(
        self,
        *,
        keyword: str | None = None,
        limit: int = 20,
    ) -> list[Topic]:
        async with self._pool.connection() as conn, conn.cursor() as cur:
            if keyword and keyword.strip():
                pattern = f"%{keyword.strip()}%"
                await cur.execute(
                    """
                    select id, title, angle, summary, raw_item_ids, target_platforms,
                           status, latest_score, created_at
                    from topics
                    where title ilike %s or angle ilike %s or summary ilike %s
                    order by created_at desc
                    limit %s
                    """,
                    (pattern, pattern, pattern, limit),
                )
            else:
                await cur.execute(
                    """
                    select id, title, angle, summary, raw_item_ids, target_platforms,
                           status, latest_score, created_at
                    from topics
                    order by created_at desc
                    limit %s
                    """,
                    (limit,),
                )
            rows = await cur.fetchall()
        return [Topic.model_validate(r) for r in rows]

    async def update_topic_score_and_status(
        self,
        topic_id: UUID,
        *,
        status: TopicStatus,
        latest_score: float,
    ) -> None:
        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                update topics
                set status = %s, latest_score = %s, updated_at = now()
                where id = %s
                """,
                (status, latest_score, topic_id),
            )
            await conn.commit()

    async def save_topic_evaluation(self, evaluation: TopicEvaluation) -> TopicEvaluation:
        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                insert into topic_evaluations
                    (id, topic_id, rubric_version, judge_model, dimension_scores,
                     dimension_reasons, total_score, pass_threshold,
                     vetoed_dimension, passed, rationale)
                values (%s, %s, %s, %s, %s::jsonb, %s::jsonb, %s, %s, %s, %s, %s)
                returning id, topic_id, rubric_version, judge_model, dimension_scores,
                          dimension_reasons, total_score, pass_threshold,
                          vetoed_dimension, passed, rationale, created_at
                """,
                (
                    evaluation.id,
                    evaluation.topic_id,
                    evaluation.rubric_version,
                    evaluation.judge_model,
                    json.dumps(evaluation.dimension_scores, ensure_ascii=False),
                    json.dumps(evaluation.dimension_reasons, ensure_ascii=False),
                    evaluation.total_score,
                    evaluation.pass_threshold,
                    evaluation.vetoed_dimension,
                    evaluation.passed,
                    evaluation.rationale,
                ),
            )
            row = await cur.fetchone()
            await conn.commit()
        assert row is not None
        return TopicEvaluation.model_validate(row)

    async def next_article_version(self, topic_id: UUID, platform: Platform) -> int:
        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                select coalesce(max(version), 0) + 1 as next_version
                from articles
                where topic_id = %s and platform = %s
                """,
                (topic_id, platform),
            )
            row = await cur.fetchone()
        return int(row["next_version"]) if row is not None else 1

    async def create_article(self, article: Article) -> Article:
        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                insert into articles
                    (id, topic_id, platform, version, title, content_md, status, latest_score)
                values (%s, %s, %s, %s, %s, %s, %s, %s)
                returning id, topic_id, platform, version, title, content_md,
                          status, latest_score, created_at
                """,
                (
                    article.id,
                    article.topic_id,
                    article.platform,
                    article.version,
                    article.title,
                    article.content_md,
                    article.status,
                    article.latest_score,
                ),
            )
            row = await cur.fetchone()
            await conn.commit()
        assert row is not None
        return Article.model_validate(row)

    async def get_article(self, article_id: UUID) -> Article | None:
        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                select id, topic_id, platform, version, title, content_md,
                       status, latest_score, created_at
                from articles where id = %s
                """,
                (article_id,),
            )
            row = await cur.fetchone()
        return None if row is None else Article.model_validate(row)

    async def list_articles(
        self,
        *,
        topic_id: UUID | None = None,
        status: ArticleStatus | None = None,
        limit: int = 20,
    ) -> list[Article]:
        clauses: list[str] = []
        params: list[Any] = []
        if topic_id is not None:
            clauses.append("topic_id = %s")
            params.append(topic_id)
        if status is not None:
            clauses.append("status = %s")
            params.append(status)
        where_sql = f"where {' and '.join(clauses)}" if clauses else ""
        params.append(limit)
        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                f"""
                select id, topic_id, platform, version, title, content_md,
                       status, latest_score, created_at
                from articles
                {where_sql}
                order by created_at desc
                limit %s
                """,
                tuple(params),
            )
            rows = await cur.fetchall()
        return [Article.model_validate(r) for r in rows]

    async def update_article_score_and_status(
        self,
        article_id: UUID,
        *,
        status: ArticleStatus,
        latest_score: float,
    ) -> None:
        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                update articles
                set status = %s, latest_score = %s, updated_at = now()
                where id = %s
                """,
                (status, latest_score, article_id),
            )
            await conn.commit()

    async def save_article_evaluation(
        self, evaluation: ArticleEvaluation
    ) -> ArticleEvaluation:
        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                insert into article_evaluations
                    (id, article_id, rubric_version, judge_model, dimension_scores,
                     dimension_reasons, total_score, pass_threshold,
                     vetoed_dimension, passed, rationale)
                values (%s, %s, %s, %s, %s::jsonb, %s::jsonb, %s, %s, %s, %s, %s)
                returning id, article_id, rubric_version, judge_model, dimension_scores,
                          dimension_reasons, total_score, pass_threshold,
                          vetoed_dimension, passed, rationale, created_at
                """,
                (
                    evaluation.id,
                    evaluation.article_id,
                    evaluation.rubric_version,
                    evaluation.judge_model,
                    json.dumps(evaluation.dimension_scores, ensure_ascii=False),
                    json.dumps(evaluation.dimension_reasons, ensure_ascii=False),
                    evaluation.total_score,
                    evaluation.pass_threshold,
                    evaluation.vetoed_dimension,
                    evaluation.passed,
                    evaluation.rationale,
                ),
            )
            row = await cur.fetchone()
            await conn.commit()
        assert row is not None
        return ArticleEvaluation.model_validate(row)

    async def list_active_insights(
        self,
        *,
        kinds: list[InsightKind] | None = None,
        platform: Platform | None = None,
        limit: int = 5,
    ) -> list[Insight]:
        clauses = ["status = 'active'"]
        params: list[Any] = []
        if kinds:
            clauses.append("kind = any(%s)")
            params.append(list(kinds))
        if platform is not None:
            clauses.append("(platform is null or platform = %s)")
            params.append(platform)
        params.append(limit)
        where_sql = " and ".join(clauses)
        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                f"""
                select id, kind, platform, content, evidence, confidence, status, created_at
                from insights
                where {where_sql}
                order by confidence desc, updated_at desc
                limit %s
                """,
                tuple(params),
            )
            rows = await cur.fetchall()
        return [Insight.model_validate(r) for r in rows]

    async def save_insight(self, insight: Insight) -> Insight:
        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                insert into insights
                    (id, kind, platform, content, evidence, confidence, status)
                values (%s, %s, %s, %s, %s::jsonb, %s, %s)
                returning id, kind, platform, content, evidence, confidence, status, created_at
                """,
                (
                    insight.id,
                    insight.kind,
                    insight.platform,
                    insight.content,
                    json.dumps(insight.evidence, ensure_ascii=False),
                    insight.confidence,
                    insight.status,
                ),
            )
            row = await cur.fetchone()
            await conn.commit()
        assert row is not None
        return Insight.model_validate(row)

    async def record_agent_run(self, run: AgentRunRecord) -> AgentRunRecord:
        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                insert into agent_runs
                    (id, run_id, agent_name, prompt_version, model, status,
                     turns, tool_calls_count, input_tokens, output_tokens,
                     cached_input_tokens, cost_usd, latency_ms, metadata)
                values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                returning id, run_id, agent_name, prompt_version, model, status,
                          turns, tool_calls_count, input_tokens, output_tokens,
                          cached_input_tokens, cost_usd, latency_ms, metadata, created_at
                """,
                (
                    run.id,
                    run.run_id,
                    run.agent_name,
                    run.prompt_version,
                    run.model,
                    run.status,
                    run.turns,
                    run.tool_calls_count,
                    run.input_tokens,
                    run.output_tokens,
                    run.cached_input_tokens,
                    run.cost_usd,
                    run.latency_ms,
                    json.dumps(run.metadata, ensure_ascii=False, default=str),
                ),
            )
            row = await cur.fetchone()
            await conn.commit()
        assert row is not None
        return AgentRunRecord.model_validate(row)
