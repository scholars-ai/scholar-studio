from __future__ import annotations

import os
from uuid import uuid4

import pytest

from scholar_studio.assets import AssetLoader
from scholar_studio.domain.models import (
    Article,
    ArticleEvaluation,
    Insight,
    RawItem,
    SourceConfig,
    Topic,
    TopicEvaluation,
)
from scholar_studio.storage import InMemoryRepository, PostgresRepository, apply_migrations


def test_asset_loader_reads_real_versioned_prompts_anchored_rubrics_and_exemplars() -> None:
    assets = AssetLoader()

    prompt = assets.load_prompt("topic_scout@v1")
    assert "search_recent_topics" in prompt
    assert "宁缺毋滥" in prompt

    writer_prompt = assets.load_prompt("article_writer@v1")
    assert "事实绝对忠于素材" in writer_prompt

    rubric = assets.load_rubric("topic@v1")
    assert rubric.full_version == "topic@v1"
    # Every dimension MUST have concrete calibration anchors (unlike the old empty anchors: []).
    assert all(len(d.anchors) >= 3 for d in rubric.dimensions)

    for platform in ("xiaohongshu", "zhihu", "wechat"):
        profile = assets.load_profile(platform)
        assert profile.platform == platform
        assert len(profile.exemplars) >= 1

        article_rubric = assets.load_rubric(f"article-{platform}@v1")
        assert all(len(d.anchors) >= 3 for d in article_rubric.dimensions)
        acc = next(d for d in article_rubric.dimensions if d.key == "accuracy")
        assert acc.veto_below == 6.0

    sources = assets.load_sources()
    assert len(sources) >= 4


async def test_in_memory_repository_roundtrip() -> None:
    repo = InMemoryRepository()
    src = await repo.upsert_source(SourceConfig(name="Test Feed", url="https://example.com/rss"))
    assert len(await repo.list_sources()) == 1

    item = RawItem(
        source_id=src.id,
        source_name=src.name,
        title="DeepSeek V4.1",
        content="Full details here.",
        content_hash="hash-1",
    )
    saved = await repo.save_raw_item(item)
    assert saved is not None
    # Duplicate hash ignored idempotently.
    assert await repo.save_raw_item(item) is None

    topic = await repo.create_topic(
        Topic(
            title="DeepSeek V4.1 深度拆解",
            angle="低延迟多工具实测",
            summary="总结关键变化与开发者成本对比",
            raw_item_ids=[item.id],
            target_platforms=["zhihu"],
        )
    )
    hits = await repo.list_recent_topics(keyword="DeepSeek")
    assert [t.id for t in hits] == [topic.id]

    await repo.save_insight(
        Insight(
            kind="topic_lesson",
            content="具体数字与对比切口表现更好",
            confidence=0.85,
            status="active",
        )
    )
    active = await repo.list_active_insights(kinds=["topic_lesson"])
    assert len(active) == 1


@pytest.mark.postgres
async def test_postgres_repository_end_to_end() -> None:
    dsn = os.environ.get("DATABASE_URL", "").strip()
    if not dsn:
        pytest.skip("DATABASE_URL not set")

    await apply_migrations(dsn)
    async with PostgresRepository.from_dsn(dsn) as repo:
        name = f"pg-smoke-{uuid4().hex[:8]}"
        src = await repo.upsert_source(SourceConfig(name=name, url="https://example.com/feed.xml"))
        item = RawItem(
            source_id=src.id,
            source_name=src.name,
            title="PG Integration Item",
            content="Real PostgreSQL persistence verified.",
            content_hash=f"pg-hash-{uuid4().hex}",
        )
        saved = await repo.save_raw_item(item)
        assert saved is not None

        topic = await repo.create_topic(
            Topic(
                title="PG Smoke Topic",
                angle="Angle",
                summary="Summary for PG test",
                raw_item_ids=[item.id],
                target_platforms=["zhihu"],
            )
        )
        ev = await repo.save_topic_evaluation(
            TopicEvaluation(
                topic_id=topic.id,
                rubric_version="topic@v1",
                judge_model="test-model",
                dimension_scores={"audience_value": 8.0},
                total_score=80.0,
                pass_threshold=70.0,
                passed=True,
                rationale="solid",
            )
        )
        assert ev.passed is True
        await repo.update_topic_score_and_status(topic.id, status="approved", latest_score=80.0)
        fetched = await repo.get_topic(topic.id)
        assert fetched is not None
        assert fetched.status == "approved"

        version = await repo.next_article_version(topic.id, "zhihu")
        assert version == 1
        article = await repo.create_article(
            Article(
                topic_id=topic.id,
                platform="zhihu",
                version=version,
                title="PG Smoke Article",
                content_md="正文内容" * 100,
            )
        )
        a_eval = await repo.save_article_evaluation(
            ArticleEvaluation(
                article_id=article.id,
                rubric_version="article-zhihu@v1",
                judge_model="test-model",
                dimension_scores={"accuracy": 9.0},
                total_score=88.0,
                pass_threshold=72.0,
                passed=True,
                rationale="accurate and deep",
            )
        )
        assert a_eval.passed is True
        await repo.update_article_score_and_status(
            article.id, status="pending_review", latest_score=88.0
        )
        fetched_article = await repo.get_article(article.id)
        assert fetched_article is not None
        assert fetched_article.status == "pending_review"
        assert await repo.next_article_version(topic.id, "zhihu") == 2
