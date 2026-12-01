from __future__ import annotations

import json
import os
from uuid import UUID, uuid4

import pytest
from scholar_runtime import (
    ChatRequest,
    ChatResponse,
    ModelRouter,
    TextBlock,
    ToolCallBlock,
    Usage,
)

from scholar_studio.agents import RuntimeTopicJudge, RuntimeTopicScout
from scholar_studio.domain.models import Insight, RawItem, Topic
from scholar_studio.storage import InMemoryRepository


class _ScriptedProvider:
    name = "scripted"

    def __init__(self, responses: list[ChatResponse]) -> None:
        self._responses = list(responses)
        self.requests: list[ChatRequest] = []

    async def complete(self, model: str, req: ChatRequest) -> ChatResponse:
        self.requests.append(req)
        return self._responses.pop(0)

    async def aclose(self) -> None:
        pass


async def test_runtime_topic_scout_uses_tools_and_filters_duplicates() -> None:
    repo = InMemoryRepository()
    await repo.create_topic(
        Topic(
            title="Node.js 22 新特性速览",
            angle="开发体验变化",
            summary="已有报道",
        )
    )
    await repo.save_insight(
        Insight(
            kind="topic_lesson",
            content="面向中文开发者给出成本或代码实测对比效果最好",
            confidence=0.9,
            status="active",
        )
    )

    fresh_id = uuid4()
    dup_id = uuid4()
    source_id = uuid4()
    items = [
        RawItem(
            id=fresh_id,
            source_id=source_id,
            source_name="DeepSeek",
            title="DeepSeek V4.1 Flash",
            content="DeepSeek V4.1 Flash improves coding and tool loop latency.",
            content_hash="h1",
        ),
        RawItem(
            id=dup_id,
            source_id=source_id,
            source_name="Node Blog",
            title="Node.js 22 Released",
            content="Node.js 22 includes WebSocket and require(esm).",
            content_hash="h2",
        ),
    ]

    structured_payload = {
        "topics": [
            {
                "title": "DeepSeek V4.1 Flash 实测：多轮 Agent 循环延迟与成本拆解",
                "angle": "聚焦工具调用延迟下降对 Agent 工程架构的实际收益",
                "summary": "梳理 DeepSeek V4.1 Flash 更新重点与开发者落地建议。",
                "raw_item_ids": [str(fresh_id)],
                "target_platforms": ["zhihu", "xiaohongshu"],
            }
        ],
        "discarded": [
            {"raw_item_id": str(dup_id), "reason": "与近期已立项的 Node.js 22 选题重复"}
        ],
    }

    provider = _ScriptedProvider(
        [
            # Phase 1 Turn 1: calls search_recent_topics + list_active_insights in parallel!
            ChatResponse(
                content=[
                    ToolCallBlock(
                        id="c1",
                        name="search_recent_topics",
                        arguments={"keyword": "Node.js"},
                    ),
                    ToolCallBlock(
                        id="c2",
                        name="list_active_insights",
                        arguments={"limit": 5},
                    ),
                ],
                stop_reason="tool_use",
                usage=Usage(input_tokens=200, output_tokens=40),
                model="deepseek-chat",
                provider="scripted",
                cost_usd=0.001,
            ),
            # Phase 1 Turn 2: reads full detail of the fresh item.
            ChatResponse(
                content=[
                    ToolCallBlock(
                        id="c3",
                        name="read_raw_item_detail",
                        arguments={"raw_item_id": str(fresh_id)},
                    )
                ],
                stop_reason="tool_use",
                usage=Usage(input_tokens=250, output_tokens=30),
                model="deepseek-chat",
                provider="scripted",
                cost_usd=0.001,
            ),
            # Phase 1 Turn 3: final research synthesis.
            ChatResponse(
                content=[TextBlock(text="建议保留 DeepSeek V4.1，丢弃重复的 Node.js 22。")],
                stop_reason="end_turn",
                usage=Usage(input_tokens=300, output_tokens=50),
                model="deepseek-chat",
                provider="scripted",
                cost_usd=0.001,
            ),
            # Phase 2: structured synthesis.
            ChatResponse(
                content=[TextBlock(text=json.dumps(structured_payload, ensure_ascii=False))],
                stop_reason="end_turn",
                usage=Usage(input_tokens=220, output_tokens=110),
                model="deepseek-chat",
                provider="scripted",
                cost_usd=0.001,
            ),
        ]
    )

    scout = RuntimeTopicScout(provider=provider, model="deepseek-chat", repo=repo)
    res = await scout.scout(items)

    assert len(res.output.topics) == 1
    assert res.output.topics[0].raw_item_ids == [fresh_id]
    assert len(res.output.discarded) == 1
    assert res.output.discarded[0].raw_item_id == dup_id
    assert "search_recent_topics" in res.tool_calls
    assert "read_raw_item_detail" in res.tool_calls
    assert res.cost_usd == pytest.approx(0.004)


async def test_runtime_topic_judge_uses_anchored_rubric_and_enforces_veto() -> None:
    judge_json = {
        "dimension_scores": {
            "audience_value": {"score": 4, "reason": "海外小众人物，中文读者不熟悉"},
            "angle_specificity": {"score": 8, "reason": "切口尚可"},
            "differentiation": {"score": 8, "reason": "有差异"},
            "material_richness": {"score": 8, "reason": "有材料"},
            "timeliness": {"score": 8, "reason": "较及时"},
        },
        "rationale": "受众价值触及一票否决线",
    }
    provider = _ScriptedProvider(
        [
            ChatResponse(
                content=[TextBlock(text=json.dumps(judge_json, ensure_ascii=False))],
                stop_reason="end_turn",
                usage=Usage(input_tokens=300, output_tokens=100),
                model="deepseek-chat",
                provider="scripted",
                cost_usd=0.0005,
            )
        ]
    )

    judge = RuntimeTopicJudge(provider=provider, model="deepseek-chat")
    topic = Topic(
        title="某海外博主吐槽界面改版",
        angle="界面小改动",
        summary="海外个人博主发了两条吐槽",
        target_platforms=["zhihu"],
    )
    verdict = await judge.evaluate(topic, [])
    # audience_value=4 < veto_below=5.0 -> MUST fail even if weighted average is 68!
    assert verdict.evaluation.vetoed_dimension == "audience_value"
    assert verdict.evaluation.passed is False
    assert verdict.evaluation.rubric_version == "topic@v1"


@pytest.mark.live
async def test_live_deepseek_topic_scout_discards_duplicate_and_picks_fresh() -> None:
    if not os.environ.get("DEEPSEEK_API_KEY"):
        pytest.skip("DEEPSEEK_API_KEY not set")

    repo = InMemoryRepository()
    await repo.create_topic(
        Topic(
            title="Node.js 22 正式发布：开发者最值得关注的 5 个新特性",
            angle="对比 Node 18/20，梳理原生的 WebSocket 与 require(esm)",
            summary="近期已发布报道",
        )
    )

    fresh_id = UUID("11111111-1111-1111-1111-111111111111")
    dup_id = UUID("22222222-2222-2222-2222-222222222222")
    src_id = uuid4()
    items = [
        RawItem(
            id=fresh_id,
            source_id=src_id,
            source_name="DeepSeek Official",
            title="DeepSeek V4.1 Flash Release",
            content=(
                "DeepSeek updated V4.1 Flash to version 1017 with faster latency for multi-turn "
                "agent tool loops, improved multi-file coding accuracy, and native web search API."
            ),
            content_hash="live-1",
        ),
        RawItem(
            id=dup_id,
            source_id=src_id,
            source_name="Node Blog",
            title="Node.js 22 Released With New Features",
            content="Node.js 22 adds built-in WebSocket client and require(esm) support.",
            content_hash="live-2",
        ),
    ]

    async with ModelRouter.for_deepseek() as router:
        provider, model = router.resolve_task("default")
        scout = RuntimeTopicScout(provider=provider, model=model, repo=repo)
        res = await scout.scout(items)

    assert "search_recent_topics" in res.tool_calls
    assert len(res.output.topics) == 1
    assert fresh_id in res.output.topics[0].raw_item_ids
