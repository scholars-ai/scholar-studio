from __future__ import annotations

import json
import os
from uuid import uuid4

import pytest
from scholar_runtime import (
    AssistantMessage,
    ChatRequest,
    ChatResponse,
    ModelRouter,
    TextBlock,
    Usage,
)

from scholar_studio.agents import RuntimeArticleJudge
from scholar_studio.assets import AssetLoader
from scholar_studio.domain.models import Article, RawItem, Topic
from scholar_studio.workflows import (
    WritingWorkflow,
    check_article_constraints,
    count_hashtags,
    title_effective_length,
    visible_character_count,
)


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


def test_constraints_check_counts_visible_chars_and_hashtags_accurately() -> None:
    profile = AssetLoader().load_profile("xiaohongshu")
    md = (
        "# Markdown 标题不算标签\n\n"
        + ("实测体验非常好。" * 80)
        + "\n\n#AI开发 #DeepSeek #Agent工程"
    )
    assert count_hashtags(md) == 3
    assert visible_character_count(md) > 500

    ok_report = check_article_constraints("DeepSeek V4.1 Flash 最实用的 3 个变化", md, profile)
    assert ok_report.passed is True
    assert title_effective_length("DeepSeek V4.1 Flash 最实用的 3 个变化") == 19
    assert ok_report.tag_count == 3

    long_title = "这是一个故意写得非常非常长超过二十个字的小红书标题测试"
    bad_report = check_article_constraints(long_title, "太短了", profile)
    assert bad_report.passed is False
    assert len(bad_report.violations) == 3


async def test_writing_workflow_shares_context_and_runs_targeted_repair() -> None:
    mat_id = uuid4()
    materials = [
        RawItem(
            id=mat_id,
            source_id=uuid4(),
            source_name="DeepSeek",
            title="DeepSeek V4.1 Flash",
            content="DeepSeek V4.1 Flash improves coding and lowers tool-loop latency.",
            content_hash="h-w1",
        )
    ]
    topic = Topic(
        title="DeepSeek V4.1 Flash 更新拆解",
        angle="低延迟对 Agent 循环的收益",
        summary="总结开发者最该关注的 3 点变化",
        raw_item_ids=[mat_id],
        target_platforms=["xiaohongshu"],
    )

    outline = {
        "title": "DeepSeek 新版 3 个变化",
        "hook": "多轮 Agent 跑起来账单涨得太快？",
        "sections": [
            {
                "heading": "延迟下降",
                "key_point": "适合多轮工具循环",
                "evidence_raw_item_ids": [str(mat_id)],
            },
            {
                "heading": "代码更稳",
                "key_point": "减少结构化重试",
                "evidence_raw_item_ids": [str(mat_id)],
            },
        ],
    }
    # Turn 2: initial draft violates min_characters + min_tags on purpose!
    bad_draft = {
        "title": "DeepSeek 新版 3 个变化",
        "content_md": "这是一段太短且没有标签的初稿。" * 4,
    }
    # Turn 3: targeted repair fixes both char count and 3 hashtags!
    fixed_draft = {
        "title": "DeepSeek 新版 3 个变化",
        "content_md": (
            "多轮 Agent 开发最怕延迟和账单一起飙升。\n\n"
            + ("新版 V4.1 Flash 在代码与工具调用场景表现更稳，适合高频循环。" * 25)
            + "\n\n#AI开发 #DeepSeek #Agent工程"
        ),
    }

    provider = _ScriptedProvider(
        [
            ChatResponse(
                content=[TextBlock(text=json.dumps(outline, ensure_ascii=False))],
                stop_reason="end_turn",
                usage=Usage(input_tokens=500, output_tokens=100),
                model="deepseek-chat",
                provider="scripted",
                cost_usd=0.001,
            ),
            ChatResponse(
                content=[TextBlock(text=json.dumps(bad_draft, ensure_ascii=False))],
                stop_reason="end_turn",
                usage=Usage(input_tokens=650, output_tokens=80, cached_input_tokens=500),
                model="deepseek-chat",
                provider="scripted",
                cost_usd=0.0005,
            ),
            ChatResponse(
                content=[TextBlock(text=json.dumps(fixed_draft, ensure_ascii=False))],
                stop_reason="end_turn",
                usage=Usage(input_tokens=800, output_tokens=200, cached_input_tokens=650),
                model="deepseek-chat",
                provider="scripted",
                cost_usd=0.0007,
            ),
        ]
    )

    workflow = WritingWorkflow(provider=provider, model="deepseek-chat")
    res = await workflow.write(topic, "xiaohongshu", materials)

    assert res.repair_rounds == 1
    assert res.constraint_violations == []
    assert res.tag_count == 3
    assert res.cost_usd == pytest.approx(0.0022)

    # Verify shared conversation context: Draft turn has 3 msgs, Repair turn has 5 msgs!
    assert len(provider.requests) == 3
    assert len(provider.requests[1].messages) == 3
    assert isinstance(provider.requests[1].messages[1], AssistantMessage)
    assert len(provider.requests[2].messages) == 5
    # Verify real exemplar was injected into the system prompt!
    assert "API 账单砍半" in (provider.requests[0].system or "")


async def test_article_judge_enforces_accuracy_veto() -> None:
    judge_json = {
        "dimension_scores": {
            "accuracy": {"score": 4, "reason": "编造了素材里没有的 50% 性能数字"},
            "hook_and_scanability": {"score": 9, "reason": "节奏好"},
            "conversational_trust": {"score": 9, "reason": "口语自然"},
            "actionable_value": {"score": 9, "reason": "建议具体"},
        },
        "rationale": "虽然可读性高，但编造数据触及事实准确一票否决线",
    }
    provider = _ScriptedProvider(
        [
            ChatResponse(
                content=[TextBlock(text=json.dumps(judge_json, ensure_ascii=False))],
                stop_reason="end_turn",
                usage=Usage(input_tokens=400, output_tokens=120),
                model="deepseek-chat",
                provider="scripted",
                cost_usd=0.0004,
            )
        ]
    )

    judge = RuntimeArticleJudge(provider=provider, model="deepseek-chat")
    topic = Topic(title="T", angle="A", summary="S", target_platforms=["xiaohongshu"])
    article = Article(
        topic_id=topic.id,
        platform="xiaohongshu",
        title="标题",
        content_md="正文编造了 50% 提升",
    )
    verdict = await judge.evaluate(article, topic, [])
    # Weighted score is 75 (>= 72), yet accuracy=4 < veto_below=6 -> MUST fail!
    assert verdict.evaluation.total_score == 75.0
    assert verdict.evaluation.vetoed_dimension == "accuracy"
    assert verdict.evaluation.passed is False


@pytest.mark.live
async def test_live_deepseek_writing_workflow_xiaohongshu() -> None:
    if not os.environ.get("DEEPSEEK_API_KEY"):
        pytest.skip("DEEPSEEK_API_KEY not set")

    mat_id = uuid4()
    materials = [
        RawItem(
            id=mat_id,
            source_id=uuid4(),
            source_name="DeepSeek 官方公告",
            title="DeepSeek V4.1 Flash-1017 更新说明",
            content=(
                "DeepSeek V4.1 Flash 更新至 V4.1-Flash-1017，项目开发能力提升显著，"
                "延迟更低适合多轮 Agent 调用，并新增 API 网页搜索与抓取支持。"
            ),
            content_hash="live-w1",
        )
    ]
    topic = Topic(
        title="DeepSeek V4.1 Flash 更新：Agent 开发者最该关注的 3 个变化",
        angle="多轮工具调用延迟与开发能力提升的实际价值",
        summary="拆解新版变化及选型建议",
        raw_item_ids=[mat_id],
        target_platforms=["xiaohongshu"],
    )

    async with ModelRouter.for_deepseek() as router:
        provider, model = router.resolve_task("default")
        workflow = WritingWorkflow(provider=provider, model=model)
        res = await workflow.write(topic, "xiaohongshu", materials)

    assert res.title
    assert res.character_count >= 400
    assert res.usage.total_tokens > 0
