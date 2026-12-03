"""Deterministic Evaluator-Optimizer Writing Workflow (shared conversation).

Why this is a Workflow (not a free-roaming Agent) and how it beats the old code:
1. Control flow is explicit and deterministic:
      LoadContext -> PlanOutline -> DraftArticle -> CheckConstraints
      -> (if violated, TargetedRepair up to `max_repair_rounds`)
2. Shared conversation history across Outline -> Draft -> Repair:
   - Raw materials, platform profile, and real `exemplars` are injected ONCE in
     the initial turn, maximizing DeepSeek / Gemini prefix-cache hits instead
     of re-sending 20KB+ on every step.
3. Surgical constraint repair:
   - If the draft exceeds character count or misses hashtags, only the exact
     violations and current counts are fed back into the same conversation —
     never crashing and re-running the entire outline+draft pipeline!
4. LangGraph-ready shape:
   - Each step cleanly transforms state; translating this file into a LangGraph
     `StateGraph` later is a direct 1-to-1 mapping while keeping `constraints.py`,
     `config/`, `storage/`, and `evals/` 100% unchanged.
"""

from __future__ import annotations

import time
from copy import deepcopy
from typing import Any

from scholar_runtime import (
    AssistantMessage,
    Message,
    ModelProvider,
    TextBlock,
    Usage,
    UserMessage,
    complete_structured,
)

from scholar_studio.assets import AssetLoader
from scholar_studio.domain.models import (
    ArticleDraft,
    ArticleOutline,
    Insight,
    Platform,
    PlatformProfile,
    RawItem,
    Topic,
)
from scholar_studio.domain.ports import StudioRepository, WritingExecution
from scholar_studio.workflows.constraints import check_article_constraints

MAX_MATERIAL_CHARS = 16_000


def render_platform_brief(profile: PlatformProfile) -> str:
    """Render platform voice, structure, style rules, constraints, and exemplars."""
    structure = "\n".join(f"- {s}" for s in profile.structure_template)
    rules = "\n".join(f"- {r}" for r in profile.style_rules)
    hard = profile.hard_constraints
    exemplars_text = (
        "\n\n---\n\n".join(profile.exemplars)
        if profile.exemplars
        else "无"
    )
    return (
        f"目标平台：{profile.platform}（{profile.full_version}）\n"
        f"写作人设：{profile.voice}\n\n"
        f"推荐结构：\n{structure}\n\n"
        f"风格规则：\n{rules}\n\n"
        f"硬约束（代码会逐项校验）：\n"
        f"- 标题最多 {hard.title_max_characters} 字"
        f"（中文/全角算 1 字，英文/数字/空格 2 个算 1 字）\n"
        f"- 标题中若出现数量词（如“3 个变化”），必须与正文分点数量严格一致\n"
        f"- 正文可见字符数：{hard.min_characters}–{hard.max_characters} 字\n"
        f"- 话题标签（#标签 格式）：{hard.min_tags}–{hard.max_tags} 个\n\n"
        f"同平台高分范文（仅学习节奏、口吻和排版，严禁复制范文中的事实）：\n"
        f"{exemplars_text}"
    )


def render_material_context(
    topic: Topic,
    materials: list[RawItem],
    insights: list[Insight],
) -> str:
    """Build bounded factual context for the initial turn of the workflow."""
    sections: list[str] = []
    remaining = MAX_MATERIAL_CHARS
    for idx, item in enumerate(materials, start=1):
        if remaining <= 0:
            break
        snippet = item.content[:remaining]
        remaining -= len(snippet)
        sections.append(
            f"素材 {idx}（raw_item_id={item.id}）\n"
            f"标题：{item.title}\n"
            f"来源：{item.source_name}\n"
            f"URL：{item.url or '无'}\n"
            f"正文：{snippet}"
        )
    materials_text = "\n\n---\n\n".join(sections) or "无额外原文，仅使用选题中的事实。"
    insights_text = (
        "\n".join(f"- {ins.content}（confidence={ins.confidence:.2f}）" for ins in insights)
        or "无"
    )
    return (
        f"选题标题：{topic.title}\n"
        f"核心切口：{topic.angle}\n"
        f"选题摘要：{topic.summary}\n\n"
        f"事实素材（唯一事实来源）：\n{materials_text}\n\n"
        f"已验证的历史写作经验：\n{insights_text}"
    )


def constrained_outline_schema(materials: list[RawItem]) -> dict[str, Any]:
    """Bind outline `evidence_raw_item_ids` to the real UUIDs in `materials`."""
    schema = deepcopy(ArticleOutline.model_json_schema())
    allowed = [str(m.id) for m in materials]
    defs = schema.get("$defs", {})
    if "OutlineSection" in defs:
        evidence = defs["OutlineSection"]["properties"]["evidence_raw_item_ids"]
        if allowed:
            evidence["items"] = {"type": "string", "format": "uuid", "enum": allowed}
        else:
            evidence["maxItems"] = 0
    return schema


class WritingWorkflow:
    """Evaluator-Optimizer Writing Workflow implementing `WritingWorkflowPort`."""

    def __init__(
        self,
        *,
        provider: ModelProvider,
        model: str,
        repo: StudioRepository | None = None,
        assets: AssetLoader | None = None,
        prompt_version: str = "article_writer@v1",
        profile_version: str = "v1",
        max_repair_rounds: int = 2,
    ) -> None:
        self._provider = provider
        self._model = model
        self._repo = repo
        self._assets = assets or AssetLoader()
        self._prompt_version = prompt_version
        self._profile_version = profile_version
        self._max_repair_rounds = max_repair_rounds

    async def write(
        self,
        topic: Topic,
        platform: Platform,
        materials: list[RawItem],
    ) -> WritingExecution:
        started = time.perf_counter()

        # Step 1: Load versioned assets & active memory insights.
        base_prompt = self._assets.load_prompt(self._prompt_version)
        profile = self._assets.load_profile(platform, self._profile_version)
        insights: list[Insight] = []
        if self._repo is not None:
            insights = await self._repo.list_active_insights(
                kinds=["writing_lesson", "platform_lesson"],
                platform=platform,
                limit=5,
            )

        system = f"{base_prompt}\n\n{render_platform_brief(profile)}"
        material_context = render_material_context(topic, materials, insights)

        total_usage = Usage()
        total_cost: float | None = 0.0

        def _add(u: Usage, c: float | None) -> None:
            nonlocal total_usage, total_cost
            total_usage = total_usage + u
            total_cost = None if c is None or total_cost is None else round(total_cost + c, 8)

        # Shared conversation preserves prefix cache across Outline -> Draft -> Repair!
        messages: list[Message] = [
            UserMessage(
                content=(
                    f"{material_context}\n\n"
                    "第一步：请先规划文章大纲（ArticleOutline JSON），"
                    "给出符合平台字数上限的标题、开篇钩子以及 2–5 个递进小节，"
                    "并绑定每个小节引用的素材 ID。"
                )
            )
        ]

        # Step 2: PlanOutline
        outline_res = await complete_structured(
            self._provider,
            self._model,
            ArticleOutline,
            system=system,
            messages=messages,
            schema_override=constrained_outline_schema(materials),
            max_tokens=2048,
        )
        _add(outline_res.usage, outline_res.cost_usd)
        outline = outline_res.data
        messages.append(AssistantMessage(content=[TextBlock(text=outline.model_dump_json())]))

        # Step 3: DraftArticle (reuses full shared context!)
        hard = profile.hard_constraints
        messages.append(
            UserMessage(
                content=(
                    "第二步：请严格按照上面的大纲、事实素材和平台风格规则，写出完整的 Markdown 成稿"
                    "（ArticleDraft JSON）。\n"
                    f"务必一次性满足硬约束：标题 ≤ {hard.title_max_characters} 字，"
                    f"正文可见字符 {hard.min_characters}–{hard.max_characters} 字，"
                    f"话题标签 {hard.min_tags}–{hard.max_tags} 个。"
                )
            )
        )
        draft_res = await complete_structured(
            self._provider,
            self._model,
            ArticleDraft,
            system=system,
            messages=messages,
            max_tokens=6144,
        )
        _add(draft_res.usage, draft_res.cost_usd)
        current_draft = draft_res.data

        # Step 4: CheckConstraints + bounded TargetedRepair loop
        report = check_article_constraints(current_draft.title, current_draft.content_md, profile)
        repair_rounds = 0

        while not report.passed and repair_rounds < self._max_repair_rounds:
            repair_rounds += 1
            messages.append(
                AssistantMessage(content=[TextBlock(text=current_draft.model_dump_json())])
            )
            violation_bullets = "\n".join(f"- {v}" for v in report.violations)
            messages.append(
                UserMessage(
                    content=(
                        f"确定性约束检查未通过（第 {repair_rounds} 轮局部修复）：\n"
                        f"{violation_bullets}\n\n"
                        "请仅针对上述违规项做精准调整"
                        "（如精简/扩充段落、压缩标题或增删末尾 #标签），"
                        "保持原有事实准确性和核心结构不变，返回修订后的 ArticleDraft JSON。"
                    )
                )
            )
            repair_res = await complete_structured(
                self._provider,
                self._model,
                ArticleDraft,
                system=system,
                messages=messages,
                max_tokens=6144,
            )
            _add(repair_res.usage, repair_res.cost_usd)
            current_draft = repair_res.data
            report = check_article_constraints(
                current_draft.title, current_draft.content_md, profile
            )

        return WritingExecution(
            outline=outline,
            title=report.normalized_title,
            content_md=report.normalized_content_md,
            character_count=report.character_count,
            tag_count=report.tag_count,
            repair_rounds=repair_rounds,
            constraint_violations=list(report.violations),
            usage=total_usage,
            cost_usd=total_cost,
            latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
            prompt_version=self._prompt_version,
            profile_version=profile.full_version,
            model=self._model,
        )
