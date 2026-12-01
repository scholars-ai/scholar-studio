"""Thin scholar-runtime adapter for TopicScout implementing `TopicScoutPort`.

Why this is genuinely an Agent (unlike the old single-shot JSON filler):
1. Receives a compact digest of candidate materials (never blowing context with
   200KB raw dumps) + real tools from `scout_tools.py`.
2. Runs an async multi-turn `run_agent` loop where the LLM proactively checks
   recent topics for duplicates, reads full articles on demand, and consults
   memory insights.
3. Synthesizes a validated, schema-constrained `TopicScoutOutput` referencing
   only real batch `raw_item_ids`, explicitly allowing `topics=[]` for noise.

To swap to LangGraph later: create `LangGraphTopicScout` implementing
`TopicScoutPort` using the exact same `scout_tools.py` and `config/prompts/`.
"""

from __future__ import annotations

import json
import time
from copy import deepcopy
from typing import Any
from uuid import UUID

from scholar_runtime import (
    ContextBudget,
    ModelProvider,
    RunHook,
    Tool,
    Usage,
    complete_structured,
    run_agent,
)

from scholar_studio.agents.scout_tools import (
    ListInsightsArgs,
    ReadRawItemArgs,
    SearchRecentTopicsArgs,
    list_active_topic_insights,
    read_raw_item_detail,
    search_recent_topics,
)
from scholar_studio.assets import AssetLoader
from scholar_studio.domain.models import RawItem, TopicScoutOutput
from scholar_studio.domain.ports import ScoutExecution, StudioRepository

EXCERPT_CHARS = 400


def build_batch_digest(items: list[RawItem]) -> str:
    """Compact digest sent to the research loop; full text is fetched via tool."""
    entries = [
        {
            "raw_item_id": str(item.id),
            "title": item.title,
            "source_name": item.source_name,
            "source_weight": item.source_weight,
            "published_at": item.published_at.isoformat() if item.published_at else None,
            "excerpt": item.content[:EXCERPT_CHARS],
            "total_chars": len(item.content),
        }
        for item in items
    ]
    return json.dumps(entries, ensure_ascii=False, indent=2)


def constrained_scout_schema(items: list[RawItem]) -> dict[str, Any]:
    """Constrain `raw_item_ids` in JSON Schema to the exact UUIDs in this batch."""
    schema = deepcopy(TopicScoutOutput.model_json_schema())
    allowed = [str(item.id) for item in items]
    defs = schema.get("$defs", {})
    if "TopicDraft" in defs:
        defs["TopicDraft"]["properties"]["raw_item_ids"]["items"] = {
            "type": "string",
            "format": "uuid",
            "enum": allowed,
        }
    if "DiscardedMaterial" in defs:
        defs["DiscardedMaterial"]["properties"]["raw_item_id"] = {
            "type": "string",
            "format": "uuid",
            "enum": allowed,
        }
    return schema


def sanitize_scout_output(output: TopicScoutOutput, items: list[RawItem]) -> TopicScoutOutput:
    """Deduplicate and enforce strict batch lineage on every topic draft."""
    allowed: set[UUID] = {item.id for item in items}
    cleaned_topics = []
    for draft in output.topics:
        seen: list[UUID] = []
        for rid in draft.raw_item_ids:
            if rid not in allowed:
                raise ValueError(f"TopicDraft references unknown raw_item_id: {rid}")
            if rid not in seen:
                seen.append(rid)
        cleaned_topics.append(draft.model_copy(update={"raw_item_ids": seen}))
    return output.model_copy(update={"topics": cleaned_topics})


class RuntimeTopicScout:
    """`TopicScoutPort` powered by `scholar_runtime.run_agent` + `complete_structured`."""

    def __init__(
        self,
        *,
        provider: ModelProvider,
        model: str,
        repo: StudioRepository,
        assets: AssetLoader | None = None,
        prompt_version: str = "topic_scout@v1",
        max_turns: int = 6,
        hooks: list[RunHook] | None = None,
    ) -> None:
        self._provider = provider
        self._model = model
        self._repo = repo
        self._assets = assets or AssetLoader()
        self._prompt_version = prompt_version
        self._max_turns = max_turns
        self._hooks = hooks

    async def scout(self, items: list[RawItem]) -> ScoutExecution:
        if not items:
            return ScoutExecution(
                output=TopicScoutOutput(),
                usage=Usage(),
                cost_usd=0.0,
                latency_ms=0.0,
                turns=0,
                prompt_version=self._prompt_version,
                model=self._model,
            )

        started = time.perf_counter()
        system_prompt = self._assets.load_prompt(self._prompt_version)
        items_by_id = {item.id: item for item in items}

        tools = [
            Tool.from_pydantic(
                name="search_recent_topics",
                description="检索近期已立项或已发布的选题，用于去重和避免换皮重复。",
                args_model=SearchRecentTopicsArgs,
                handler=lambda a: search_recent_topics(self._repo, a),
            ),
            Tool.from_pydantic(
                name="read_raw_item_detail",
                description="按 raw_item_id 读取某条候选素材的完整正文内容。",
                args_model=ReadRawItemArgs,
                handler=lambda a: read_raw_item_detail(items_by_id, a),
            ),
            Tool.from_pydantic(
                name="list_active_insights",
                description="读取已生效的历史选题经验记忆，作为筛选切口的参考。",
                args_model=ListInsightsArgs,
                handler=lambda a: list_active_topic_insights(self._repo, a),
            ),
        ]

        user_prompt = (
            "以下是一批新采集的候选素材摘要。请先调用工具检查近期重复选题、按需阅读正文和经验记忆，"
            "然后给出你的调研分析：哪些素材值得立项（含中文标题、锋利切口、目标平台），"
            "哪些应该丢弃及原因。\n\n"
            f"{build_batch_digest(items)}"
        )

        # Phase 1: Real multi-turn tool-using research loop.
        run_result = await run_agent(
            self._provider,
            self._model,
            system=system_prompt,
            user_prompt=user_prompt,
            tools=tools,
            max_turns=self._max_turns,
            context_budget=ContextBudget(max_chars=80_000, keep_recent_groups=3),
            hooks=self._hooks,
        )

        # Phase 2: Distill verified research conclusions into strict TopicScoutOutput.
        allowed_ids = ", ".join(str(item.id) for item in items)
        structured = await complete_structured(
            self._provider,
            self._model,
            TopicScoutOutput,
            system=(
                "你是结构化整理器。严格依据前面的调研结论输出 TopicScoutOutput JSON。\n"
                f"所有 raw_item_ids / raw_item_id 只能从以下列表中选择：{allowed_ids}。\n"
                "如果调研结论认为没有值得立项的选题，请输出 topics: [] "
                "并在 discarded 中列出被丢弃素材。"
            ),
            user_prompt=(
                f"原始素材摘要：\n{build_batch_digest(items)}\n\n"
                f"TopicScout 调研结论：\n{run_result.final_text}"
            ),
            schema_override=constrained_scout_schema(items),
            temperature=0.0,
        )

        output = sanitize_scout_output(structured.data, items)
        total_usage = run_result.usage + structured.usage
        total_cost: float | None = None
        if run_result.cost_usd is not None and structured.cost_usd is not None:
            total_cost = round(run_result.cost_usd + structured.cost_usd, 8)
        called_tools = [
            str(e.data.get("tool_name", ""))
            for e in run_result.events
            if e.kind == "tool_end" and e.data.get("tool_name")
        ]

        return ScoutExecution(
            output=output,
            usage=total_usage,
            cost_usd=total_cost,
            latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
            turns=run_result.turns + structured.attempts,
            tool_calls=called_tools,
            run_id=run_result.run_id,
            prompt_version=self._prompt_version,
            model=self._model,
        )
