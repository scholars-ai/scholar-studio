"""TopicJudge built directly on `scholar_runtime.eval.RubricJudgeGrader`.

Zero duplicated rubric-loading or weighted-scoring code: the exact same
anchored rubric engine that grades offline evals also powers production topic
evaluation!
"""

from __future__ import annotations

import time

from scholar_runtime import AgentOutput, EvalCase, ModelProvider, RubricJudgeGrader, Usage

from scholar_studio.assets import AssetLoader
from scholar_studio.domain.models import RawItem, Topic, TopicEvaluation
from scholar_studio.domain.ports import JudgeExecution


class RuntimeTopicJudge:
    """`TopicJudgePort` powered by anchored `RubricJudgeGrader`."""

    def __init__(
        self,
        *,
        provider: ModelProvider,
        model: str,
        assets: AssetLoader | None = None,
        rubric_version: str = "topic@v1",
    ) -> None:
        self._provider = provider
        self._model = model
        self._assets = assets or AssetLoader()
        self._rubric = self._assets.load_rubric(rubric_version)
        self._grader = RubricJudgeGrader(
            provider=provider,
            model=model,
            rubric=self._rubric,
        )

    async def evaluate(self, topic: Topic, materials: list[RawItem]) -> JudgeExecution:
        started = time.perf_counter()
        case = EvalCase(
            id=str(topic.id),
            input={
                "materials": [
                    {
                        "title": m.title,
                        "source_name": m.source_name,
                        "source_weight": m.source_weight,
                        "content": m.content[:3000],
                    }
                    for m in materials
                ]
            },
        )
        candidate = AgentOutput(
            text=f"标题：{topic.title}\n切口：{topic.angle}\n摘要：{topic.summary}",
            data={
                "title": topic.title,
                "angle": topic.angle,
                "summary": topic.summary,
                "target_platforms": list(topic.target_platforms),
            },
        )

        grade = await self._grader.grade(case, candidate)
        details = grade.details
        usage = Usage.model_validate(details.get("judge_usage") or {})
        raw_cost = details.get("judge_cost_usd")
        cost_usd = float(raw_cost) if isinstance(raw_cost, int | float) else None

        evaluation = TopicEvaluation(
            topic_id=topic.id,
            rubric_version=str(details.get("rubric_version", self._rubric.full_version)),
            judge_model=self._model,
            dimension_scores={
                str(k): float(v) for k, v in (details.get("dimension_scores") or {}).items()
            },
            dimension_reasons={
                str(k): str(v) for k, v in (details.get("dimension_reasons") or {}).items()
            },
            total_score=float(details.get("total_score", grade.score * 100.0)),
            pass_threshold=float(details.get("pass_threshold", self._rubric.pass_threshold)),
            vetoed_dimension=(
                str(details["vetoed_dimension"])
                if details.get("vetoed_dimension") is not None
                else None
            ),
            passed=grade.passed,
            rationale=grade.reason,
        )
        return JudgeExecution(
            evaluation=evaluation,
            usage=usage,
            cost_usd=cost_usd,
            latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
        )
