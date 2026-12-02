"""Platform-specific ArticleJudge powered by `scholar_runtime.eval.RubricJudgeGrader`."""

from __future__ import annotations

import time

from scholar_runtime import AgentOutput, EvalCase, ModelProvider, RubricJudgeGrader, Usage

from scholar_studio.assets import AssetLoader
from scholar_studio.domain.models import Article, ArticleEvaluation, Platform, RawItem, Topic
from scholar_studio.domain.ports import ArticleJudgeExecution


class RuntimeArticleJudge:
    """`ArticleJudgePort` using anchored platform rubrics (`article-{platform}@v1`)."""

    def __init__(
        self,
        *,
        provider: ModelProvider,
        model: str,
        assets: AssetLoader | None = None,
        rubric_version_tag: str = "v1",
    ) -> None:
        self._provider = provider
        self._model = model
        self._assets = assets or AssetLoader()
        self._rubric_version_tag = rubric_version_tag
        self._graders: dict[Platform, RubricJudgeGrader] = {}

    def _grader_for(self, platform: Platform) -> RubricJudgeGrader:
        if platform not in self._graders:
            rubric = self._assets.load_rubric(f"article-{platform}@{self._rubric_version_tag}")
            self._graders[platform] = RubricJudgeGrader(
                provider=self._provider,
                model=self._model,
                rubric=rubric,
            )
        return self._graders[platform]

    async def evaluate(
        self,
        article: Article,
        topic: Topic,
        materials: list[RawItem],
    ) -> ArticleJudgeExecution:
        started = time.perf_counter()
        grader = self._grader_for(article.platform)

        case = EvalCase(
            id=str(article.id),
            input={
                "platform": article.platform,
                "topic": {
                    "title": topic.title,
                    "angle": topic.angle,
                    "summary": topic.summary,
                },
                "materials": [
                    {
                        "title": m.title,
                        "source_name": m.source_name,
                        "content": m.content[:3000],
                    }
                    for m in materials
                ],
            },
        )
        candidate = AgentOutput(
            text=f"# {article.title}\n\n{article.content_md}",
            data={"platform": article.platform, "version": article.version},
        )

        grade = await grader.grade(case, candidate)
        details = grade.details
        usage = Usage.model_validate(details.get("judge_usage") or {})
        raw_cost = details.get("judge_cost_usd")
        cost_usd = float(raw_cost) if isinstance(raw_cost, int | float) else None

        evaluation = ArticleEvaluation(
            article_id=article.id,
            rubric_version=str(details.get("rubric_version", f"article-{article.platform}@v1")),
            judge_model=self._model,
            dimension_scores={
                str(k): float(v) for k, v in (details.get("dimension_scores") or {}).items()
            },
            dimension_reasons={
                str(k): str(v) for k, v in (details.get("dimension_reasons") or {}).items()
            },
            total_score=float(details.get("total_score", grade.score * 100.0)),
            pass_threshold=float(details.get("pass_threshold", 72.0)),
            vetoed_dimension=(
                str(details["vetoed_dimension"])
                if details.get("vetoed_dimension") is not None
                else None
            ),
            passed=grade.passed,
            rationale=grade.reason,
        )
        return ArticleJudgeExecution(
            evaluation=evaluation,
            usage=usage,
            cost_usd=cost_usd,
            latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
        )
