"""Clean async CLI for scholar-studio Stage 4A workflows and offline evals.

Usage:
    uv run python -m scholar_studio.cli db-init
    uv run python -m scholar_studio.cli seed-sources
    uv run python -m scholar_studio.cli fetch
    uv run python -m scholar_studio.cli scout --limit 10
    uv run python -m scholar_studio.cli eval-topics --experiment deepseek-v1
"""

from __future__ import annotations

import argparse
import asyncio
import os
import re
from pathlib import Path
from typing import cast
from uuid import UUID, uuid4

from scholar_runtime import (
    AgentOutput,
    EvalCase,
    EvalDataset,
    EvalReport,
    FunctionGrader,
    GradeResult,
    JsonlTraceHook,
    ModelRouter,
    RubricJudgeGrader,
    RunHook,
    ToolUsageGrader,
    compare_reports,
    format_comparison_markdown,
    format_report_markdown,
    run_eval,
)

from scholar_studio.agents import RuntimeArticleJudge, RuntimeTopicJudge, RuntimeTopicScout
from scholar_studio.assets import AssetLoader
from scholar_studio.domain.models import AgentRunRecord, Article, Platform, RawItem, Topic
from scholar_studio.paths import evals_dir, load_dotenv
from scholar_studio.sourcing import fetch_source
from scholar_studio.storage import InMemoryRepository, PostgresRepository, apply_migrations
from scholar_studio.workflows import WritingWorkflow

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def _require_dsn() -> str:
    dsn = os.environ.get("DATABASE_URL", "").strip()
    if not dsn:
        raise SystemExit("DATABASE_URL is required (see .env.example)")
    return dsn


async def cmd_db_init() -> int:
    applied = await apply_migrations(_require_dsn())
    print(f"migrations applied: {applied or ['(already up to date)']}")
    return 0


async def cmd_seed_sources() -> int:
    assets = AssetLoader()
    configs = assets.load_sources()
    async with PostgresRepository.from_dsn(_require_dsn()) as repo:
        for cfg in configs:
            await repo.upsert_source(cfg)
        all_sources = await repo.list_sources(enabled_only=False)
    print(f"seeded {len(configs)} sources; DB total={len(all_sources)}")
    return 0


async def cmd_fetch() -> int:
    async with PostgresRepository.from_dsn(_require_dsn()) as repo:
        sources = await repo.list_sources(enabled_only=True)
        for src in sources:
            try:
                stats = await fetch_source(src, repo)
                print(
                    f"  {src.name:30} fetched={stats.fetched:2} inserted={stats.inserted:2} "
                    f"dup={stats.duplicates:2} old={stats.too_old:2} fail={stats.failed:2}"
                )
            except Exception as exc:  # noqa: BLE001
                print(f"  {src.name:30} FAILED: {exc}")
    return 0


async def cmd_scout(limit: int, trace_path: str | None) -> int:
    assets = AssetLoader()
    hooks: list[RunHook] | None = [JsonlTraceHook(Path(trace_path))] if trace_path else None
    async with (
        PostgresRepository.from_dsn(_require_dsn()) as repo,
        ModelRouter.from_yaml(assets.routing_path()) as router,
    ):
        items = await repo.list_raw_items(status="new", limit=limit)
        if not items:
            print("no new raw_items to scout")
            return 0

        scout_provider, scout_model = router.resolve_task("topic_scout")
        judge_provider, judge_model = router.resolve_task("topic_judge")
        scout = RuntimeTopicScout(
            provider=scout_provider,
            model=scout_model,
            repo=repo,
            assets=assets,
            hooks=hooks,
        )
        judge = RuntimeTopicJudge(provider=judge_provider, model=judge_model, assets=assets)

        res = await scout.scout(items)
        await repo.record_agent_run(
            AgentRunRecord(
                run_id=res.run_id,
                agent_name="topic_scout",
                prompt_version=res.prompt_version,
                model=res.model,
                status="completed",
                turns=res.turns,
                tool_calls_count=len(res.tool_calls),
                input_tokens=res.usage.input_tokens,
                output_tokens=res.usage.output_tokens,
                cached_input_tokens=res.usage.cached_input_tokens,
                cost_usd=res.cost_usd,
                latency_ms=res.latency_ms,
                metadata={"tool_calls": res.tool_calls, "topics": len(res.output.topics)},
            )
        )
        items_by_id = {item.id: item for item in items}

        for draft in res.output.topics:
            topic = await repo.create_topic(
                Topic(
                    title=draft.title,
                    angle=draft.angle,
                    summary=draft.summary,
                    raw_item_ids=draft.raw_item_ids,
                    target_platforms=draft.target_platforms,
                )
            )
            materials = [items_by_id[rid] for rid in draft.raw_item_ids if rid in items_by_id]
            verdict = await judge.evaluate(topic, materials)
            await repo.save_topic_evaluation(verdict.evaluation)
            await repo.update_topic_score_and_status(
                topic.id,
                status="approved" if verdict.evaluation.passed else "rejected",
                latest_score=verdict.evaluation.total_score,
            )
            mark = "PASS" if verdict.evaluation.passed else "REJECT"
            print(f"[{mark} {verdict.evaluation.total_score:5.1f}] {topic.title}")

        await repo.update_raw_items_status([item.id for item in items], "scouted")
        print(
            f"done: items={len(items)} topics={len(res.output.topics)} "
            f"discarded={len(res.output.discarded)} tools={res.tool_calls} cost=${res.cost_usd}"
        )
    return 0


async def cmd_eval_topics(experiment: str, dataset_file: str | None) -> int:
    """Run the offline Golden Eval suite on RuntimeTopicScout (no Postgres needed)."""
    assets = AssetLoader()
    ds_path = Path(dataset_file) if dataset_file else evals_dir() / "topic_golden.v1.yaml"
    dataset = EvalDataset.from_yaml(ds_path)

    async with ModelRouter.from_yaml(assets.routing_path()) as router:
        provider, model = router.resolve_task("topic_scout")

        async def runner(case: EvalCase) -> AgentOutput:
            repo = InMemoryRepository()
            for t in case.input.get("recent_topics", []):
                await repo.create_topic(
                    Topic(
                        title=str(t["title"]),
                        angle=str(t.get("angle", "")),
                        summary=str(t.get("summary", t["title"])),
                    )
                )
            source_id = uuid4()
            raw_items = [
                RawItem(
                    id=UUID(str(r["id"])),
                    source_id=source_id,
                    source_name=str(r.get("source_name", "feed")),
                    title=str(r["title"]),
                    url=r.get("url"),
                    content=str(r["content"]),
                    content_hash=f"eval:{r['id']}",
                )
                for r in case.input.get("raw_items", [])
            ]
            scout = RuntimeTopicScout(provider=provider, model=model, repo=repo, assets=assets)
            res = await scout.scout(raw_items)
            return AgentOutput(
                text=res.output.model_dump_json(),
                data=res.output.model_dump(mode="json"),
                usage=res.usage,
                cost_usd=res.cost_usd,
                latency_ms=res.latency_ms,
                turns=res.turns,
                tool_calls=res.tool_calls,
            )

        def check_topic_count(case: EvalCase, out: AgentOutput) -> GradeResult:
            topics = (out.data or {}).get("topics", [])
            min_n = int(case.expected.get("expect_min_topics", 0))
            max_n = int(case.expected.get("expect_max_topics", 5))
            ok = min_n <= len(topics) <= max_n
            if ok and case.expected.get("must_be_chinese") and topics:
                ok = all(_CJK_RE.search(str(t.get("title", ""))) is not None for t in topics)
            return GradeResult(
                grader_name="topic_selection_policy",
                score=1.0 if ok else 0.0,
                passed=ok,
                reason=f"got {len(topics)} topics (expected {min_n}..{max_n})",
            )

        report = await run_eval(
            dataset,
            runner,
            [ToolUsageGrader(), FunctionGrader("topic_selection_policy", check_topic_count)],
            experiment_name=experiment,
            max_concurrency=2,
        )
        print(format_report_markdown(report))
        out_path = evals_dir() / "reports" / f"{experiment}.json"
        report.save_json(out_path)
        print(f"\nReport saved: {out_path}")
    return 0


async def cmd_write(limit: int, platform_filter: str | None) -> int:
    """Run WritingWorkflow + ArticleJudge on approved topics from PostgreSQL."""
    assets = AssetLoader()
    async with (
        PostgresRepository.from_dsn(_require_dsn()) as repo,
        ModelRouter.from_yaml(assets.routing_path()) as router,
    ):
        topics = await repo.list_topics(status="approved", limit=limit)
        if not topics:
            print("no approved topics ready for writing")
            return 0

        writer_provider, writer_model = router.resolve_task("article_writer")
        judge_provider, judge_model = router.resolve_task("article_judge")
        workflow = WritingWorkflow(
            provider=writer_provider, model=writer_model, repo=repo, assets=assets
        )
        judge = RuntimeArticleJudge(provider=judge_provider, model=judge_model, assets=assets)

        for topic in topics:
            materials = await repo.list_raw_items_by_ids(topic.raw_item_ids)
            platforms: list[Platform] = list(topic.target_platforms) or ["zhihu"]
            if platform_filter:
                platforms = [p for p in platforms if p == platform_filter]
            for platform in platforms:
                res = await workflow.write(topic, platform, materials)
                version = await repo.next_article_version(topic.id, platform)
                article = await repo.create_article(
                    Article(
                        topic_id=topic.id,
                        platform=platform,
                        version=version,
                        title=res.title,
                        content_md=res.content_md,
                    )
                )
                verdict = await judge.evaluate(article, topic, materials)
                await repo.save_article_evaluation(verdict.evaluation)
                await repo.update_article_score_and_status(
                    article.id,
                    status="pending_review" if verdict.evaluation.passed else "rejected",
                    latest_score=verdict.evaluation.total_score,
                )
                await repo.record_agent_run(
                    AgentRunRecord(
                        run_id=str(article.id),
                        agent_name="writing_workflow",
                        prompt_version=res.prompt_version,
                        model=res.model,
                        status="completed",
                        turns=2 + res.repair_rounds,
                        input_tokens=res.usage.input_tokens,
                        output_tokens=res.usage.output_tokens,
                        cached_input_tokens=res.usage.cached_input_tokens,
                        cost_usd=res.cost_usd,
                        latency_ms=res.latency_ms,
                        metadata={
                            "platform": platform,
                            "chars": res.character_count,
                            "tags": res.tag_count,
                            "repair_rounds": res.repair_rounds,
                            "violations": res.constraint_violations,
                        },
                    )
                )
                mark = "REVIEW" if verdict.evaluation.passed else "REJECT"
                print(
                    f"[{mark} {verdict.evaluation.total_score:5.1f}] ({platform} v{version}) "
                    f"{article.title} | chars={res.character_count} "
                    f"repairs={res.repair_rounds} cost=${res.cost_usd}"
                )
            await repo.update_topic_score_and_status(
                topic.id, status="written", latest_score=topic.latest_score or 0.0
            )
    return 0


async def cmd_eval_writing(
    experiment: str, dataset_file: str | None, platform_tag: str | None
) -> int:
    """Run offline Golden Eval suite on WritingWorkflow (code constraints + anchored rubric)."""
    assets = AssetLoader()
    ds_path = Path(dataset_file) if dataset_file else evals_dir() / "writing_golden.v1.yaml"
    dataset = EvalDataset.from_yaml(ds_path)

    async with ModelRouter.from_yaml(assets.routing_path()) as router:
        writer_provider, writer_model = router.resolve_task("article_writer")
        judge_provider, judge_model = router.resolve_task("article_judge")
        workflow = WritingWorkflow(provider=writer_provider, model=writer_model, assets=assets)
        rubric_graders: dict[Platform, RubricJudgeGrader] = {
            p: RubricJudgeGrader(
                provider=judge_provider,
                model=judge_model,
                rubric=assets.load_rubric(f"article-{p}@v1"),
                name="platform_rubric",
            )
            for p in cast(tuple[Platform, ...], ("xiaohongshu", "zhihu", "wechat"))
        }

        async def runner(case: EvalCase) -> AgentOutput:
            platform = cast(Platform, str(case.input["platform"]))
            t_in = case.input["topic"]
            src_id = uuid4()
            materials = [
                RawItem(
                    id=UUID(str(m["id"])),
                    source_id=src_id,
                    source_name=str(m.get("source_name", "source")),
                    title=str(m["title"]),
                    content=str(m["content"]),
                    content_hash=f"eval:{m['id']}",
                )
                for m in case.input.get("materials", [])
            ]
            topic = Topic(
                title=str(t_in["title"]),
                angle=str(t_in["angle"]),
                summary=str(t_in["summary"]),
                raw_item_ids=[m.id for m in materials],
                target_platforms=[platform],
            )
            res = await workflow.write(topic, platform, materials)
            return AgentOutput(
                text=f"# {res.title}\n\n{res.content_md}",
                data={
                    "platform": platform,
                    "title": res.title,
                    "character_count": res.character_count,
                    "tag_count": res.tag_count,
                    "repair_rounds": res.repair_rounds,
                    "constraint_violations": res.constraint_violations,
                },
                usage=res.usage,
                cost_usd=res.cost_usd,
                latency_ms=res.latency_ms,
                turns=2 + res.repair_rounds,
            )

        def check_constraints(_case: EvalCase, out: AgentOutput) -> GradeResult:
            violations = list((out.data or {}).get("constraint_violations") or [])
            ok = len(violations) == 0
            return GradeResult(
                grader_name="hard_constraints",
                score=1.0 if ok else 0.0,
                passed=ok,
                reason="all platform constraints met" if ok else "; ".join(violations),
            )

        async def grade_platform_rubric(case: EvalCase, out: AgentOutput) -> GradeResult:
            platform = cast(Platform, str(case.input["platform"]))
            return await rubric_graders[platform].grade(case, out)

        report = await run_eval(
            dataset,
            runner,
            [
                FunctionGrader("hard_constraints", check_constraints),
                FunctionGrader("platform_rubric", grade_platform_rubric),
            ],
            experiment_name=experiment,
            max_concurrency=2,
            tags=[platform_tag] if platform_tag else None,
        )
        print(format_report_markdown(report))
        out_path = evals_dir() / "reports" / f"{experiment}.json"
        report.save_json(out_path)
        print(f"\nReport saved: {out_path}")
    return 0


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(prog="scholar_studio.cli")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("db-init", help="Apply PostgreSQL SQL migrations")
    sub.add_parser("seed-sources", help="Upsert config/sources.yaml into Postgres")
    sub.add_parser("fetch", help="Fetch all enabled RSS sources")

    p_scout = sub.add_parser("scout", help="Run TopicScout + TopicJudge on new raw_items")
    p_scout.add_argument("--limit", type=int, default=10)
    p_scout.add_argument("--trace", type=str, default=None)

    p_eval = sub.add_parser("eval-topics", help="Run offline Golden Eval suite on TopicScout")
    p_eval.add_argument("--experiment", type=str, default="deepseek-topic-v1")
    p_eval.add_argument("--dataset", type=str, default=None)

    p_write = sub.add_parser("write", help="Run WritingWorkflow + ArticleJudge on approved topics")
    p_write.add_argument("--limit", type=int, default=2)
    p_write.add_argument("--platform", type=str, default=None)

    p_eval_w = sub.add_parser("eval-writing", help="Run offline Golden Eval on WritingWorkflow")
    p_eval_w.add_argument("--experiment", type=str, default="deepseek-writing-v1")
    p_eval_w.add_argument("--dataset", type=str, default=None)
    p_eval_w.add_argument("--platform", type=str, default=None)

    p_cmp = sub.add_parser("eval-compare", help="Diff two saved EvalReport JSON files")
    p_cmp.add_argument("baseline", type=str, help="Baseline report JSON path")
    p_cmp.add_argument("candidate", type=str, help="Candidate report JSON path")

    args = parser.parse_args()
    if args.cmd == "db-init":
        return asyncio.run(cmd_db_init())
    if args.cmd == "seed-sources":
        return asyncio.run(cmd_seed_sources())
    if args.cmd == "fetch":
        return asyncio.run(cmd_fetch())
    if args.cmd == "scout":
        return asyncio.run(cmd_scout(args.limit, args.trace))
    if args.cmd == "eval-topics":
        return asyncio.run(cmd_eval_topics(args.experiment, args.dataset))
    if args.cmd == "write":
        return asyncio.run(cmd_write(args.limit, args.platform))
    if args.cmd == "eval-writing":
        return asyncio.run(cmd_eval_writing(args.experiment, args.dataset, args.platform))
    if args.cmd == "eval-compare":
        base = EvalReport.load_json(Path(args.baseline))
        cand = EvalReport.load_json(Path(args.candidate))
        print(format_comparison_markdown(compare_reports(base, cand)))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
