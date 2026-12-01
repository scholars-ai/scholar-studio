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
from uuid import UUID, uuid4

from scholar_runtime import (
    AgentOutput,
    EvalCase,
    EvalDataset,
    FunctionGrader,
    GradeResult,
    JsonlTraceHook,
    ModelRouter,
    RunHook,
    ToolUsageGrader,
    format_report_markdown,
    run_eval,
)

from scholar_studio.agents import RuntimeTopicJudge, RuntimeTopicScout
from scholar_studio.assets import AssetLoader
from scholar_studio.domain.models import AgentRunRecord, RawItem, Topic
from scholar_studio.paths import evals_dir, load_dotenv
from scholar_studio.sourcing import fetch_source
from scholar_studio.storage import InMemoryRepository, PostgresRepository, apply_migrations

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
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
