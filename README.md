# scholar-studio

基于 `scholar-runtime` 构建的 AI 内容创作 Agent 后端（六边形架构 + PostgreSQL）。

## 分层边界（为什么以后可以轻松替换成 LangGraph）

- `config/`：版本化 Prompt 模板、带分档 `anchors` 的 Rubric、带真实范文的平台 Profile（纯业务资产，零框架依赖）。
- `src/scholar_studio/domain/`：Pydantic 数据契约与抽象端口（`StudioRepository`、`TopicScoutPort`、`TopicJudgePort`）。
- `src/scholar_studio/agents/scout_tools.py`：纯 Python 业务工具函数（不知道任何 Agent 框架的存在）。
- `src/scholar_studio/agents/topic_scout.py`：薄引擎适配层（目前用 `scholar-runtime`，未来换 LangGraph 只替换这一层）。
- `src/scholar_studio/storage/`：异步 PostgreSQL（`psycopg` 连接池）+ 内存仓储（单测与离线 Eval 秒跑）。

## 快速开始

```bash
# 1. 启动 PostgreSQL 17 + pgvector
docker compose up -d

# 2. 安装依赖并跑离线测试
uv sync
uv run pytest -m "not live and not postgres" -v

# 3. 初始化表结构与信源
DATABASE_URL="postgresql://scholar:scholar_dev@127.0.0.1:5435/scholar" uv run python -m scholar_studio.cli db-init
DATABASE_URL="postgresql://scholar:scholar_dev@127.0.0.1:5435/scholar" uv run python -m scholar_studio.cli seed-sources
```
