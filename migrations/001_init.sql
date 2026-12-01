-- scholar-studio minimal PostgreSQL schema (8 cohesive tables, zero workflow bloat)

create extension if not exists pgcrypto;
create extension if not exists vector;

create table if not exists schema_migrations (
    version text primary key,
    applied_at timestamptz not null default now()
);

create table if not exists sources (
    id uuid primary key default gen_random_uuid(),
    name text not null unique,
    type text not null default 'rss',
    url text not null,
    category text not null default 'news',
    role text not null default 'material' check (role in ('material', 'signal')),
    full_text_mode text not null default 'rss_description' check (full_text_mode in ('rss_description', 'fetch_page')),
    max_items integer not null default 20 check (max_items > 0),
    max_age_days integer not null default 14 check (max_age_days > 0),
    weight double precision not null default 0.7 check (weight >= 0 and weight <= 1),
    enabled boolean not null default true,
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now()
);

create table if not exists raw_items (
    id uuid primary key default gen_random_uuid(),
    source_id uuid not null references sources(id) on delete cascade,
    title text not null,
    url text,
    author text,
    content text not null,
    content_hash text not null unique,
    published_at timestamptz,
    status text not null default 'new' check (status in ('new', 'scouted', 'discarded')),
    embedding vector(1024),
    created_at timestamptz not null default now()
);
create index if not exists idx_raw_items_status_created on raw_items (status, created_at desc);

create table if not exists topics (
    id uuid primary key default gen_random_uuid(),
    title text not null,
    angle text not null,
    summary text not null,
    raw_item_ids uuid[] not null default '{}',
    target_platforms text[] not null default '{}',
    status text not null default 'candidate' check (status in ('candidate', 'approved', 'rejected', 'written')),
    latest_score double precision,
    embedding vector(1024),
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now()
);
create index if not exists idx_topics_status_created on topics (status, created_at desc);

create table if not exists topic_evaluations (
    id uuid primary key default gen_random_uuid(),
    topic_id uuid not null references topics(id) on delete cascade,
    rubric_version text not null,
    judge_model text not null,
    dimension_scores jsonb not null,
    dimension_reasons jsonb not null default '{}'::jsonb,
    total_score double precision not null,
    pass_threshold double precision not null,
    vetoed_dimension text,
    passed boolean not null,
    rationale text not null,
    created_at timestamptz not null default now()
);
create index if not exists idx_topic_evals_topic on topic_evaluations (topic_id, created_at desc);

create table if not exists articles (
    id uuid primary key default gen_random_uuid(),
    topic_id uuid not null references topics(id) on delete cascade,
    platform text not null check (platform in ('xiaohongshu', 'zhihu', 'wechat')),
    version integer not null default 1 check (version >= 1),
    title text not null,
    content_md text not null,
    status text not null default 'draft' check (status in ('draft', 'pending_review', 'approved', 'published', 'rejected')),
    latest_score double precision,
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now(),
    unique (topic_id, platform, version)
);

create table if not exists article_evaluations (
    id uuid primary key default gen_random_uuid(),
    article_id uuid not null references articles(id) on delete cascade,
    rubric_version text not null,
    judge_model text not null,
    dimension_scores jsonb not null,
    dimension_reasons jsonb not null default '{}'::jsonb,
    total_score double precision not null,
    pass_threshold double precision not null,
    vetoed_dimension text,
    passed boolean not null,
    rationale text not null,
    created_at timestamptz not null default now()
);

create table if not exists insights (
    id uuid primary key default gen_random_uuid(),
    kind text not null check (kind in ('topic_lesson', 'writing_lesson', 'platform_lesson', 'source_lesson')),
    platform text check (platform is null or platform in ('xiaohongshu', 'zhihu', 'wechat')),
    content text not null,
    evidence jsonb not null default '[]'::jsonb,
    confidence double precision not null default 0.5 check (confidence >= 0 and confidence <= 1),
    status text not null default 'candidate' check (status in ('candidate', 'active', 'retired')),
    embedding vector(1024),
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now()
);
create index if not exists idx_insights_active on insights (status, kind, confidence desc);

create table if not exists agent_runs (
    id uuid primary key default gen_random_uuid(),
    run_id text not null,
    agent_name text not null,
    prompt_version text not null,
    model text not null,
    status text not null,
    turns integer not null default 1,
    tool_calls_count integer not null default 0,
    input_tokens integer not null default 0,
    output_tokens integer not null default 0,
    cached_input_tokens integer not null default 0,
    cost_usd double precision,
    latency_ms double precision not null default 0,
    metadata jsonb not null default '{}'::jsonb,
    created_at timestamptz not null default now()
);
create index if not exists idx_agent_runs_agent_created on agent_runs (agent_name, created_at desc);
