"""Pure Python deterministic platform constraint checks (zero LLM calls)."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from scholar_studio.domain.models import PlatformProfile

_MARKDOWN_SYNTAX = re.compile(r"[`*_>#\[\]()!|~-]")
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_URL = re.compile(r"https?://\S+")
# Matches hashtags like `#AI开发` or `#DeepSeek-V4` without matching Markdown `# Heading`.
_HASHTAG = re.compile(r"(?<![\w#])#([\w\u3400-\u9fff-]+)")


@dataclass(frozen=True, slots=True)
class ConstraintReport:
    normalized_title: str
    normalized_content_md: str
    character_count: int
    tag_count: int
    violations: list[str]

    @property
    def passed(self) -> bool:
        return len(self.violations) == 0


def visible_character_count(markdown: str) -> int:
    """Count visible non-whitespace characters excluding URLs, comments, and syntax."""
    no_comments = _HTML_COMMENT.sub("", markdown)
    no_urls = _URL.sub("", no_comments)
    stripped = _MARKDOWN_SYNTAX.sub("", no_urls)
    return len(re.sub(r"\s+", "", stripped))


def count_hashtags(markdown: str) -> int:
    return len(_HASHTAG.findall(markdown))


def title_effective_length(title: str) -> int:
    """Chinese social-platform title length: non-ASCII = 1, ASCII = 0.5 (ceil)."""
    weight = sum(0.5 if ord(ch) < 128 else 1.0 for ch in title)
    return math.ceil(weight)


def check_article_constraints(
    title: str,
    content_md: str,
    profile: PlatformProfile,
) -> ConstraintReport:
    """Normalize Markdown and verify all deterministic platform hard constraints."""
    norm_title = re.sub(r"^#+\s*", "", title.strip()).strip()
    norm_content = content_md.replace("\r\n", "\n").strip() + "\n"

    chars = visible_character_count(norm_content)
    tags = count_hashtags(norm_content)
    title_len = title_effective_length(norm_title)
    hard = profile.hard_constraints

    violations: list[str] = []
    if not norm_title:
        violations.append("标题不能为空")
    elif title_len > hard.title_max_characters:
        violations.append(
            f"标题当前等效 {title_len} 字，超过平台上限 {hard.title_max_characters} 字"
        )

    if chars < hard.min_characters:
        violations.append(f"正文可见字符当前 {chars} 字，低于下限 {hard.min_characters} 字")
    elif chars > hard.max_characters:
        violations.append(f"正文可见字符当前 {chars} 字，超过上限 {hard.max_characters} 字")

    if tags < hard.min_tags or tags > hard.max_tags:
        violations.append(
            f"话题标签当前 {tags} 个，要求 {hard.min_tags}–{hard.max_tags} 个"
        )

    return ConstraintReport(
        normalized_title=norm_title,
        normalized_content_md=norm_content,
        character_count=chars,
        tag_count=tags,
        violations=violations,
    )
