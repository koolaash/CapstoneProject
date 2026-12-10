"""Prompt builder, deterministic mock LLM, and grounded RAG answer pipeline."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from src.rag import retrieve

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SYSTEM_PROMPT_PATH = PROJECT_ROOT / "prompts" / "system_prompt.md"

REFUSAL_TEXT = "No policy found for this question."
MIN_SCORE = 0.30  # Calibrated: max out-of-scope=0.1381, min in-scope=0.4246


def _parse_system_prompt(path: Path = SYSTEM_PROMPT_PATH) -> dict[str, str]:
    """Load static Goal, Constraint, Format, and Example sections from markdown."""
    text = Path(path).read_text(encoding="utf-8")
    sections: dict[str, str] = {}
    current_key: str | None = None
    buffer: list[str] = []
    for line in text.splitlines():
        m = re.match(r"^## (Goal|Constraint|Format|Example)\s*$", line.strip())
        if m:
            if current_key is not None:
                sections[current_key] = "\n".join(buffer).strip()
            current_key = m.group(1)
            buffer = []
        else:
            buffer.append(line)
    if current_key is not None:
        sections[current_key] = "\n".join(buffer).strip()
    return sections


def _format_chunk(chunk: Any) -> tuple[str, str]:
    """Normalize a chunk tuple/dict into (tag, clean_text)."""
    if isinstance(chunk, dict):
        cid = str(chunk.get("chunk_id", "P00"))
        text = str(chunk.get("text", ""))
    else:
        cid = str(chunk[0])
        text = str(chunk[1])
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines and re.match(r"^##\s*P\d+\s*-", lines[0]):
        lines[0] = re.sub(r"^##\s*P\d+\s*-\s*", "", lines[0]).strip() + ":"
    clean = " ".join(lines)
    return cid, clean


def build_prompt(
    query: str,
    chunks: list[Any],
    history: list[str] | None = None,
) -> str:
    """Build a structured prompt with Goal, Context, Constraint, Format, and Example."""
    static = _parse_system_prompt()
    context_lines: list[str] = []

    if chunks:
        for chunk in chunks:
            cid, clean = _format_chunk(chunk)
            context_lines.append(f"[{cid}] {clean}")

    if history:
        for item in history:
            item_str = str(item).strip()
            if item_str:
                context_lines.append(f"[MEMORY] {item_str}")

    if not context_lines:
        context_lines.append(
            "[INSUFFICIENT_CONTEXT] No policy chunk met the minimum similarity threshold."
        )

    context_block = "\n".join(context_lines)
    return (
        f"## Goal\n{static.get('Goal', '')}\n\n"
        f"## Context\n{context_block}\n\n"
        f"## Constraint\n{static.get('Constraint', '')}\n\n"
        f"## Format\n{static.get('Format', '')}\n\n"
        f"## Example\n{static.get('Example', '')}\n\n"
        f"## Question\n{query.strip()}"
    )


def mock_llm(prompt: str) -> str:
    """Deterministically answer from the first Context chunk, or refuse if insufficient."""
    match = re.search(r"## Context\s*\n(.*?)\n## Constraint", prompt, flags=re.DOTALL)
    if not match:
        return REFUSAL_TEXT
    context_block = match.group(1).strip()
    if not context_block or "[INSUFFICIENT_CONTEXT]" in context_block:
        return REFUSAL_TEXT

    first_line = context_block.splitlines()[0].strip()
    tag_match = re.match(r"^\[(P\d+|MEMORY)\]\s*(.+)$", first_line)
    if not tag_match:
        return REFUSAL_TEXT

    tag = tag_match.group(1)
    body = tag_match.group(2).strip()
    # Strip optional title prefix ending in ":" if present, keeping clean sentence start
    body = re.sub(r"^[^:]{1,60}:\s*", "", body).strip()

    words = body.split()
    if len(words) > 75:
        body = " ".join(words[:75]).rstrip(".,;:") + "."

    return f"{body} [{tag}]"


def answer(
    query: str,
    k: int = 3,
    history: list[str] | None = None,
    min_score: float | None = None,
) -> str:
    """Retrieve top policy chunks, threshold on MIN_SCORE, and return grounded answer."""
    threshold = MIN_SCORE if min_score is None else min_score
    results = retrieve(query, k=k)
    if not results or results[0][2] < threshold:
        prompt = build_prompt(query, chunks=[], history=history)
        return mock_llm(prompt)

    prompt = build_prompt(query, chunks=results, history=history)
    return mock_llm(prompt)
