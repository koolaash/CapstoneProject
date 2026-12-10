"""Conversation buffer, key-facts store, vector memory, and context-window guard."""

from __future__ import annotations

import re
from typing import Any

from src.rag import cosine_sim, embed_texts

MAX_CONTEXT_TOKENS = 150

_NAME_STOPWORDS = {
    "asking",
    "calling",
    "wondering",
    "trying",
    "having",
    "getting",
    "looking",
    "writing",
    "still",
    "not",
    "very",
    "so",
    "here",
    "there",
    "late",
    "a",
    "an",
    "the",
    "from",
    "in",
    "on",
    "at",
}

_CITY_STOPWORDS = {
    "the",
    "my",
    "a",
    "an",
    "this",
    "that",
    "earlier",
    "before",
    "account",
    "order",
    "app",
    "restaurant",
}


class Memory:
    """Session memory combining a bounded buffer, key facts, and vector turn recall."""

    def __init__(self, max_context_tokens: int = MAX_CONTEXT_TOKENS) -> None:
        self.max_context_tokens = max_context_tokens
        self.buffer: list[dict[str, str]] = []
        self.key_facts: dict[str, Any] = {}
        self.vector_memory: list[dict[str, Any]] = []
        self.turn_count: int = 0

    def get_fact(self, key: str, default: Any = None) -> Any:
        """Read a key fact safely using .get(key, default)."""
        return self.key_facts.get(key, default)

    def _update_key_facts(self, text: str) -> None:
        """Extract name, city, and last order_id from a user turn."""
        name_match = re.search(
            r"\b(?:my name is|i am)\s+([A-Za-z]+)\b", text, flags=re.IGNORECASE
        )
        if name_match:
            candidate = name_match.group(1)
            if candidate.lower() not in _NAME_STOPWORDS:
                self.key_facts["name"] = candidate

        city_match = re.search(r"\bfrom\s+([A-Za-z]+)\b", text, flags=re.IGNORECASE)
        if city_match:
            candidate = city_match.group(1)
            if candidate.lower() not in _CITY_STOPWORDS:
                self.key_facts["city"] = candidate

        order_matches = re.findall(r"\b(ORD\d{6})\b", text)
        if order_matches:
            self.key_facts["order_id"] = order_matches[-1]

    def add_turn(self, role: str, text: str) -> None:
        """Append a turn to the buffer; for user turns, update key facts and vector memory."""
        if role not in ("user", "AI"):
            raise ValueError(f"Invalid role {role!r}; expected 'user' or 'AI'.")
        clean = text.strip()
        self.buffer.append({"role": role, "text": clean})

        if role == "user":
            self.turn_count += 1
            self._update_key_facts(clean)
            vec = embed_texts([clean])[0]
            self.vector_memory.append(
                {
                    "turn": self.turn_count,
                    "text": clean,
                    "embedding": vec,
                }
            )

    def recall(
        self,
        query: str,
        k: int = 2,
        max_turn: int | None = None,
    ) -> list[dict[str, Any]]:
        """Return top-k most similar past user turns by cosine similarity."""
        if not query or not query.strip() or not self.vector_memory:
            return []

        candidates = [
            item
            for item in self.vector_memory
            if max_turn is None or item["turn"] <= max_turn
        ]
        if not candidates:
            return []

        query_vec = embed_texts([query.strip()])[0]
        scored: list[dict[str, Any]] = []
        for item in candidates:
            score = cosine_sim(query_vec, item["embedding"])
            scored.append(
                {
                    "turn": int(item["turn"]),
                    "text": str(item["text"]),
                    "score": round(float(score), 6),
                }
            )
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:k]

    @staticmethod
    def count_tokens(text: str) -> int:
        """Count whitespace-separated words."""
        return len(text.split())

    def buffer_token_count(self, turns: list[dict[str, str]] | None = None) -> int:
        """Count total whitespace-separated words across the given turns (or full buffer)."""
        target = self.buffer if turns is None else turns
        return sum(self.count_tokens(f"{t['role']}: {t['text']}") for t in target)

    def history_for_prompt(self) -> list[str]:
        """Return most recent turns fitting within max_context_tokens (150 words)."""
        selected: list[str] = []
        total_tokens = 0

        for turn in reversed(self.buffer):
            formatted = f"{turn['role']}: {turn['text']}"
            turn_tokens = self.count_tokens(formatted)
            if total_tokens + turn_tokens > self.max_context_tokens:
                break
            selected.append(formatted)
            total_tokens += turn_tokens

        selected.reverse()
        return selected

    def dropped_older_turns(self) -> bool:
        """Return True if at least one older turn was dropped by the context-window guard."""
        return len(self.history_for_prompt()) < len(self.buffer)
