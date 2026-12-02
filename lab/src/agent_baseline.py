from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    estimate_tokens,
    extract_profile_updates,
    format_fact_answer,
    is_recall_query,
)
from model_provider import build_chat_model


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A (Baseline): within-session memory only, no persistent `User.md`, no compaction."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Return deterministic offline response and update per-thread token accounting.

        `user_id` is accepted by the shared agent interface, but Baseline strictly scopes
        memory to `thread_id` and never persists or shares facts across threads.
        """

        del user_id  # Baseline intentionally has no cross-thread user memory.
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        """Return cumulative conversation tokens (user + assistant) for one thread."""

        session = self.sessions.get(thread_id)
        return session.token_usage if session is not None else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        """Return cumulative prompt context tokens processed across all turns of one thread."""

        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session is not None else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _extract_thread_facts(self, messages: list[dict[str, str]]) -> dict[str, str]:
        """Extract facts strictly from prior user messages in the current thread only."""

        facts: dict[str, str] = {}
        for msg in messages:
            if msg.get("role") != "user":
                continue
            updates = extract_profile_updates(msg.get("content", ""))
            facts.update(updates)
        return facts

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        """Deterministic offline baseline using only current-thread message history."""

        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        # Baseline feeds the full uncompacted thread history (including current user turn once).
        turn_prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)
        session.prompt_tokens_processed += turn_prompt_tokens

        if is_recall_query(message):
            thread_facts = self._extract_thread_facts(session.messages[:-1])
            reply_text = format_fact_answer(
                message,
                thread_facts,
                empty_reply="Mình chưa có thông tin đó trong phiên hiện tại.",
            )
        else:
            reply_text = "Mình đã ghi nhận nội dung trong phiên hiện tại."

        session.messages.append({"role": "assistant", "content": reply_text})
        session.token_usage += estimate_tokens(message) + estimate_tokens(reply_text)
        return {
            "response": reply_text,
            "prompt_tokens": turn_prompt_tokens,
            "mode": "offline",
        }

    def _maybe_build_langchain_agent(self):
        """Optional live mode helper (not used during mandatory offline checks)."""

        return build_chat_model(self.config.model)
