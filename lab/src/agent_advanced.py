from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    DecayingFact,
    MemoryDecayPolicy,
    UserProfileStore,
    estimate_tokens,
    extract_profile_updates,
    extract_profile_updates_with_confidence,
    format_fact_answer,
    is_recall_query,
)
from model_provider import build_chat_model


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B (Advanced): within-session memory + persistent `User.md` + compact memory."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self._thread_mem_keys: dict[str, set[str]] = {}
        self.langchain_agent = None

        # Bonus B2 (opt-in deterministic decay tracking; disabled by default for core runs)
        self.decay_policy: MemoryDecayPolicy | None = None
        self.current_day: float = 0.0
        self._decay_records: dict[str, dict[str, DecayingFact]] = {}

    def _memory_key(self, user_id: str, thread_id: str) -> str:
        """Isolate per-thread compact memory across different users."""

        key = f"{user_id}::{thread_id}"
        self._thread_mem_keys.setdefault(thread_id, set()).add(key)
        return key

    def enable_memory_decay(self, policy: MemoryDecayPolicy, start_day: float = 0.0) -> None:
        """Opt-in helper for Bonus B2: attach a deterministic memory decay policy."""

        self.decay_policy = policy
        self.current_day = start_day

    def advance_day(self, days: float) -> None:
        """Advance the deterministic clock used by Bonus B2 memory decay experiments."""

        self.current_day += days

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route to deterministic offline path (core) or optional live path."""

        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        keys = self._thread_mem_keys.get(thread_id)
        if not keys:
            return self.compact_memory.compaction_count(thread_id)
        return sum(self.compact_memory.compaction_count(k) for k in keys)

    def _extract_accepted_updates(self, message: str) -> dict[str, str]:
        """Extract facts filtered by `config.confidence_threshold` (supports Bonus B1)."""

        scored = extract_profile_updates_with_confidence(message)
        threshold = float(self.config.confidence_threshold)
        return {
            key: value
            for key, (value, confidence) in scored.items()
            if confidence >= threshold
        }

    def _record_decay_updates(self, user_id: str, updates: dict[str, str]) -> None:
        if self.decay_policy is None:
            return
        user_records = self._decay_records.setdefault(user_id, {})
        for key, value in updates.items():
            prev = user_records.get(key)
            if prev is not None and prev.value == value:
                prev.last_seen_day = self.current_day
                prev.access_count += 1
            else:
                user_records[key] = DecayingFact(
                    key=key,
                    value=value,
                    last_seen_day=self.current_day,
                    access_count=1,
                )

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Deterministic advanced path: extract -> persist -> append -> measure prompt -> reply -> account."""

        mem_key = self._memory_key(user_id, thread_id)

        # 1 & 2. Extract stable facts (respecting confidence threshold) and persist to User.md.
        updates = self._extract_accepted_updates(message)
        if updates:
            self.profile_store.upsert_facts(user_id, updates)
            self._record_decay_updates(user_id, updates)

        # 3. Append user message into compact memory (triggers compaction if threshold exceeded).
        self.compact_memory.append(mem_key, "user", message)

        # 4. Measure prompt context load: User.md + summary + recent messages (current turn counted once).
        turn_prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        self.thread_prompt_tokens[thread_id] = (
            self.thread_prompt_tokens.get(thread_id, 0) + turn_prompt_tokens
        )

        # 5. Generate deterministic reply using persisted User.md + thread context.
        reply_text = self._offline_response(user_id, thread_id, message)

        # 6. Append assistant reply and update cumulative conversation token counter.
        self.compact_memory.append(mem_key, "assistant", reply_text)
        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0)
            + estimate_tokens(message)
            + estimate_tokens(reply_text)
        )

        return {
            "response": reply_text,
            "prompt_tokens": turn_prompt_tokens,
            "mode": "offline",
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Estimate prompt tokens carried into one turn: User.md + summary + recent kept messages."""

        mem_key = self._memory_key(user_id, thread_id)
        profile_text = self.profile_store.read_text(user_id)
        ctx = self.compact_memory.context(mem_key)
        summary = str(ctx["summary"])
        messages: list[dict[str, str]] = ctx["messages"]  # type: ignore[assignment]
        return (
            estimate_tokens(profile_text)
            + estimate_tokens(summary)
            + sum(estimate_tokens(m["content"]) for m in messages)
        )

    def _active_facts(self, user_id: str) -> dict[str, str]:
        """Read persisted facts from disk, optionally applying Bonus B2 decay filtering."""

        facts = self.profile_store.read_facts(user_id)
        if self.decay_policy is None:
            return facts
        user_records = self._decay_records.get(user_id)
        if not user_records:
            return facts
        active, _ = self.decay_policy.filter_active(user_records, self.current_day)
        return {k: v for k, v in facts.items() if k in active}

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """Deterministic answer grounded in persisted `User.md` (survives instance restart)."""

        if is_recall_query(message):
            facts = self._active_facts(user_id)
            # Supplement from within-thread compact context only if a field is absent in User.md.
            if not facts:
                mem_key = self._memory_key(user_id, thread_id)
                ctx = self.compact_memory.context(mem_key)
                summary = str(ctx["summary"])
                if summary:
                    facts.update(extract_profile_updates(summary))
            return format_fact_answer(
                message,
                facts,
                empty_reply="Mình chưa có thông tin đó trong hồ sơ lưu trữ.",
            )

        updates = self._extract_accepted_updates(message)
        if updates:
            return "Đã cập nhật hồ sơ cá nhân của bạn."
        return "Đã ghi nhận thông tin trong phiên hiện tại."

    def _maybe_build_langchain_agent(self):
        """Optional live mode helper (not used during mandatory offline checks)."""

        return build_chat_model(self.config.model)
