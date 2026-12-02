from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
import tempfile
from typing import Any
import unicodedata

from tabulate import tabulate

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import LabConfig, load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read JSON conversations from disk using UTF-8."""

    return json.loads(path.read_text(encoding="utf-8"))


def recall_points(answer: str, expected: list[str]) -> float:
    """Return 1.0 if all expected facts match, 0.5 if partial, 0.0 if none or empty expected."""

    if not expected:
        return 0.0
    norm_answer = _norm(answer)
    hits = sum(1 for item in expected if _norm(item) in norm_answer)
    if hits == len(expected):
        return 1.0
    if hits > 0:
        return 0.5
    return 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Transparent deterministic quality heuristic in [0.0, 5.0] for offline mode.

    Formula:
    - Empty answer -> 0.0
    - Fact coverage (0..3.0): 3.0 * (matched_expected / len(expected)) if expected else 0.0
    - Substantive directness (0..1.0): 0.5 for honest refusal when no facts matched; 1.0 for
      direct non-refusal answer with >= 2 words; 0.5 otherwise.
    - Conciseness/readability (0..1.0): 1.0 if 10 <= len(answer) <= 350 chars; 0.5 otherwise.
    """

    cleaned = unicodedata.normalize("NFC", answer or "").strip()
    if not cleaned:
        return 0.0

    norm_answer = cleaned.casefold()
    if expected:
        hits = sum(1 for item in expected if _norm(item) in norm_answer)
        coverage = 3.0 * (hits / len(expected))
    else:
        hits = 0
        coverage = 0.0

    is_refusal = any(
        phrase in norm_answer
        for phrase in ("chưa có thông tin", "không biết", "không nhớ", "chưa nhớ")
    )
    if is_refusal and hits == 0:
        directness = 0.5
    elif not is_refusal and len(cleaned.split()) >= 2:
        directness = 1.0
    else:
        directness = 0.5

    conciseness = 1.0 if 10 <= len(cleaned) <= 350 else 0.5
    return round(min(5.0, max(0.0, coverage + directness + conciseness)), 4)


def run_agent_benchmark(
    agent_name: str,
    agent,
    conversations: list[dict[str, Any]],
    config: LabConfig,
) -> BenchmarkRow:
    """Evaluate one agent over a conversation suite using the unified protocol."""

    del config  # Agent already holds its isolated suite LabConfig.

    users: list[str] = []
    for conv in conversations:
        uid = conv["user_id"]
        if uid not in users:
            users.append(uid)

    before_bytes = sum(agent.memory_file_size(uid) for uid in users)
    threads_used: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv_idx, conv in enumerate(conversations):
        user_id = conv["user_id"]
        train_thread = f"{conv['id']}-train-{conv_idx}"
        threads_used.append(train_thread)

        for turn in conv["turns"]:
            agent.reply(user_id, train_thread, turn)

        # Immediately evaluate each recall question on its own fresh thread.
        for q_idx, item in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"{conv['id']}-recall-{conv_idx}-{q_idx}"
            threads_used.append(recall_thread)
            result = agent.reply(user_id, recall_thread, item["question"])
            answer = str(result.get("response", ""))
            expected = list(item.get("expected_contains", []))
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    agent_tokens_only = sum(agent.token_usage(t) for t in threads_used)
    prompt_tokens_processed = sum(agent.prompt_token_usage(t) for t in threads_used)
    compactions = sum(agent.compaction_count(t) for t in threads_used)
    after_bytes = sum(agent.memory_file_size(uid) for uid in users)
    memory_growth_bytes = after_bytes - before_bytes

    avg_recall = round(sum(recall_scores) / len(recall_scores), 4) if recall_scores else 0.0
    avg_quality = round(sum(quality_scores) / len(quality_scores), 4) if quality_scores else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=agent_tokens_only,
        prompt_tokens_processed=prompt_tokens_processed,
        recall_score=avg_recall,
        response_quality=avg_quality,
        memory_growth_bytes=memory_growth_bytes,
        compactions=compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format benchmark rows as a GitHub Markdown table with all 6 required metrics."""

    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]
    table_data = [
        [
            row.agent_name,
            row.agent_tokens_only,
            row.prompt_tokens_processed,
            f"{row.recall_score:.2f}",
            f"{row.response_quality:.2f}",
            row.memory_growth_bytes,
            row.compactions,
        ]
        for row in rows
    ]
    return tabulate(table_data, headers=headers, tablefmt="github", disable_numparse=True)


def _run_suite(title: str, conversations: list[dict[str, Any]], base_config: LabConfig) -> str:
    with tempfile.TemporaryDirectory(prefix="day18_benchmark_") as tmp_dir:
        suite_config = replace(base_config, state_dir=Path(tmp_dir))
        baseline = BaselineAgent(suite_config, force_offline=True)
        advanced = AdvancedAgent(suite_config, force_offline=True)

        baseline_row = run_agent_benchmark("Baseline", baseline, conversations, suite_config)
        advanced_row = run_agent_benchmark("Advanced", advanced, conversations, suite_config)

    total_turns = sum(len(c["turns"]) for c in conversations)
    total_questions = sum(len(c.get("recall_questions", [])) for c in conversations)
    conv_label = "conversation" if len(conversations) == 1 else "conversations"
    header = (
        f"## {title} "
        f"({len(conversations)} {conv_label}, {total_turns} turns, {total_questions} recall questions)"
    )
    return f"{header}\n\n{format_rows([baseline_row, advanced_row])}"


def main() -> None:
    """Run both Standard and Long-Context Stress benchmark suites with clean isolated state."""

    root = Path(__file__).resolve().parents[2]
    config = load_config(root)

    standard = load_conversations(config.data_dir / "conversations.json")
    stress = load_conversations(config.data_dir / "advanced_long_context.json")

    print(_run_suite("Standard Benchmark", standard, config))
    print()
    print(_run_suite("Long-Context Stress Benchmark", stress, config))


if __name__ == "__main__":
    main()
