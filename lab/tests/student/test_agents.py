from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import unicodedata

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import LabConfig, load_config
from memory_store import CompactMemoryManager, MemoryDecayPolicy, UserProfileStore


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path) -> LabConfig:
    """Build an isolated offline LabConfig backed by tmp_path with a small compaction threshold."""

    base = load_config(Path(__file__).resolve().parents[3])
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        base,
        state_dir=state_dir,
        compact_threshold_tokens=80,
        compact_keep_messages=2,
        live_mode=False,
    )


@pytest.mark.cp5
def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify `User.md` can be created, read, edited once, and persisted across store instances."""

    store = UserProfileStore(tmp_path / "profiles")

    # Non-existent user returns empty text and 0 bytes.
    assert store.read_text("sv_duong") == ""
    assert store.file_size("sv_duong") == 0

    # Write creates file and records exact UTF-8 byte length.
    initial = "# User Profile\n\n- **Nơi ở hiện tại**: Hải Phòng và Hải Phòng\n"
    written_path = store.write_text("sv_duong", initial)
    assert written_path == store.path_for("sv_duong")
    assert written_path.is_file()
    assert store.read_text("sv_duong") == initial
    assert store.file_size("sv_duong") == len(initial.encode("utf-8"))

    # Edit replaces only the first occurrence and returns True.
    assert store.edit_text("sv_duong", "Hải Phòng", "Vinh") is True
    expected_after_edit = "# User Profile\n\n- **Nơi ở hiện tại**: Vinh và Hải Phòng\n"
    assert store.read_text("sv_duong") == expected_after_edit

    # Missing target text leaves file untouched and returns False.
    assert store.edit_text("sv_duong", "chuỗi không tồn tại", "X") is False
    assert store.read_text("sv_duong") == expected_after_edit

    # Reload from a brand-new store instance confirms disk persistence.
    reloaded = UserProfileStore(tmp_path / "profiles")
    assert reloaded.read_text("sv_duong") == expected_after_edit


@pytest.mark.cp5
def test_compact_trigger(tmp_path: Path) -> None:
    """Verify long threads trigger compaction while preserving recent messages and earlier facts."""

    del tmp_path  # Pure in-memory compact manager check.
    manager = CompactMemoryManager(threshold_tokens=80, keep_messages=2)

    manager.append("thread-long", "user", "Mình tên là Trần Bảo Châu.")
    for idx in range(10):
        manager.append(
            "thread-long",
            "user",
            f"Nội dung kỹ thuật dài về kiến trúc hệ thống bộ nhớ agent lượt {idx}. " * 6,
        )
    manager.append("thread-long", "user", "Tin nhắn gần nhất số 1")
    manager.append("thread-long", "assistant", "Tin nhắn gần nhất số 2")

    ctx = manager.context("thread-long")
    assert manager.compaction_count("thread-long") >= 2
    assert ctx["compactions"] == manager.compaction_count("thread-long")
    assert isinstance(ctx["summary"], str) and ctx["summary"].strip()
    assert "trần bảo châu" in _norm(ctx["summary"])
    assert ctx["messages"] == [
        {"role": "user", "content": "Tin nhắn gần nhất số 1"},
        {"role": "assistant", "content": "Tin nhắn gần nhất số 2"},
    ]

    # Separate thread remains completely isolated.
    manager.append("thread-other", "user", "Xin chào ngắn gọn")
    assert manager.compaction_count("thread-other") == 0
    assert manager.context("thread-other")["summary"] == ""


@pytest.mark.cp5
def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify Advanced recalls across new threads & restarted instances while Baseline forgets."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    intro = "Mình tên là Hoàng Minh Tú. Mình đang sống ở Quy Nhơn và làm data engineer."
    baseline.reply("user_tu", "sess-1", intro)
    advanced.reply("user_tu", "sess-1", intro)

    # Baseline remembers inside the same thread, but forgets in a fresh thread and writes no User.md.
    same_thread_base = _norm(baseline.reply("user_tu", "sess-1", "Mình tên gì và ở đâu?")["response"])
    fresh_thread_base = _norm(baseline.reply("user_tu", "sess-2", "Mình tên gì và ở đâu?")["response"])
    assert "hoàng minh tú" in same_thread_base and "quy nhơn" in same_thread_base
    assert "hoàng minh tú" not in fresh_thread_base and "quy nhơn" not in fresh_thread_base
    assert baseline.memory_file_size("user_tu") == 0

    # Advanced persists to disk and recalls even after recreating a fresh instance.
    assert advanced.memory_file_size("user_tu") > 0
    restarted_advanced = AdvancedAgent(cfg, force_offline=True)
    fresh_thread_adv = _norm(
        restarted_advanced.reply(
            "user_tu",
            "sess-2",
            "Mình tên gì, đang sống ở đâu và làm nghề gì?",
        )["response"]
    )
    assert "hoàng minh tú" in fresh_thread_adv
    assert "quy nhơn" in fresh_thread_adv
    assert "data engineer" in fresh_thread_adv


@pytest.mark.cp5
def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Verify Advanced processes significantly fewer prompt tokens than Baseline on a long thread."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    for idx in range(28):
        turn = (
            f"Lượt {idx}: Phân tích chi tiết trade-off giữa short-term history, persistent profile "
            "và compact summary khi triển khai AI agent trong môi trường thực tế. " * 4
        )
        baseline.reply("user_stress", "long-thread", turn)
        advanced.reply("user_stress", "long-thread", turn)

    assert baseline.compaction_count("long-thread") == 0
    assert advanced.compaction_count("long-thread") >= 3
    assert 0 < advanced.prompt_token_usage("long-thread") < baseline.prompt_token_usage("long-thread")


@pytest.mark.cp5
def test_unseen_entities_correction_noise_and_user_isolation(tmp_path: Path) -> None:
    """Out-of-dataset test: unseen names/cities, corrections, noise filtering, and user isolation."""

    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)

    # User 1 teaches facts, corrects them, and injects noise + questions with old values.
    agent.reply("alice_vn", "t1", "Mình tên là Nguyễn Bảo Trâm. Mình đang sống ở Cà Mau và làm frontend developer.")
    agent.reply("alice_vn", "t1", "Mình không còn ở Cà Mau, giờ mình chuyển sang sống ở Lào Cai.")
    agent.reply("alice_vn", "t1", "Mình không còn làm frontend developer nữa, giờ chuyển sang AI researcher.")
    agent.reply("alice_vn", "t1", "Singapore chỉ là nơi đi họp, mình không sống ở đó.")
    agent.reply("alice_vn", "t1", "Designer chỉ là câu đùa, nghề của mình vẫn là AI researcher.")
    agent.reply("alice_vn", "t2", "Mình có sống ở Cà Mau không?")

    # User 2 uses the SAME thread name to confirm zero cross-user leakage.
    agent.reply("bob_vn", "t1", "Mình tên là Phạm Quốc Huy. Mình đang sống ở Cần Thơ.")

    restarted = AdvancedAgent(cfg, force_offline=True)
    alice_ans = _norm(
        restarted.reply("alice_vn", "t3", "Tên mình, nơi ở hiện tại và nghề nghiệp hiện tại là gì?")["response"]
    )
    bob_ans = _norm(restarted.reply("bob_vn", "t3", "Tên mình và nơi ở hiện tại là gì?")["response"])

    assert "nguyễn bảo trâm" in alice_ans
    assert "lào cai" in alice_ans
    assert "ai researcher" in alice_ans
    assert "cà mau" not in alice_ans
    assert "frontend developer" not in alice_ans
    assert "singapore" not in alice_ans
    assert "designer" not in alice_ans
    assert "phạm quốc huy" not in alice_ans

    assert "phạm quốc huy" in bob_ans and "cần thơ" in bob_ans
    assert "nguyễn bảo trâm" not in bob_ans and "lào cai" not in bob_ans


@pytest.mark.cp5
def test_bonus_b1_confidence_threshold_filters_uncertain_facts(tmp_path: Path) -> None:
    """Bonus B1: compare strict vs permissive confidence_threshold on uncertain statements."""

    strict_cfg = replace(make_config(tmp_path / "strict"), confidence_threshold=0.7)
    permissive_cfg = replace(make_config(tmp_path / "permissive"), confidence_threshold=0.3)

    strict_agent = AdvancedAgent(strict_cfg, force_offline=True)
    permissive_agent = AdvancedAgent(permissive_cfg, force_offline=True)

    # First establish a high-confidence location for both.
    for agent in (strict_agent, permissive_agent):
        agent.reply("u_conf", "t1", "Mình đang sống ở Quy Nhơn.")
        # Uncertain/hedged statement (confidence ~0.45 < 0.7).
        agent.reply("u_conf", "t1", "Có lẽ sang năm mình sẽ chuyển sang sống ở Singapore.")
        agent.reply("u_conf", "t1", "Hình như đồ uống yêu thích là matcha latte.")

    strict_ans = _norm(
        strict_agent.reply("u_conf", "t2", "Hiện tại mình đang ở đâu và đồ uống yêu thích là gì?")["response"]
    )
    permissive_ans = _norm(
        permissive_agent.reply("u_conf", "t2", "Hiện tại mình đang ở đâu và đồ uống yêu thích là gì?")["response"]
    )

    # Under threshold=0.7: uncertain facts are rejected; original high-confidence location stays intact.
    assert "quy nhơn" in strict_ans
    assert "singapore" not in strict_ans
    assert "matcha latte" not in strict_ans

    # Under threshold=0.3: uncertain facts are accepted and overwrite/add to profile.
    assert "singapore" in permissive_ans
    assert "matcha latte" in permissive_ans


@pytest.mark.cp5
def test_bonus_b2_memory_decay_deterministic_clock_and_reinforcement(tmp_path: Path) -> None:
    """Bonus B2: deterministic time-decay prunes stale unreinforced facts while keeping reinforced/pinned ones."""

    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)
    policy = MemoryDecayPolicy(
        half_life_days=30.0,
        min_strength=0.35,
        frequency_boost=0.15,
        pinned_keys=("name",),
    )
    agent.enable_memory_decay(policy, start_day=0.0)

    # Day 0: learn 3 facts.
    agent.reply("u_decay", "t0", "Mình tên là Lê Gia Huy. Mình đang sống ở Huế. Đồ uống yêu thích là trà đào.")
    ans_day0 = _norm(agent.reply("u_decay", "q0", "Tên, nơi ở hiện tại và đồ uống yêu thích là gì?")["response"])
    assert "lê gia huy" in ans_day0 and "huế" in ans_day0 and "trà đào" in ans_day0

    # Day 25: reinforce location, but do NOT mention favorite_drink.
    agent.advance_day(25.0)
    agent.reply("u_decay", "t1", "Mình vẫn ở Huế.")

    # Day 60 (60 days since drink, 35 days since reinforced location):
    # - name: pinned -> kept
    # - location: 0.5^(35/30) + 0.15*ln(2) ~= 0.549 >= 0.35 -> kept
    # - favorite_drink: 0.5^(60/30) = 0.25 < 0.35 -> decayed out
    agent.advance_day(35.0)
    ans_day60 = _norm(agent.reply("u_decay", "q1", "Tên, nơi ở hiện tại và đồ uống yêu thích là gì?")["response"])
    assert "lê gia huy" in ans_day60
    assert "huế" in ans_day60
    assert "trà đào" not in ans_day60
