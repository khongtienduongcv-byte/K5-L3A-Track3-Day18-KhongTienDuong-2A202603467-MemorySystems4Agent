from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
from pathlib import Path
import re
from typing import Any

from config import DEFAULT_CONFIDENCE_THRESHOLD
from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

_LABEL_TO_KEY = {normalize_text(label).casefold(): key for key, label in PROFILE_FIELDS.items()}

_HEDGE_RE = re.compile(
    r"\b(có lẽ|chắc là|hình như|có thể sẽ|đang cân nhắc|đang phân vân|chưa chắc|tạm đoán|nghe nói|có thể là)\b",
    re.IGNORECASE,
)

_QUESTION_RE = re.compile(
    r"(?:"
    r"\b(?:tên gì|ở đâu|làm nghề gì|là gì|nuôi con gì|phải không|đúng không|như thế nào|đâu mới là)\b"
    r"|\bcó\s+(?:đang\s+)?(?:sống|ở|biết|nhớ)\b[^.!?]*\bkhông\b"
    r"|\b(?:bạn có biết|bạn biết\b[^.!?]*\bkhông|bạn có thể nhắc lại|thử nhớ lại xem|nhắc lại giúp mình|nhắc lại style)\b"
    r"|^nếu ai đó nhắc\b"
    r")",
    re.IGNORECASE,
)

_LOC_NEG_RE = re.compile(
    r"(?:không còn\s+(?:sống\s+)?ở|không\s+(?:còn\s+)?sống\s+ở|không\s+ở\s+đó|không phải nơi ở"
    r"|chỉ là nơi|đi họp|bay ra họp|đi công tác|du lịch|ví dụ cũ|đừng lấy nó làm nơi ở"
    r"|lúc đầu mình nói|trước đó có nhắc|nếu ai đó nhắc)",
    re.IGNORECASE,
)

_LOC_POS_RE = re.compile(
    r"(?:đang sống ở|đang ở|hiện đang ở|hiện ở|sống ở|vẫn đang ở|vẫn ở|mình ở"
    r"|chuyển sang sống ở|chuyển sang ở|chuyển đến|chuyển tới|chuyển về"
    r"|đang làm việc ở|nơi ở hiện tại(?:\s+của mình)?\s*(?:là|:)|nơi ở(?:\s+mới)?\s*(?:là|:))",
    re.IGNORECASE,
)

_LOC_UPDATE_RE = re.compile(
    r"(?:cập nhật|chuyển(?:\s+nhà|\s+nơi ở)?)\s+(?:từ\s+[^,.;!?\n]+?\s+)?sang\s+(?:sống\s+)?(?:ở\s+)?([^,.;!?\n]+)",
    re.IGNORECASE,
)

_PROF_NEG_RE = re.compile(
    r"(?:chỉ là câu đùa|đùa với|hay là chuyển sang|không còn làm|không làm\b|đừng nói\b|thông tin cũ|nghề cũ|giống case|nếu phải chọn)",
    re.IGNORECASE,
)

_PROF_INVALID_WORDS = (
    "việc",
    "nghiệp",
    "sạch",
    "đẹp",
    "tốt",
    "đúng",
    "sai",
    "quen",
    "gì",
    "nào",
    "nhiều",
    "ít",
    "thêm",
    "một",
    "lại",
    "hơn",
    "được",
    "khó",
    "dễ",
    "rõ",
    "ngắn",
    "dài",
)

_NAME_STOP_RE = re.compile(
    r"\s+(?:hiện|đang|ở|làm|nghề|và|nhưng|chứ|từ|vì|nên|để|cho)\b.*$",
    re.IGNORECASE,
)


def estimate_tokens(text: str) -> int:
    """Estimate token count deterministically using character length (~4 chars/token).

    Returns 0 for empty or whitespace-only text, and a positive int otherwise.
    """

    cleaned = (text or "").strip()
    if not cleaned:
        return 0
    return max(1, (len(cleaned) + 3) // 4)


@dataclass
class UserProfileStore:
    """Persistent Markdown storage for per-user `User.md` profiles."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        """Map a user ID to `<root_dir>/<safe_user_id>/User.md`, preventing path traversal."""

        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id must be a non-empty string")
        raw = user_id.strip()
        if any(token in raw for token in ("..", "/", "\\", ":", "\x00")) or raw in {".", ".."}:
            raise ValueError(f"Unsafe user_id rejected: {user_id!r}")

        if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", raw):
            safe_id = raw
        else:
            slug = re.sub(r"[^A-Za-z0-9_-]+", "_", raw).strip("_")[:32] or "user"
            digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
            safe_id = f"{slug}_{digest}"

        resolved_root = self.root_dir.resolve()
        target = self.root_dir / safe_id / "User.md"
        if not target.resolve().is_relative_to(resolved_root):
            raise ValueError(f"Resolved profile path escapes root_dir for {user_id!r}")
        return target

    def read_text(self, user_id: str) -> str:
        """Return raw `User.md` content, or empty string if the user has no profile yet."""

        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        """Write markdown profile text to disk using LF newlines, creating parent folders if needed."""

        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="\n")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        """Replace the first occurrence of `search_text` in `User.md`; return True if changed."""

        if not search_text:
            return False
        path = self.path_for(user_id)
        if not path.exists():
            return False
        current = path.read_text(encoding="utf-8")
        if search_text not in current:
            return False
        updated = current.replace(search_text, replacement, 1)
        path.write_text(updated, encoding="utf-8", newline="\n")
        return True

    def file_size(self, user_id: str) -> int:
        """Return current `User.md` size in bytes, or 0 if missing."""

        path = self.path_for(user_id)
        if not path.exists():
            return 0
        return path.stat().st_size

    def read_facts(self, user_id: str) -> dict[str, str]:
        """Parse structured key-value facts from `User.md`."""

        text = self.read_text(user_id)
        return parse_profile_markdown(text)

    def upsert_facts(self, user_id: str, updates: dict[str, str]) -> Path:
        """Merge extracted updates into structured `User.md`, overwriting corrected fields cleanly."""

        existing = self.read_facts(user_id)
        merged = dict(existing)
        for key, value in updates.items():
            clean_val = normalize_text(value)
            if not clean_val:
                continue
            if key in {"response_style", "interests"} and key in merged:
                merged[key] = _merge_list_field(merged[key], clean_val)
            else:
                merged[key] = clean_val
        content = render_profile_markdown(merged)
        return self.write_text(user_id, content)


def parse_profile_markdown(text: str) -> dict[str, str]:
    """Parse markdown bullet lines `- **Label**: value` into PROFILE_FIELDS keys."""

    facts: dict[str, str] = {}
    if not text:
        return facts
    for raw_line in text.splitlines():
        line = normalize_text(raw_line)
        match = re.match(r"^-\s+\*\*(.+?)\*\*:\s*(.+)$", line)
        if not match:
            match = re.match(r"^-\s+([^:]+):\s*(.+)$", line)
        if not match:
            continue
        label_norm = normalize_text(match.group(1)).casefold()
        value = normalize_text(match.group(2))
        if not value:
            continue
        key = _LABEL_TO_KEY.get(label_norm)
        if key is None and label_norm in PROFILE_FIELDS:
            key = label_norm
        if key is not None:
            facts[key] = value
    return facts


def render_profile_markdown(facts: dict[str, str]) -> str:
    """Render structured profile facts as clean, human-readable Markdown."""

    lines = ["# User Profile", ""]
    for key, label in PROFILE_FIELDS.items():
        value = normalize_text(facts.get(key, ""))
        if value:
            lines.append(f"- **{label}**: {value}")
    for key, value in facts.items():
        if key not in PROFILE_FIELDS and normalize_text(value):
            lines.append(f"- **{key}**: {normalize_text(value)}")
    return "\n".join(lines).rstrip() + "\n"


def _merge_list_field(existing: str, incoming: str) -> str:
    """Merge comma-separated preference/interest clauses without duplicates."""

    parts: list[str] = []
    seen_norm: list[str] = []
    for raw in (*re.split(r"[,;]", existing), *re.split(r"[,;]", incoming)):
        item = normalize_text(raw)
        if not item:
            continue
        item_norm = item.casefold()
        if any(item_norm == s or item_norm in s for s in seen_norm):
            continue
        # If the new item is a more specific superset of an earlier shorter item, replace it.
        replaced = False
        for idx, prev_norm in enumerate(seen_norm):
            if prev_norm in item_norm:
                parts[idx] = item
                seen_norm[idx] = item_norm
                replaced = True
                break
        if not replaced:
            parts.append(item)
            seen_norm.append(item_norm)
    return ", ".join(parts)


def _is_question(sentence: str) -> bool:
    s = normalize_text(sentence)
    if not s:
        return True
    if s.endswith("?"):
        return True
    return bool(_QUESTION_RE.search(s))


def _split_clauses(sentence: str) -> list[str]:
    parts = re.split(r"[,;]+|\s+(?:nhưng|chứ|còn|dù|thay vì)\s+", sentence, flags=re.IGNORECASE)
    return [normalize_text(p) for p in parts if normalize_text(p)]


def _extract_name(sentence: str) -> str | None:
    patterns = (
        r"(?:mình\s+tên\s+là|tên\s+mình\s+là|mình\s+tên|tên\s+là)\s+([^,.;!?\n]+)",
        r"(?:^|[:,]\s*)tên\s+([A-ZÀ-Ỹ][\w\s.-]{1,40}?)(?=[,.;!?\n]|\s+(?:nghề|hiện|đang|ở|và)\b|$)",
    )
    for pat in patterns:
        match = re.search(pat, sentence, flags=re.IGNORECASE)
        if not match:
            continue
        raw = normalize_text(match.group(1))
        raw = _NAME_STOP_RE.sub("", raw).strip(" .,:;\"'()")
        if not raw or len(raw) > 50:
            continue
        low = raw.casefold()
        if any(w in low for w in ("gì", "nào", "ai", "không")):
            continue
        return raw
    return None


def _extract_location(sentence: str) -> tuple[str, float] | None:
    # 1. Explicit correction phrasing: "cập nhật từ X sang Y" / "chuyển sang sống ở Y"
    for match in _LOC_UPDATE_RE.finditer(sentence):
        full_match = match.group(0)
        target_part = normalize_text(match.group(1))
        if _LOC_NEG_RE.search(target_part):
            continue
        locs = find_known_locations(target_part)
        if locs:
            return locs[0][0], 0.98
        # Unseen city fallback: require an explicit residential/location cue (not bare "chuyển sang <job>")
        has_explicit_loc_cue = bool(
            re.search(r"(?:sống\s+ở|sang\s+ở|chuyển\s+nhà|nơi ở)", full_match, re.IGNORECASE)
        )
        if has_explicit_loc_cue:
            cand = re.match(
                r"([A-ZÀ-Ỹ][\w\s.-]{1,35}?)(?=[,.;!?\n]|\s+(?:và|nhưng|chứ|để|vài|trong|mỗi|rồi|nên)\b|$)",
                target_part,
            )
            if cand:
                city = cand.group(1).strip(" .,:;\"'()")
                if city and not _looks_like_profession(city):
                    return city, 0.95

    # 2. Clause-by-clause classification (handles corrections and noise in the same sentence)
    found: tuple[str, float] | None = None
    for clause in _split_clauses(sentence):
        if _LOC_NEG_RE.search(clause):
            continue
        if not _LOC_POS_RE.search(clause):
            continue
        locs = find_known_locations(clause)
        if locs:
            conf = 0.95 if re.search(r"chuyển sang|đính chính|hiện tại|giờ", clause, re.IGNORECASE) else 0.90
            found = (locs[-1][0], conf)
            continue
        # General fallback for unseen locations not in KNOWN_LOCATIONS
        pos_match = re.search(
            r"(?:đang sống ở|đang ở|hiện đang ở|hiện ở|sống ở|vẫn ở|mình ở|chuyển sang sống ở|chuyển sang ở|chuyển đến|chuyển tới|nơi ở hiện tại(?:\s+của mình)?\s*(?:là|:))\s+"
            r"([A-ZÀ-Ỹ][\w\s.-]{1,35}?)(?=[,.;!?\n]|\s+(?:và|nhưng|chứ|vài|trong|từ|để|mỗi|rồi|nên|với)\b|$)",
            clause,
        )
        if pos_match:
            city = pos_match.group(1).strip(" .,:;\"'()")
            if city and len(city.split()) <= 4:
                found = (city, 0.88)
    return found


def _looks_like_profession(text: str) -> bool:
    low = text.casefold()
    return any(
        kw in low
        for kw in (
            "engineer",
            "developer",
            "researcher",
            "manager",
            "analyst",
            "scientist",
            "designer",
            "architect",
            "kỹ sư",
            "lập trình",
            "bác sĩ",
            "giáo viên",
            "giảng viên",
            "nghiên cứu",
            "dev",
            "tester",
            "qa",
            "mlops",
            "devops",
            "backend",
            "frontend",
            "fullstack",
        )
    )


def _clean_profession(raw: str) -> str | None:
    text = normalize_text(raw)
    text = re.sub(
        r"\s+(?:cho|tại|ở|nữa|nhé|đâu|rồi|với|để|nhưng|chứ|vì|khi|nên|không đổi)\b.*$",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip(" .,:;\"'()")
    if not text or len(text) < 2 or len(text) > 55:
        return None
    low = text.casefold()
    if any(low == bad or low.startswith(bad + " ") for bad in _PROF_INVALID_WORDS):
        return None
    if find_known_locations(text) and not _looks_like_profession(text):
        return None
    if any(w in low for w in ("gì", "nào", "không", "đùa", "sống ở", "ví dụ", "benchmark")):
        return None
    return text


def _extract_profession(sentence: str) -> tuple[str, float] | None:
    found: tuple[str, float] | None = None
    for clause in _split_clauses(sentence):
        if _PROF_NEG_RE.search(clause):
            continue
        patterns = (
            (
                r"(?:nghề nghiệp hiện tại|nghề nghiệp|nghề hiện tại|nghề của mình|nghề)\s+(?:thì\s+)?(?:vẫn\s+là|hiện\s+là|là|:)\s*([^,.;!?\n]+)",
                0.96,
            ),
            (
                r"(?:^|[:,]\s*)nghề\s+(?!nghiệp\b)([A-Za-zÀ-ỹ][\w\s/+-]{2,45}?)(?=[,.;!?\n]|\s+(?:nơi ở|và|cho|tại|ở)\b|$)",
                0.94,
            ),
            (
                r"(?:giờ\s+chuyển\s+sang|chuyển\s+sang\s+làm|chuyển\s+sang|đang\s+làm|mình\s+làm|và\s+làm)\s+(?:nghề\s+|vị trí\s+)?([^,.;!?\n]+)",
                0.92,
            ),
        )
        for pat, conf in patterns:
            match = re.search(pat, clause, flags=re.IGNORECASE)
            if not match:
                continue
            cleaned = _clean_profession(match.group(1))
            if cleaned:
                found = (cleaned, conf)
                break
    return found


def _extract_response_style(sentence: str) -> str | None:
    low = sentence.casefold()
    has_style_context = bool(
        re.search(
            r"(?:style trả lời|kiểu trả lời|trả lời|giải thích|câu trả lời|trình bày)",
            low,
        )
    )
    has_pref_cue = bool(
        re.search(
            r"(?:muốn|thích|hãy|ưu tiên|giữ nguyên|theo dạng|không thích\b[^.!?]*\blan man|đừng lan man|dài hạn:)",
            low,
        )
    )
    if not (has_style_context and has_pref_cue):
        return None
    if re.search(r"có thể hỏi lại|sẽ hỏi lại|nhắc lại style", low):
        return None

    traits: list[str] = []
    if re.search(r"ngắn gọn|trả lời ngắn|câu trả lời ngắn|giữ câu trả lời gọn|gọn\b", low):
        traits.append("ngắn gọn")
    if re.search(r"3\s*bullet", low):
        traits.append("3 bullet ngắn")
    elif re.search(r"\bbullet\b", low):
        traits.append("bullet ngắn")
    if "rõ ý" in low:
        traits.append("rõ ý")
    if "có cấu trúc" in low:
        traits.append("có cấu trúc")
    if "ví dụ thực chiến" in low:
        traits.append("có ví dụ thực chiến")
    elif "ví dụ thực tế" in low:
        traits.append("có ví dụ thực tế")
    if "trade-off" in low:
        traits.append("ưu tiên so sánh trade-off")

    if traits:
        return ", ".join(traits)

    # Fallback for arbitrary unseen style descriptions
    match = re.search(
        r"(?:style trả lời(?:\s+mình thích)?\s*(?:là|:)|muốn bạn trả lời|hãy trả lời|thích cách giải thích)\s+([^.!?]+)",
        sentence,
        flags=re.IGNORECASE,
    )
    if match:
        cand = normalize_text(match.group(1)).strip(" .,:;")
        if 3 <= len(cand) <= 120:
            return cand
    return None


def _extract_favorite_drink(sentence: str) -> str | None:
    patterns = (
        r"đồ uống yêu thích(?:\s+của mình)?\s*(?:là|vẫn là|:)\s*([^,.;!?\n]+)",
        r"mình\s+(?:vẫn\s+)?(?:thích\s+uống|hay\s+uống|vẫn\s+uống)\s+([^,.;!?\n]+?)(?=\s+(?:như cũ|nhưng|mỗi ngày|buổi|để|và)|[,.;!?\n]|$)",
    )
    for pat in patterns:
        match = re.search(pat, sentence, flags=re.IGNORECASE)
        if match:
            val = normalize_text(match.group(1)).strip(" .,:;\"'()")
            if val and len(val) <= 60 and "gì" not in val.casefold():
                return val
    return None


def _extract_favorite_food(sentence: str) -> str | None:
    patterns = (
        r"món ăn yêu thích(?:\s+của mình)?\s*(?:là|vẫn là|:)\s*([^,.;!?\n]+)",
        r"món ruột(?:\s+của mình)?\s*(?:là|:)\s*([^,.;!?\n]+)",
        r"mình\s+thích\s+ăn\s+([^,.;!?\n]+?)(?=\s+(?:nhưng|vì|và|nhất)|[,.;!?\n]|$)",
        r"ăn\s+([^,.;!?\n]+?)\s+và\s+thấy\s+đúng\s+là\s+món\s+ruột",
    )
    for pat in patterns:
        match = re.search(pat, sentence, flags=re.IGNORECASE)
        if match:
            val = normalize_text(match.group(1)).strip(" .,:;\"'()")
            if val and len(val) <= 60 and "gì" not in val.casefold():
                return val
    return None


def _extract_pet(sentence: str) -> str | None:
    patterns = (
        r"(?:mình\s+)?(?:đang\s+)?nuôi\s+(?:một\s+)?(?:bé|con|chú|em)?\s*([^,.;!?\n]+)",
        r"thú cưng(?:\s+của mình)?\s*(?:là|:)\s*([^,.;!?\n]+)",
    )
    for pat in patterns:
        match = re.search(pat, sentence, flags=re.IGNORECASE)
        if match:
            val = normalize_text(match.group(1)).strip(" .,:;\"'()")
            if val and len(val) <= 60 and "gì" not in val.casefold():
                return val
    return None


def _extract_interests(sentence: str) -> str | None:
    low = sentence.casefold()
    if re.search(
        r"thích cách giải thích|thích kiểu|thích câu trả lời|style trả lời|thích chạy bộ|cách mình thích|mình thích hơn là",
        low,
    ):
        if not re.search(r"\b(python|ai|mlops|rag|agent|benchmark|llm|data|nlp)\b", low):
            return None

    patterns = (
        r"(?:mình\s+đang\s+quan\s+tâm(?:\s+nhiều)?\s+(?:đến|tới)|mối quan tâm(?:\s+kỹ thuật)?(?:\s+chính)?\s*(?:là|:))\s*([^.!?\n]+)",
        r"(?:^|[.!?]\s+|dài hạn:\s*)mình\s+(?:vẫn\s+)?thích\s+(?!hơn\b)([^.!?\n]+)",
    )
    for pat in patterns:
        match = re.search(pat, sentence, flags=re.IGNORECASE)
        if not match:
            continue
        raw = normalize_text(match.group(1))
        # Strip non-interest style, reason, or drink clauses if combined in the same sentence
        raw = re.split(
            r"\s+(?:và\s+cách\s+trình\s+bày|và\s+cách\s+giải\s+thích|và\s+cà\s+phê|vì\s+|để\s+|nhưng\s+)",
            raw,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        raw = re.sub(r"\s+và\s+", ", ", raw, flags=re.IGNORECASE)
        items = [normalize_text(x).strip(" .,:;") for x in raw.split(",") if normalize_text(x).strip(" .,:;")]
        filtered = [
            it
            for it in items
            if 2 <= len(it) <= 40
            and len(it.split()) <= 5
            and not re.match(r"^(?:dễ|giữ|so sánh|nén|hơn|nên|khi|nếu|chạy bộ|nghe)\b", it, re.IGNORECASE)
            and not re.search(r"cách giải thích|cách trình bày|câu trả lời|markdown|tin này|kiểu khái quát|gì", it, re.IGNORECASE)
        ]
        if filtered:
            return ", ".join(filtered)
    return None


def extract_profile_updates_with_confidence(message: str) -> dict[str, tuple[str, float]]:
    """Extract stable profile facts together with heuristic confidence scores in [0.0, 1.0].

    Supports Bonus B1 (confidence threshold filtering): uncertain/hedged statements receive
    lower confidence (< 0.7) while direct assertions and explicit corrections receive >= 0.85.
    """

    updates: dict[str, tuple[str, float]] = {}
    for sentence in split_sentences(message):
        if _is_question(sentence):
            continue
        is_hedged = bool(_HEDGE_RE.search(sentence))
        hedge_penalty = 0.45 if is_hedged else 0.0

        def _put(key: str, val: str | None, base_conf: float) -> None:
            if not val:
                return
            conf = max(0.1, round(base_conf - hedge_penalty, 2))
            if key in {"response_style", "interests"} and key in updates:
                prev_val, prev_conf = updates[key]
                updates[key] = (_merge_list_field(prev_val, val), max(prev_conf, conf))
            else:
                updates[key] = (val, conf)

        _put("name", _extract_name(sentence), 0.95)

        loc = _extract_location(sentence)
        if loc is not None:
            _put("location", loc[0], loc[1])

        prof = _extract_profession(sentence)
        if prof is not None:
            _put("profession", prof[0], prof[1])

        _put("response_style", _extract_response_style(sentence), 0.90)
        _put("favorite_drink", _extract_favorite_drink(sentence), 0.90)
        _put("favorite_food", _extract_favorite_food(sentence), 0.90)
        _put("pet", _extract_pet(sentence), 0.92)
        _put("interests", _extract_interests(sentence), 0.88)

    return updates


def extract_profile_updates(message: str) -> dict[str, str]:
    """Convert raw user text into stable profile facts, ignoring questions, noise, and low-confidence guesses."""

    scored = extract_profile_updates_with_confidence(message)
    return {
        key: value
        for key, (value, conf) in scored.items()
        if conf >= DEFAULT_CONFIDENCE_THRESHOLD
    }


def _parse_summary_blocks(summary_text: str) -> tuple[dict[str, str], list[str]]:
    pinned_facts: dict[str, str] = {}
    notes: list[str] = []
    for raw_line in (summary_text or "").splitlines():
        line = normalize_text(raw_line)
        if not line:
            continue
        if line.startswith("[Facts]"):
            body = line[len("[Facts]") :].strip()
            for chunk in body.split("|"):
                if ":" in chunk:
                    k, v = chunk.split(":", 1)
                    k_clean, v_clean = normalize_text(k), normalize_text(v)
                    if k_clean and v_clean:
                        pinned_facts[k_clean] = v_clean
        elif line == "[Topics]":
            continue
        else:
            note = line[2:].strip() if line.startswith("- ") else line
            if note:
                notes.append(note)
    return pinned_facts, notes


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a bounded compact summary of older messages while preserving earlier stable facts."""

    pinned_facts: dict[str, str] = {}
    notes: list[str] = []

    for msg in messages:
        role = str(msg.get("role", "")).strip().lower()
        content = normalize_text(str(msg.get("content", "")))
        if not content:
            continue

        if role == "summary":
            prev_facts, prev_notes = _parse_summary_blocks(content)
            pinned_facts.update(prev_facts)
            notes.extend(prev_notes)
            continue

        # Pin stable facts from user utterances so repeated compactions never drop identity/profile facts.
        if role == "user":
            extracted = extract_profile_updates(content)
            for k, v in extracted.items():
                label = PROFILE_FIELDS.get(k, k)
                pinned_facts[label] = v

        # Build a concise single-line topic digest capped in length.
        first_sentence = split_sentences(content)[0] if split_sentences(content) else content
        snippet = first_sentence[:88].rstrip(" ,;:") + ("..." if len(first_sentence) > 88 else "")
        tagged = f"{role}: {snippet}" if role else snippet
        notes.append(tagged)

    # Deduplicate notes keeping the most recent ones up to `max_items`.
    deduped: list[str] = []
    seen: set[str] = set()
    for note in reversed(notes):
        key = note.casefold()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(note)
        if len(deduped) >= max(1, max_items):
            break
    deduped.reverse()

    sections: list[str] = []
    if pinned_facts:
        facts_str = " | ".join(f"{label}: {val}" for label, val in pinned_facts.items())
        sections.append(f"[Facts] {facts_str}")
    if deduped:
        sections.append("[Topics]\n" + "\n".join(f"- {item}" for item in deduped))
    return "\n".join(sections).strip()


@dataclass
class CompactMemoryManager:
    """Compact memory manager for long threads.

    Keeps the most recent `keep_messages` messages verbatim and summarizes older turns
    once the thread's estimated context tokens exceed `threshold_tokens`.
    """

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _ensure_thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {"messages": [], "summary": "", "compactions": 0}
        return self.state[thread_id]

    def _thread_tokens(self, thread_state: dict[str, object]) -> int:
        summary = str(thread_state["summary"])
        messages: list[dict[str, str]] = thread_state["messages"]  # type: ignore[assignment]
        return estimate_tokens(summary) + sum(estimate_tokens(m["content"]) for m in messages)

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self._ensure_thread(thread_id)
        messages: list[dict[str, str]] = thread["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})

        if self._thread_tokens(thread) > self.threshold_tokens and len(messages) > self.keep_messages:
            split_idx = len(messages) - self.keep_messages if self.keep_messages > 0 else len(messages)
            older = messages[:split_idx]
            recent = messages[split_idx:]
            if older:
                to_summarize: list[dict[str, str]] = []
                existing_summary = str(thread["summary"])
                if existing_summary:
                    to_summarize.append({"role": "summary", "content": existing_summary})
                to_summarize.extend(older)
                thread["summary"] = summarize_messages(to_summarize)
                thread["messages"] = recent
                thread["compactions"] = int(thread["compactions"]) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            return {"messages": [], "summary": "", "compactions": 0}
        thread = self.state[thread_id]
        messages: list[dict[str, str]] = thread["messages"]  # type: ignore[assignment]
        return {
            "messages": [dict(m) for m in messages],
            "summary": str(thread["summary"]),
            "compactions": int(thread["compactions"]),
        }

    def compaction_count(self, thread_id: str) -> int:
        if thread_id not in self.state:
            return 0
        return int(self.state[thread_id]["compactions"])


# ---------------------------------------------------------------------------
# Bonus B2: Controlled deterministic memory decay (opt-in, does not affect core)
# ---------------------------------------------------------------------------


@dataclass
class DecayingFact:
    """One profile fact with deterministic time/frequency metadata for memory decay experiments."""

    key: str
    value: str
    last_seen_day: float
    access_count: int = 1
    base_strength: float = 1.0


@dataclass
class MemoryDecayPolicy:
    """Exponential time-decay with frequency reinforcement (deterministic numeric clock)."""

    half_life_days: float = 30.0
    min_strength: float = 0.35
    frequency_boost: float = 0.12
    pinned_keys: tuple[str, ...] = ()

    def strength_at(self, fact: DecayingFact, current_day: float) -> float:
        elapsed = max(0.0, current_day - fact.last_seen_day)
        decay_factor = math.pow(0.5, elapsed / max(1e-6, self.half_life_days))
        reinforcement = self.frequency_boost * math.log1p(max(0, fact.access_count - 1))
        return min(1.0, round(fact.base_strength * decay_factor + reinforcement, 4))

    def filter_active(
        self,
        facts: dict[str, DecayingFact],
        current_day: float,
    ) -> tuple[dict[str, str], dict[str, float]]:
        """Return (active_facts, strengths_by_key) after applying deterministic decay."""

        active: dict[str, str] = {}
        strengths: dict[str, float] = {}
        for key, fact in facts.items():
            score = self.strength_at(fact, current_day)
            strengths[key] = score
            if key in self.pinned_keys or score >= self.min_strength:
                active[key] = fact.value
        return active, strengths


# ---------------------------------------------------------------------------
# Shared deterministic offline recall helpers
# ---------------------------------------------------------------------------

_FIELD_QUERY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("name", re.compile(r"\b(?:tên|là ai|mình là ai|tóm tắt)\b", re.IGNORECASE)),
    ("location", re.compile(r"\b(?:ở đâu|nơi ở|đang ở|còn ở|sống ở|đang sống)\b", re.IGNORECASE)),
    ("profession", re.compile(r"\b(?:nghề|công việc|làm gì)\b", re.IGNORECASE)),
    ("response_style", re.compile(r"\b(?:style|kiểu trả lời|cách trả lời)\b", re.IGNORECASE)),
    ("interests", re.compile(r"\b(?:quan tâm|mối quan tâm|sở thích kỹ thuật)\b", re.IGNORECASE)),
    ("favorite_drink", re.compile(r"\b(?:đồ uống|uống gì|thức uống)\b", re.IGNORECASE)),
    ("favorite_food", re.compile(r"\b(?:món ăn|ăn gì|món ruột)\b", re.IGNORECASE)),
    ("pet", re.compile(r"\b(?:nuôi con gì|nuôi gì|nuôi con|thú cưng)\b", re.IGNORECASE)),
)


def is_recall_query(message: str) -> bool:
    """Return True if the message is asking to recall user/session facts."""

    text = normalize_text(message)
    if not text:
        return False
    if "?" in text:
        return True
    low = text.casefold()
    return bool(
        re.search(
            r"\b(?:nhắc lại|hãy nhắc|nhớ lại|tóm tắt ngắn về mình|mô tả ngắn gọn mình là ai|tên gì|ở đâu|làm nghề gì|là gì|nuôi con gì|đâu mới là)\b",
            low,
        )
    )


def detect_requested_fields(message: str) -> list[str]:
    """Identify which PROFILE_FIELDS keys a recall question is asking about."""

    text = normalize_text(message)
    fields = [key for key, pattern in _FIELD_QUERY_PATTERNS if pattern.search(text)]
    if "tóm tắt" in text.casefold() and not fields:
        return list(PROFILE_FIELDS.keys())
    return fields


def format_fact_answer(message: str, facts: dict[str, str], empty_reply: str) -> str:
    """Build a concise, deterministic answer from available facts without echoing stale/noise terms."""

    requested = detect_requested_fields(message)
    if requested:
        parts = [
            f"{PROFILE_FIELDS.get(key, key)}: {facts[key]}"
            for key in requested
            if key in facts and facts[key]
        ]
        if parts:
            return "Thông tin hiện tại của bạn — " + "; ".join(parts) + "."
        return empty_reply

    if facts:
        parts = [
            f"{PROFILE_FIELDS.get(key, key)}: {val}"
            for key, val in facts.items()
            if val
        ]
        if parts:
            return "Thông tin hiện tại của bạn — " + "; ".join(parts) + "."
    return empty_reply

