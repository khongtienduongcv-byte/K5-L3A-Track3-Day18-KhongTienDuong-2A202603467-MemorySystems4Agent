# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- **Họ và tên:** Khổng Tiến Dương
- **MSSV:** `2A202603467`
- **Link repo:** `https://github.com/khongtienduongcv-byte/K5-L3A-Track3-Day18-KhongTienDuong-2A202603467-MemorySystems4Agent`
- **Commit code đã chạy:** HEAD trên nhánh `main` của repo bài nộp *(phát triển từ starter commit `fab9df1fdb1654067011e421e7fe56078792d5dc`; toàn bộ log trong `lab/results/` chạy trực tiếp trên mã nguồn nộp hiện tại)*
- **Môi trường thực tế:**
  - Hệ điều hành: Windows (`Microsoft Windows NT 10.0.26300.0`)
  - Python: `3.12.10` (môi trường ảo `.venv` tại root repo)
  - Gói cài đặt (offline): `python-dotenv==1.0.1`, `tabulate==0.9.0`, `pytest==8.4.2` (`pip check`: `No broken requirements found.`)
- **Lệnh cài đặt và chạy kiểm chứng từ root repo (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r lab/config/requirements.txt
.venv\Scripts\python.exe lab/tools/check_frozen.py
.venv\Scripts\python.exe lab/tools/test_lab.py lab/tests/autograder -q
.venv\Scripts\python.exe lab/tools/test_lab.py lab/tests/student -q
.venv\Scripts\python.exe lab/tools/test_lab.py -q
.venv\Scripts\python.exe lab/src/benchmark.py
```

---

## Thiết kế CP1–CP3

### 1. Kiến trúc ba lớp memory (`lab/src/memory_store.py`, `agent_baseline.py`, `agent_advanced.py`)

Hệ thống phân tách rõ ba lớp bộ nhớ có vai trò khác nhau:

1. **Short-term / Within-session memory:** Giữ nguyên văn các message gần nhất trong một thread để xử lý mạch hội thoại tức thời.
   - `BaselineAgent` (`lab/src/agent_baseline.py`) chỉ có duy nhất lớp này lưu trong `self.sessions[thread_id]`, không tạo `User.md` và không chia sẻ fact giữa các `thread_id` khác nhau dù cùng `user_id`.
2. **Persistent memory (`User.md`):** Hồ sơ Markdown lưu trực tiếp trên đĩa qua `UserProfileStore` (`lab/src/memory_store.py`), ánh xạ mỗi `user_id` tới một file riêng `<state_dir>/profiles/<safe_user_id>/User.md`. Khi khởi tạo lại instance `AdvancedAgent` mới từ cùng `state_dir`, agent đọc trực tiếp từ đĩa (`read_text` / `read_facts`) nên vẫn nhớ chính xác qua phiên mới.
3. **Compact memory:** Quản lý bởi `CompactMemoryManager` (`lab/src/memory_store.py`). Khi tổng token ước lượng (`summary + messages`) vượt `threshold_tokens` và có nhiều hơn `keep_messages` tin nhắn, phần lịch sử cũ được tách ra, gộp với `summary` trước đó qua `summarize_messages()`, giữ nguyên văn chính xác `keep_messages` tin nhắn mới nhất và tăng `compactions` lên 1.

### 2. Token estimator dùng chung (`estimate_tokens`)

- Hàm `estimate_tokens(text)` trong `lab/src/memory_store.py` bỏ khoảng trắng đầu/cuối; trả về `0` cho chuỗi rỗng/chỉ có khoảng trắng và `max(1, (len(cleaned) + 3) // 4)` (tương đương $\lceil \text{len}/4 \rceil$, số nguyên dương xác định) cho chuỗi có nội dung.
- Cùng một hàm này được dùng thống nhất ở `CompactMemoryManager`, `BaselineAgent` và `AdvancedAgent` để đảm bảo phép so sánh công bằng.

### 3. Hồ sơ `User.md`, bảo vệ đường dẫn và tách biệt user/thread

- **CRUD & định dạng:** `UserProfileStore` cung cấp `read_text`, `write_text` (luôn ghi UTF-8 với `newline="\n"` để kích thước byte nhất quán trên Windows/Linux), `edit_text` (chỉ thay đúng lần xuất hiện đầu tiên bằng `replace(..., 1)` và trả `False` nếu không thấy), `file_size`, cùng helper `read_facts` / `upsert_facts` lưu theo định dạng Markdown chuẩn (`- **<Label>**: <value>` theo `PROFILE_FIELDS`).
- **Chống path traversal (`path_for`):** Từ chối ngay bằng `ValueError` với `user_id` rỗng hoặc chứa `..`, `/`, `\`, `:`, `\x00`. Các `user_id` chứa ký tự đặc biệt/Unicode hợp lệ được chuẩn hóa kèm hậu tố SHA-256 12 ký tự để hai user khác nhau không bao giờ dùng chung file, và luôn kiểm tra `target.resolve().is_relative_to(root_dir.resolve())`.
- **Tách user và thread:** Ngoài file hồ sơ riêng theo `user_id`, `AdvancedAgent._memory_key(user_id, thread_id)` gắn namespace `f"{user_id}::{thread_id}"` cho `CompactMemoryManager` để hai người dùng tình cờ đặt cùng `thread_id` không bị rò rỉ lịch sử gần nhất hay summary của nhau.

### 4. Trích xuất fact, xử lý đính chính (correction) và lọc nhiễu

- `extract_profile_updates_with_confidence()` và `extract_profile_updates()` sử dụng `normalize_text()`, `split_sentences()`, `find_known_locations()` từ `vi_text.py`:
  - **Loại bỏ câu hỏi:** Bỏ qua mọi câu có dấu `?` hoặc cấu trúc hỏi/nhắc lại (`tên gì`, `ở đâu`, `làm nghề gì`, `có sống ở ... không`, `nhắc lại...`) để câu hỏi chứa địa danh cũ không bao giờ ghi đè `User.md`.
  - **Phân tích theo mệnh đề cho correction & nhiễu:** Tách câu theo dấu phẩy/chấm phẩy và liên từ đối lập (`nhưng`, `chứ`, `còn`, `dù`, `thay vì`). Mệnh đề chứa ngữ cảnh phủ định/quá khứ/tạm thời (`không còn ở`, `không sống ở`, `chỉ là nơi đi họp`, `bay ra họp`, `ví dụ cũ`, `chỉ là câu đùa`, `không còn làm`) bị loại bỏ; chỉ mệnh đề khẳng định hiện tại hoặc cập nhật (`giờ chuyển sang sống ở`, `cập nhật từ ... sang`, `nghề nghiệp hiện tại vẫn là`) được cập nhật và **ghi đè sạch** giá trị cũ trong `User.md`.
  - **Tổng quát ngoài dataset:** Ngoài `KNOWN_LOCATIONS`, bộ trích xuất có fallback cho tên người, địa danh và nghề nghiệp chưa xuất hiện trong JSON (như `Cà Mau`, `Lào Cai`, `AI researcher`, `data engineer`).

### 5. Bảo toàn thông tin qua nhiều lần compact (`summarize_messages`)

- Để tránh mất fact ổn định đầu hội thoại sau 20+ lần nén lặp lại, `summarize_messages()` tách summary thành 2 khối ngắn:
  - `[Facts]`: ghim các fact ổn định trích từ lượt user và kế thừa từ summary trước đó (tự cập nhật khi có correction).
  - `[Topics]`: giữ tối đa `max_items=6` dòng tóm tắt ngắn (mỗi dòng cắt gọn $\le 88$ ký tự, khử trùng lặp).
- Nhờ đó summary giữ dung lượng bị chặn trên (bounded) trong luồng dài mà không làm rơi thông tin cốt lõi.

---

## Hai bảng benchmark CP4

Nguồn log chạy thật: [`lab/results/benchmark.txt`](../../lab/results/benchmark.txt).

### Standard Benchmark (10 conversations, 101 turns, 14 recall questions)

| Agent    | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|----------|------------------:|------------------------:|---------------------:|-----------------:|----------------------:|------------:|
| Baseline |              3102 |                   14019 |                 0.00 |             1.50 |                     0 |           0 |
| Advanced |              3265 |                   24532 |                 1.00 |             5.00 |                   510 |           0 |

### Long-Context Stress Benchmark (1 conversation, 16 turns, 3 recall questions)

| Agent    | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|----------|------------------:|------------------------:|---------------------:|-----------------:|----------------------:|------------:|
| Baseline |              2711 |                   22090 |                 0.00 |             1.50 |                     0 |           0 |
| Advanced |              2780 |                    9066 |                 1.00 |             5.00 |                   345 |          13 |

### Định nghĩa phép đo, công thức quality và giao thức sạch

- **Chuẩn hóa Cross-session recall (`recall_points`):** Chuẩn hóa Unicode `NFC` và `.casefold()` cho cả câu trả lời và từng chuỗi kỳ vọng. Đủ tất cả chuỗi kỳ vọng = `1.0`, có một phần = `0.5`, không có chuỗi nào hoặc `expected` rỗng = `0.0`. `expected_contains` chỉ đi vào hàm chấm, tuyệt đối không truyền vào agent.
- **Công thức Response quality (`heuristic_quality`, thang `0.0–5.0`):**
  - Câu trả lời rỗng $\rightarrow 0.0$.
  - **Độ phủ fact (`0.0–3.0`):** $3.0 \times \frac{\text{số chuỗi kỳ vọng khớp}}{\text{tổng số chuỗi kỳ vọng}}$ (`0.0` nếu `expected` rỗng).
  - **Tính trực tiếp / trung thực (`0.0–1.0`):** `1.0` nếu trả lời trực tiếp có thông tin ($\ge 2$ từ và không phải câu từ chối); `0.5` nếu từ chối trung thực khi không có memory (`chưa có thông tin`, `không biết`) thay vì bịa đặt.
  - **Độ gọn gàng, rõ ràng (`0.0–1.0`):** `1.0` nếu độ dài nằm trong `[10, 350]` ký tự, ngược lại `0.5`.
  - Tổng được giới hạn trong `[0.0, 5.0]`. *Lưu ý:* đây là heuristic xác định cho chế độ offline, không phải đánh giá ngữ nghĩa của LLM thật.
- **Phạm vi cộng chỉ số (`run_agent_benchmark`):**
  - `Agent tokens only`: tổng `estimate_tokens(user) + estimate_tokens(assistant)` của mọi lượt trên **cả training threads lẫn recall threads**.
  - `Prompt tokens processed`: tổng ngữ cảnh thực sự đưa vào từng lượt (Baseline: toàn bộ lịch sử thread + lượt hiện tại đúng 1 lần; Advanced: `User.md` + `summary` + `recent messages` chứa lượt hiện tại đúng 1 lần), cộng trên **toàn bộ training + recall threads**.
  - `Memory growth (bytes)`: tổng `memory_file_size` sau trừ trước trên toàn bộ `user_id` trong suite (Baseline luôn `0`).
  - `Compactions`: tổng `compaction_count` trên toàn bộ training + recall threads.
- **Cách ly state & kiểm chứng lặp lại:** Mỗi suite chạy trong một `tempfile.TemporaryDirectory()` riêng (qua `dataclasses.replace(config, state_dir=...)`), tự dọn sau khi kết thúc. Sau mỗi conversation, từng câu recall được hỏi ngay lập tức trên một fresh thread riêng. Đã chạy `python lab/src/benchmark.py` **hai lần liên tiếp**: kết quả hai lần khớp nhau 100% từng ký tự (`BENCHMARK_REPEATABLE=True`).

---

## Phân tích và test CP5

### 1. Phân tích kết quả và trade-off

- **Recall qua instance mới và phiên mới:** Baseline đạt `0.00` recall trên cả hai suite vì các câu hỏi recall luôn nằm ở fresh thread mới (Baseline vẫn nhớ trong cùng thread, được kiểm chứng ở CP2 và CP5). Ngược lại, Advanced đạt `1.00` ở cả Standard và Stress nhờ ghi hồ sơ bền vững ra `User.md` và đọc lại từ đĩa; khi đính chính (`Đà Nẵng` $\rightarrow$ `Huế`, `backend engineer` $\rightarrow$ `MLOps engineer`, sau đó `Huế` $\rightarrow$ `Đà Nẵng`), giá trị cũ bị thay thế hoàn toàn nên câu trả lời không bị lẫn thông tin cũ hay nhiễu (`Hà Nội`, `product manager`).
- **Tại sao Advanced tốn prompt token hơn ở hội thoại ngắn (Standard):**
  - Ở Standard Benchmark, mỗi conversation chỉ dài ~10 lượt ngắn nên tổng context của từng thread chưa vượt ngưỡng `compact_threshold_tokens = 600` (`Compactions = 0`).
  - Trong khi đó, mỗi lượt của Advanced đều phải nạp thêm nội dung `User.md` (tăng dần lên `510` bytes $\approx 128$ tokens/lượt) trên tổng cộng 115 lượt (101 training + 14 recall). Do đó `Prompt tokens processed` của Advanced (`24,532`) cao hơn Baseline (`14,019`) khoảng **+75.0%**. Đây là chi phí cố định (overhead) của persistent memory khi hội thoại ngắn, đánh đổi để lấy khả năng nhớ chéo phiên (`0.00` $\rightarrow$ `1.00`).
- **Compact memory thay đổi prompt load thế nào ở thread dài (Long-Context Stress):**
  - Ở Stress Benchmark, 16 lượt văn bản rất dài nằm trong cùng một thread. Baseline không nén nên lịch sử phình tuyến tính theo từng lượt, khiến tổng prompt phải xử lý tăng bậc hai lên **`22,090` tokens**.
  - Advanced kích hoạt **`13` lần compaction**, giữ `keep_messages = 4` và nén phần cũ vào summary bị chặn kích thước, giảm tổng prompt xuống còn **`9,066` tokens** — tiết kiệm **59.0%** chi phí prompt xử lý trong khi vẫn giữ `Cross-session recall = 1.00`.
- **Memory growth, rủi ro fact sai, summary mất thông tin và giới hạn offline:**
  - **Memory growth:** File `User.md` tăng lên `510` bytes (Standard) và `345` bytes (Stress). Nhờ lưu dạng key-value có cấu trúc và ghi đè khi cập nhật thay vì nối đuôi log vô hạn, kích thước hồ sơ được kiểm soát chặt. Tuy nhiên trong hệ thống thực tế với hàng trăm sở thích/sự kiện dài hạn, hồ sơ vẫn sẽ phình to và cần cơ chế nén/lọc hoặc decay.
  - **Rủi ro lưu fact sai:** Bộ trích xuất dựa trên rule/regex dễ gặp lỗi với cách nói ẩn dụ, mỉa mai hoặc cú pháp bất quy tắc. Nếu một fact sai bị ghi vào `User.md`, nó sẽ bị bơm vào mọi lượt tương lai (lỗi lan truyền dai dẳng).
  - **Rủi ro summary mất thông tin:** Trong Stress Benchmark, `summarize_messages()` giữ được `[Facts]` và các mốc chủ đề chính, nhưng cắt gọn các chi tiết định lượng (ví dụ độ cao 29.500 feet của X-59 hay mốc 20%/50% của BC). Nếu người dùng hỏi lại chi tiết tinh vi đã bị nén ở lượt 2–4, summary dạng cắt ngắn sẽ thiếu dữ kiện.
  - **Giới hạn mô phỏng offline và so khớp chuỗi:** Token ước lượng `len/4` khác tokenizer thực tế (nhất là tiếng Việt có dấu thường tốn nhiều subword token hơn tiếng Anh); `recall_points` so khớp chuỗi con nên không đo được diễn đạt đồng nghĩa (paraphrase) hay độ tự nhiên câu văn như LLM judge thật.

### 2. Bốn test cá nhân, ca ngoài dataset và bằng chứng kiểm chứng

Toàn bộ test cá nhân nằm tại [`lab/tests/student/test_agents.py`](../../lab/tests/student/test_agents.py):

1. `test_user_markdown_read_write_edit`: Kiểm tra đọc user chưa tồn tại trả `""` và `0` bytes; ghi file; kiểm tra kích thước UTF-8 chính xác; `edit_text` thay đúng lần xuất hiện đầu tiên; chuỗi không tồn tại trả `False`; mở lại bằng `UserProfileStore` mới vẫn đọc đúng.
2. `test_compact_trigger`: Kiểm tra thread dài vượt ngưỡng sẽ tăng `compactions >= 2`, `summary` khác rỗng, giữ chính xác 2 message gần nhất, vẫn bảo toàn fact tên người ở lượt đầu (`Trần Bảo Châu`) qua nhiều lần nén, và thread thứ hai hoàn toàn độc lập (`compactions == 0`).
3. `test_cross_session_recall`: Kiểm tra `BaselineAgent` nhớ trong cùng thread nhưng quên ở thread mới và không tạo `User.md`; `AdvancedAgent` khởi tạo lại instance mới vẫn nhớ đầy đủ ở thread mới.
4. `test_compact_reduces_prompt_load_on_long_thread`: Chạy 28 lượt dài song song trên cả hai agent, kiểm tra `advanced.compaction_count > 0` và `0 < advanced.prompt_token_usage < baseline.prompt_token_usage`.
5. **Test ngoài dataset (`test_unseen_entities_correction_noise_and_user_isolation`):** Dùng tên người mới (`Nguyễn Bảo Trâm`, `Phạm Quốc Huy`), địa danh không có trong `KNOWN_LOCATIONS` (`Cà Mau`, `Lào Cai`), nghề mới (`frontend developer` $\rightarrow$ `AI researcher`), kết hợp nhiễu (`Singapore chỉ là nơi đi họp`, `Designer chỉ là câu đùa`), câu hỏi chứa nơi cũ, và 2 user dùng trùng tên `thread_id = "t1"` để xác nhận không rò rỉ dữ liệu.

**Bằng chứng chạy thật:**
- Autograder cố định: [`lab/results/pytest-core.txt`](../../lab/results/pytest-core.txt) — **`27 passed`**.
- Test cá nhân: [`lab/results/pytest-student.txt`](../../lab/results/pytest-student.txt) — **`7 passed`** (4 test cốt lõi + 1 test ngoài dataset + 2 test Bonus B1/B2).
- Toàn bộ suite (`test_lab.py -q`): **`54 passed`** (gồm 20 test hạ tầng/frozen + 27 autograder + 7 student).
- File khóa (`check_frozen.py`): **`FROZEN OK: 39/39 protected files match.`**

### 3. Các lỗi thực tế đã phát hiện, cách sửa và kiểm chứng lại

Trong quá trình tự kiểm tra trích xuất và viết test ngoài dataset, tôi phát hiện và sửa 2 nhóm lỗi thực tế:

1. **Lỗi ghi đè nhầm `profession` và bỏ sót câu hỏi nhiều mệnh đề:**
   - *Phát hiện:* Khi kiểm tra extraction trên `conv-10` lượt 3 (`"...gồm tên, nghề nghiệp mới, ..."`), regex `nghề <token>` bắt nhầm chuỗi `"nghiệp mới"` làm nghề nghiệp; ngoài ra ở `conv-05` câu recall có 2 câu (`"Bạn biết DũngCT là ai không? Hãy nhắc ngắn gọn..."`), hàm `is_recall_query` ban đầu chỉ kiểm tra `endswith("?")` nên bỏ sót và khiến Standard recall chỉ đạt `0.93`.
   - *Cách sửa:* Thêm negative lookahead `(?!nghiệp\b)` và chặn từ meta `"nghiệp"` trong `_clean_profession()`; nâng cấp `is_recall_query()` kiểm tra `"?" in text` cùng các động từ nhắc lại.
   - *Kiểm chứng lại:* Chạy lại benchmark, Standard recall tăng từ `0.93` lên `1.00`, 0 false positive trên toàn bộ 117 lượt của cả hai dataset.
2. **Lỗi xung đột fallback địa danh với câu đổi nghề + lệch kích thước byte CRLF trên Windows (phát hiện bởi bộ test ngoài dataset):**
   - *Phát hiện:* Khi chạy `test_agents.py`, 3 lỗi lộ ra ngay: (a) `write_text` trên Windows chuyển `\n` thành `\r\n` làm `file_size()` ra `78` bytes thay vì `75` bytes của chuỗi UTF-8 LF; (b) câu `"Mình đang sống ở Quy Nhơn và làm data engineer."` bị bỏ sót nghề do pattern chỉ kiểm tra `"đang làm"`/`"mình làm"`; (c) câu `"giờ chuyển sang AI researcher"` bị fallback địa danh chưa biết của `_LOC_UPDATE_RE` bắt nhầm `AI researcher` thành `location`.
   - *Cách sửa:* Thêm `newline="\n"` cho `write_text`/`edit_text`; bổ sung `"và làm"` vào pattern nghề nghiệp; yêu cầu fallback địa danh chưa biết trong `_LOC_UPDATE_RE` phải có từ khóa nơi ở tường minh (`sống ở`, `sang ở`, `chuyển nhà`, `nơi ở`) thay vì `"chuyển sang"` chung chung.
   - *Kiểm chứng lại:* Chạy lại `test_lab.py -q` $\rightarrow$ toàn bộ **54/54 test pass**.

---

## Bonus và tự đánh giá

### Phần Bonus đã thực hiện (tách riêng khỏi 100 điểm bắt buộc)

Log chạy thật riêng cho phần Bonus: [`lab/results/bonus-b1-b2.txt`](../../lab/results/bonus-b1-b2.txt) (không chứa secret; tái hiện bằng lệnh `.venv\Scripts\python.exe lab/tools/test_lab.py lab/tests/student -k "bonus" -v`).

1. **B1 — Confidence threshold có tác dụng (+3đ):**
   - *Triển khai:* `extract_profile_updates_with_confidence()` trong `lab/src/memory_store.py` gán độ tin cậy cao ($\ge 0.88$) cho lời khẳng định/đính chính trực tiếp và phạt `-0.45` (còn $\approx 0.45$) cho câu suy đoán/mơ hồ (`có lẽ`, `hình như`, `chắc là`, `đang cân nhắc`). `AdvancedAgent._extract_accepted_updates()` lọc theo `self.config.confidence_threshold` (mặc định `0.7`).
   - *Đối chứng trước/sau (`test_bonus_b1_confidence_threshold_filters_uncertain_facts`):* Cùng hai câu suy đoán (`"Có lẽ sang năm mình sẽ chuyển sang sống ở Singapore."`, `"Hình như đồ uống yêu thích là matcha latte."`), khi đặt `confidence_threshold=0.7` cả hai đều bị chặn và hồ sơ giữ nguyên nơi ở chắc chắn (`Quy Nhơn`); khi hạ xuống `confidence_threshold=0.3`, cả hai được chấp nhận ghi vào `User.md`.
   - *Lợi ích/rủi ro:* Giảm nhiễu hồ sơ từ phát ngôn không chắc chắn, nhưng nếu ngưỡng đặt quá cao có thể bỏ sót các sở thích người dùng diễn đạt khiêm tốn.
2. **B2 — Memory decay có kiểm soát (+3đ):**
   - *Triển khai:* `DecayingFact` và `MemoryDecayPolicy` trong `lab/src/memory_store.py` (tích hợp opt-in vào `AdvancedAgent` qua `enable_memory_decay` / `advance_day` bằng đồng hồ số xác định, không ảnh hưởng core benchmark). Công thức suy giảm theo thời gian kết hợp củng cố tần suất: $\text{strength}(t) = \min(1.0,\; \text{base} \cdot 0.5^{\Delta t / h} + \alpha \ln(1 + (c - 1)))$, với $h$ là `half_life_days`, $\Delta t$ là số ngày trôi qua, $c$ là số lần nhắc lại, $\alpha$ là `frequency_boost`. Các trường trong `pinned_keys` (như `name`) được miễn decay.
   - *Đối chứng (`test_bonus_b2_memory_decay_deterministic_clock_and_reinforcement`):* Học 3 fact tại ngày 0 (`name`, `location`, `favorite_drink`); ngày 25 nhắc lại `location`; đến ngày 60 với `half_life_days=30, min_strength=0.35`, `name` (pinned) và `location` ($\approx 0.549 \ge 0.35$) vẫn nhớ đúng, còn `favorite_drink` ($0.25 < 0.35$) bị loại bỏ.
   - *Phân tích rủi ro:* Decay giúp ngăn `User.md` lưu mãi thông tin lỗi thời, nhưng **rủi ro lớn nhất là quên mất các fact ít được nhắc lại nhưng vẫn còn đúng** (ví dụ sở thích đồ uống hay dị ứng thực phẩm người dùng chỉ nói một lần). Do đó thực tế cần phân loại fact cốt lõi (`pinned_keys`) tách biệt với fact ngắn hạn.
3. **B3 — Live mode:** **Không thực hiện** (`+0/4đ`). Toàn bộ bài nộp chạy offline 100%, không chứa API key hay `.env`.

### Bảng tự đánh giá theo Rubric

| Phần | Mã | Tiêu chí | Điểm tự chấm | Tối đa | Ghi chú |
|---|---|---|---:|---:|---|
| Bắt buộc | C1 | Estimator dùng chung, ổn định | 5 | 5 | Pass `cp1`, dùng chung 2 agent |
| Bắt buộc | C2 | CRUD hồ sơ & bảo vệ đường dẫn user | 10 | 10 | Pass CRUD, isolation, path containment, LF byte-exact |
| Bắt buộc | C3 | Compact có tác dụng & giữ fact cũ | 15 | 15 | Giữ recent, kế thừa `[Facts]`/`[Topics]`, giảm 59% prompt |
| Bắt buộc | C4 | Baseline & bộ đếm token | 10 | 10 | Nhớ cùng thread, quên thread mới, không tạo `User.md` |
| Bắt buộc | C5 | Advanced persistent recall | 15 | 15 | Đọc từ đĩa sau restart, prompt gồm profile+summary+recent |
| Bắt buộc | C6 | Correction, nhiễu, tách user | 10 | 10 | Đính chính sạch, bỏ câu hỏi/đi họp/đùa, test ngoài dataset |
| Bắt buộc | C7 | Định nghĩa 6 chỉ số & công thức quality | 10 | 10 | Đủ 6 cột, NFC+casefold, công thức quality 0–5 rõ giới hạn |
| Bắt buộc | C8 | Giao thức benchmark thống nhất | 10 | 10 | Spy test pass, fresh recall thread, state tạm lặp lại 2 lần |
| Bắt buộc | C9 | 4 test cá nhân có assertion thật | 5 | 5 | 4 test cốt lõi + 1 test ngoài dataset đều pass |
| Bắt buộc | C10 | Báo cáo và bằng chứng chạy thật | 10 | 10 | Đúng tên file, đủ 2 bảng, log thật, `FROZEN OK` |
| **Tổng bắt buộc** | **C1–C10** | | **100** | **100** | |
| Bonus riêng | B1 | Confidence threshold có tác dụng | +3 | +3 | Có đối chứng `0.7` vs `0.3`, log `bonus-b1-b2.txt` |
| Bonus riêng | B2 | Memory decay có kiểm soát | +3 | +3 | Clock xác định, đối chứng recall & phân tích rủi ro quên |
| Bonus riêng | B3 | Live mode | +0 | +4 | Không thực hiện |
| **Tổng bonus** | **B1–B3** | | **+6** | **+10** | Ghi riêng, không thay thế phần bắt buộc |

- **Phần còn thiếu / giới hạn hiện tại:** Không thực hiện Bonus B3 (Live mode) nên chưa có đối chứng với LLM thật và hóa đơn API thực tế; bộ trích xuất fact hiện dùng rule/regex xác định cho tiếng Việt nên vẫn có giới hạn trước các câu nói ẩn dụ hoặc ngữ cảnh phức tạp ngoài mẫu đã thiết kế.

---

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI và phạm vi hỗ trợ:** Sử dụng trợ lý AI coding (Antigravity / Gemini) để đọc rà soát tài liệu đề, thiết kế cấu trúc trích xuất theo mệnh đề tiếng Việt, viết khung code/test và chẩn đoán 3 lỗi biên (regex `"nghiệp mới"`, `is_recall_query` đa câu, và CRLF/fallback địa danh).
- **Cách tự kiểm chứng:** Toàn bộ mã nguồn được chạy thật trong `.venv` cục bộ bằng `check_frozen.py`, `test_lab.py` (54/54 pass), chạy lặp `benchmark.py` hai lần độc lập, và kiểm tra từng lượt trích xuất trên 117 turns của cả hai bộ dữ liệu cùng bộ test ngoài dataset.
- **Tài liệu tham khảo:** Các tài liệu chuẩn trong repo (`docs/RULES.md`, `docs/contracts.md`, `docs/CHECKPOINTS.md`, `docs/RUBRIC.md`, `docs/student_guide.md`, `docs/SUBMISSION.md`) và helper tiếng Việt `lab/src/vi_text.py`.
- **Khó khăn & quyết định thiết kế có thể tự giải thích:**
  - Khó khăn lớn nhất là xử lý tiếng Việt tự nhiên khi cùng một câu vừa có đính chính vừa có thông tin cũ/nhiễu (ví dụ `"chuyển sang AI researcher"` dễ nhầm với `"chuyển sang sống ở Lào Cai"`), và bảo toàn fact đầu tiên sau 20+ lần compact mà không làm summary phình to.
  - Quyết định tách mệnh đề trước khi phân loại khẳng định/phủ định và tách summary thành `[Facts]` (ghim) + `[Topics]` (giới hạn `max_items`) giải quyết đồng thời bài toán độ chính xác recall lẫn mục tiêu giảm 59% prompt tokens ở Stress test.
