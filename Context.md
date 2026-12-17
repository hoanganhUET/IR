Đề tài liên quan đến phần Intelligent Routing của Token Factory, bao gồm:
1. Thuật toán để điều phối, chọn ra Provider cung cấp tốt nhất
2. Thuật toán điều phối request đến model tương ứng với độ phức tạp của câu hỏi (cần fine tune 1 mô hình nhỏ để ra quyết định)

Đề tài Benchmark LLM
LLM Benchmark Engine – Hệ thống đánh giá hiệu năng và chất lượng mô hình AI
Hệ thống không chỉ thực hiện benchmark mà còn có khả năng dự đoán hiệu năng và đề xuất cấu hình triển khai tối ưu.
1. Performance Benchmark: Triển khai model thực tế rồi đo input/output throughput, TTFT, TPOT, latency, concurrency, GPU utilization.
2. Performance Prediction: Chưa cần triển khai đầy đủ, nhập GPU + model + vLLM config + workload rồi dự đoán hiệu năng bằng simulator hoặc predictive model.
3. Model Quality Evaluation: Đánh giá model trên public benchmark và tập dữ liệu nội bộ, đồng thời kiểm tra sự suy giảm chất lượng khi thay đổi quantization hoặc serving config

Định hướng đã bàn:
+ Lấy các dataset liên quan đến toán học, vật lý, sinh học, y tế...
Tham khảo các bài liên quan
+ RouterArena: An Open Platform for Comprehensive Comparison of LLM Routers
+ The Routing Plateau: Understanding the Accuracy Limits of LLM Routers
+ gsm8k, MATH & SVAMP & GSM-HARD
+ UGPhysics, PHYSICS
+ ...
Để biết phải lấy các dataset nào?

---

## Các lệnh thiết lập & chạy cào Dataset (Nhóm 1: Domain A–H)

### 1. Thiết lập & kích hoạt môi trường ảo (`.venv`)
```bash
# Tạo mới .venv (nếu chưa có) và cài pip + thư viện không cần sudo/apt
python3 -m venv --without-pip .venv
pip --python .venv/bin/python install pip -r requirements.txt

# Kích hoạt môi trường mỗi khi mở terminal mới
source .venv/bin/activate
```

### 2. Kiểm tra danh mục, Dry-run & Unit test
```bash
# Xem toàn bộ 58 cấu hình dataset (8 nhóm A–H), key, độ khó và trạng thái gated
python scripts/crawl_domain_datasets.py --list

# Xem trước kế hoạch tải Giai đoạn 1 (không kết nối mạng)
python scripts/crawl_domain_datasets.py --stage 1 --dry-run

# Chạy bộ unit test kiểm tra registry & normalizer
python -m unittest discover -s tests -v
```

### 3. Các lệnh cào & chuẩn hóa dữ liệu
```bash
# Chạy thử nhanh Giai đoạn 1 (Core STEM), giới hạn 200 mẫu/split, bỏ qua repo gated và gộp file
python scripts/crawl_domain_datasets.py --stage 1 --max-samples 200 --skip-gated --merge

# Tải đầy đủ Giai đoạn 1 (Toán, Vật lý, Sinh học, Y tế lõi)
python scripts/crawl_domain_datasets.py --stage 1 --skip-gated --merge

# Tải theo nhóm lĩnh vực tự chọn
# Các domain hợp lệ: math, physics, biology, medicine, chemistry_stem,
#                    coding, reasoning_instruction_tools_longctx, law_finance_social_safety
python scripts/crawl_domain_datasets.py --domains math physics biology medicine --merge
python scripts/crawl_domain_datasets.py --domains coding reasoning_instruction_tools_longctx --merge

# Tải chỉ định một vài dataset cụ thể hoặc lọc theo độ khó (easy | medium | hard)
python scripts/crawl_domain_datasets.py --datasets gsm8k math_500 ugphysics humaneval bbh
python scripts/crawl_domain_datasets.py --domains math --difficulties hard

# Tải toàn bộ 8 nhóm A–H (kèm HF_TOKEN cho các repo gated: GPQA, HLE, WildGuardMix)
export HF_TOKEN=hf_xxxxxxxxxxxxx
python scripts/crawl_domain_datasets.py --merge

# Tải lại từ đầu (ghi đè dataset đã tải, ví dụ sau khi bỏ giới hạn --max-samples) và lưu thêm bản raw
python scripts/crawl_domain_datasets.py --stage 1 --overwrite --save-raw --merge
```

### 4. Kết quả đầu ra (`data/domain/`)
* `data/domain/<domain>/<dataset_key>/normalized.jsonl` — dữ liệu chuẩn hóa thống nhất.
* `data/domain/<domain>/<dataset_key>/metadata.json` — thống kê số bản ghi, phân bố độ khó, trạng thái tải.
* `data/domain/manifest.json` — báo cáo tổng hợp toàn đợt chạy.
* `data/domain/all_normalized.jsonl` — file gộp toàn bộ (đã tự khử trùng lặp khi dùng `--merge`).

### 5. Ghi chú rà soát dữ liệu & các Dataset đã loại bỏ / Gated
* **3 dataset đã loại bỏ khỏi registry & ổ đĩa do lỗi link/định dạng trên Hugging Face:**
  1. `bioasq` (`bigbio/bioasq_task_b`) — Dùng loading script BigBio cũ chia config lẻ theo năm và yêu cầu tải file gốc thủ công; nhóm Y tế đã có sẵn >215k mẫu sạch từ `PubMedQA`, `MedMCQA`, `MMLU Medicine`, `MedQA`, `MedXpertQA`, `HealthBench`.
  2. `ifeval` (`google/IFEval`) — Repo dùng kiểu Arrow feature mới `'Json'` trong metadata không tương thích với `datasets < 4.0` (`ValueError: Feature type 'Json' not found`).
  3. `bfcl` (`gorilla-llm/Berkeley-Function-Calling-Leaderboard`) — Repo Hugging Face không chứa file Parquet/JSONL dữ liệu chuẩn (`DataFilesNotFoundError`), khiến snapshot chỉ chứa file metadata cây thư mục.
* **Các repo đã tinh chỉnh tự động:**
  * `arena_hard`: Chuyển link chính sang `lmarena-ai/arena-hard-auto-v0.1` (500 mẫu chuẩn Parquet, do repo gốc `lmarena-ai/arena-hard-auto` lỗi schema generate).
  * `healthbench` (`openai/healthbench`): Tải qua `snapshot_download` (39.182 mẫu sạch); đã cập nhật crawler bỏ qua thư mục ẩn `.cache/` khi quét snapshot.
  * `lab_bench` (`futurehouse/lab-bench`): Tải công khai bình thường (1.542 mẫu text-only), đã bỏ cờ `gated`.
* **4 cấu hình Gated (link sống, chỉ tải khi accept điều khoản trên web & có `HF_TOKEN`; dùng `--skip-gated` nếu bỏ qua):**
  * `gpqa_diamond_biology` & `gpqa_diamond` (`Idavidrein/gpqa`)
  * `hle` (`cais/hle`)
  * `wildguardmix` (`allenai/wildguardmix`)
* **Thống kê bộ dữ liệu sạch hiện có (`data/domain/`):** 54/54 cấu hình non-gated tải thành công (`status = ok`), tổng cộng **888.403** bản ghi riêng lẻ → **724.575** bản ghi sau khi gộp & khử trùng lặp trong `data/domain/all_normalized.jsonl` (`easy`: 242.339 | `medium`: 373.911 | `hard`: 108.325).

### 6. Bộ dữ liệu cân bằng 8 Domain sẵn sàng cho Empirical Labeling (`data/balanced/`)
* **Thiết kế & Phân bố chuẩn (Đã Audit PASS):**
  * Phủ đủ **8 nhóm Domain (A–H)** (`5.000 mẫu/domain × 8 = 40.000 mẫu`): `train` **32.000** (`25.000` Open / `7.000` MCQ), `validation` **4.000** (`3.125` Open / `875` MCQ), `test` **4.000** (`3.125` Open / `875` MCQ).
  * **Tỷ lệ Tự luận (Open-Ended) 78,1% (`31.250`) : Hard Shuffled MCQ 21,9% (`8.750`)** — khớp tuyệt đối `3.750 Open / 1.250 MCQ` (75% / 25%) trên cả 7 domain kiến thức–suy luận–luật–tài chính và `5.000 Open / 0 MCQ` (100% Open) ở `coding`.
  * **Đa dạng hóa nguồn (35 nguồn con sạch, không còn lệch 1 nguồn duy nhất):**
    * **Math (`5.000`):** `gsm8k` (1.431), `aqua_rat` (1.250), `ncert_math` (1.006), `hendrycks_math` (905, đã trích `\boxed{...}`), `svamp` (408).
    * **Physics (`5.000`):** `camel_physics` (2.377), `osr_physics_open` (1.373), `ai2_arc` (709), `osr_physics` (541).
    * **Biology (`5.000`):** `camel_biology` (1.905), `osr_biology_open` (1.845), `osr_biology` (1.250).
    * **Chemistry & STEM (`5.000`):** `camel_chemistry` (2.070), `osr_chemistry_open` (1.680), `osr_chemistry` (1.250).
    * **Medicine (`5.000`):** `medical_o1` (1.249), `medquad` (1.047), `medmcqa` (957), `medqa_open` (800), `pubmedqa` (654), `medqa` (293).
    * **Coding (`5.000`):** `code_alpaca` (2.479), `magicoder` (1.653), `taco_verified` (800, lọc bỏ bài có hình `picture_num > 0`), `mbpp_train` (68).
    * **Reasoning / Long-Ctx (`5.000`):** `triviaqa` (1.665), `race_high_open` (1.515), `hellaswag` (667), `race_high` (583), `hotpotqa` (570).
    * **Law / Finance / Social (`5.000`):** `legal_qa` (1.627), `finance_alpaca` (1.579), `case_hold` (1.250), `finqa` (530, đã ghép đủ ngữ cảnh + bảng `Table:` dạng `" | "`), `legalbench` (14, chỉ giữ config QA tự thân kèm ngữ cảnh).
  * **Làm sạch & chuẩn hóa toàn diện:**
    * Tự động chuyển MCQ đủ dữ kiện thành tự luận (`osr_*_open`, `medqa_open`, `race_high_open`); loại bỏ `SciQ`, `ARC-Easy`, `WinoGrande` 2 lựa chọn, câu học thuộc ngắn (`medmcqa < 100` ký tự / nhãn đề thi, `medquad < 45` ký tự), loại 100% ký tự CJK ở cả `prompt` lẫn `answer_text` (`0` mẫu CJK), `0` mẫu chứa `[asy]`, `0` prompt `< 25` ký tự.
    * Shuffle cố định `choices` theo hash `id` cho toàn bộ 10 nguồn MCQ (`answer_index` phân bố phẳng hoàn toàn).
    * Không gán nhãn `difficulty` tĩnh — sẵn sàng cho bước empirical labeling trên dàn model open-source & frontier (`Gemini`, `Claude`, `GPT`).
  * **Chống rò rỉ dữ liệu nghiêm ngặt (`check_balance --strict-holdouts` PASS, 43/43 unit test PASS):** Chỉ mục nén `uint64` (windowed 13-gram, đỉnh RAM ~2 GiB) bảo vệ **269.551** mẫu eval/holdout (**23.715.780** 13-gram duy nhất từ `RouteWorks/RouterArena` + toàn bộ split eval & 33 benchmark eval-only trong `data/domain/`), đã loại **11.971** mẫu trùng 13-gram, **136** mẫu trùng exact và **727** mẫu trùng template/format.
* **Lệnh tái tạo & kiểm tra (chạy tách từng lệnh để giữ RAM ổn định ~2 GiB):**
```bash
# Bước 1: Tải các file train bổ trợ (CAMEL-AI, OpenSciReasoning, MedQuAD, Medical-O1, NCERT, AQuA-RAT, CodeAlpaca, Magicoder, TACO-verified, MBPP, RACE-High, CaseHOLD, Finance-Alpaca, Open-Australian-Legal-QA) và holdout RouterArena
.venv/bin/python -m scripts.balance_dataset --download --prepare-only

# Bước 2: Build bộ cân bằng 8 domain (mặc định 5.000 mẫu/domain = 40.000 mẫu)
.venv/bin/python -m scripts.balance_dataset --per-domain 5000

# Bước 3: Audit chống rò rỉ chéo split, kiểm tra tính nhất quán MCQ và khớp phân bố
.venv/bin/python -m scripts.check_balance --strict-holdouts
```


