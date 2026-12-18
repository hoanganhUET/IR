"""Build an 8-domain balanced dataset (~75% Open-Ended, ~25% Hard Shuffled MCQ) for empirical routing & benchmarking."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
import re
import resource
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .domain_registry import DATASET_BY_KEY
from .normalizer import InvalidPrompt, clean_text, extract_boxed, normalize_record
from .screen_training import EVAL_ONLY_DATASETS, Index, questions, rows, training

BASE = Path("data")
FIELDS = ("id", "domain", "prompt", "choices", "answer_index", "answer_text")
DOMAINS = (
    "math",
    "physics",
    "biology",
    "chemistry_stem",
    "medicine",
    "coding",
    "reasoning_instruction_tools_longctx",
    "law_finance_social_safety",
)

# Coding is naturally 100% open-ended synthesis/debugging; all other 7 domains target ~75% Open / ~25% Hard MCQ.
DOMAIN_MCQ_RATIO = {
    "math": 0.25,
    "physics": 0.25,
    "biology": 0.25,
    "chemistry_stem": 0.25,
    "medicine": 0.25,
    "coding": 0.0,
    "reasoning_instruction_tools_longctx": 0.25,
    "law_finance_social_safety": 0.25,
}

SCIENCE = {
    "physics": ("4f160acaaabc6ebae25fe0113918f20eca99de67", 19268),
    "biology": ("add8c0cc0584513e2f4bf4982a06f75461d30da9", 19685),
    "chemistry": ("d9cbe3bd11926ef81ca648b418bad8b73e031d63", 19134),
}

# Direct HTTP file downloads (pinned commit hashes)
RAW_URL_SOURCES = {
    "medquad.parquet": (
        "lavita/MedQuAD",
        "84ea67f83cec9692ad254eaa02c9731b24ecfe4c",
        "data/train-00000-of-00001-e36383d177026d53.parquet",
    ),
    "ncert0.parquet": (
        "vibhuiitj/Exercise-Synthetic-split-ncert-chapter-mapped_filtered_difficulty_scored",
        "b81cf5c321127fa84d446f6f23ec44d6dd156c10",
        "data/train-00000-of-00005.parquet",
    ),
    "ncert1.parquet": (
        "vibhuiitj/Exercise-Synthetic-split-ncert-chapter-mapped_filtered_difficulty_scored",
        "b81cf5c321127fa84d446f6f23ec44d6dd156c10",
        "data/train-00001-of-00005.parquet",
    ),
    **{
        f"{key}.jsonl": (f"TerryJCZhang/OpenSciReasoning-{key.title()}-20K", rev, "data/train.jsonl")
        for key, (rev, _) in SCIENCE.items()
    },
}

# Standard HF Hub training splits saved as local parquet supplements
HF_DATASET_SOURCES = {
    "aqua_rat.parquet": ("deepmind/aqua_rat", "raw", "train"),
    "magicoder.parquet": ("ise-uiuc/Magicoder-OSS-Instruct-75K", None, "train"),
    "code_alpaca.parquet": ("HuggingFaceH4/CodeAlpaca_20K", None, "train"),
    "taco_verified.parquet": ("likaixin/TACO-verified", None, "train"),
    "mbpp_train.parquet": ("google-research-datasets/mbpp", "full", "train"),
    "case_hold.parquet": ("coastalcph/lex_glue", "case_hold", "train"),
    "finance_alpaca.parquet": ("gbharti/finance-alpaca", None, "train"),
    "legal_qa.parquet": ("isaacus/open-australian-legal-qa", "default", "train"),
    "race_high.parquet": ("ehovy/race", "high", "train"),
    "medical_o1.parquet": ("FreedomIntelligence/medical-o1-reasoning-SFT", "en", "train"),
}

# CAMEL-AI science repos pack 20k individual JSON files in a zip; extract directly with zipfile to avoid HF O(N^2) seek
CAMEL_ZIP_SOURCES = {
    "camel_physics.parquet": ("camel-ai/physics", "physics.zip"),
    "camel_biology.parquet": ("camel-ai/biology", "biology.zip"),
    "camel_chemistry.parquet": ("camel-ai/chemistry", "chemistry.zip"),
}

LEGALBENCH_SELF_CONTAINED_CONFIGS = {
    "contract_qa",
    "consumer_contracts_qa",
    "nys_judicial_ethics",
    "international_citizenship_questions",
    "ucc_v_common_law",
}

# Shards 0–1 of the NCERT export only contain Mathematics (Class 9–12 `*emh` + Class 6–8 Ganita Prakash `*egp`).
# Science prefixes are kept so future shards are picked up automatically if they contain them.
NCERT_SUBJECT_PREFIXES = {
    "fegp": "math",
    "gegp": "math",
    "hegp": "math",
    "iemh": "math",
    "jemh": "math",
    "kemh": "math",
    "lemh": "math",
    "keph": "physics",
    "leph": "physics",
    "kech": "chemistry_stem",
    "lech": "chemistry_stem",
    "kebo": "biology",
    "lebo": "biology",
}

PREFIX = "Solve the following problem. Make sure to put the answer (and only answer) inside \\boxed{}."
BAD = re.compile(
    r"(?i)\b(?:see|shown in|refer to|following|below) (?:the )?(?:figure|image|diagram)\b|"
    r"(?:figure|diagram|image) (?:below|above|shown|provided)|\b(?:in the picture|the picture shows)\b|"
    r"[一-龥]|<image>|!\[.*?\]\(|\[asy\]|(?:^|\n)\s*(?:solution|correct answer|answer)\s*:"
)

AI_REFUSAL_RE = re.compile(
    r"(?i)\b(?:as an ai|i am an ai|i cannot answer|i'm sorry,?\s*(?:but )?i (?:cannot|can't)|"
    r"i apologize,?\s*(?:but )?i|cannot provide medical advice|not enough information provided)\b"
)

DEGEN_REPEAT_RE = re.compile(r"(.{1,6}\n)\1{8,}")


def _is_letter_only_choices(choices: Optional[List[str]]) -> bool:
    """Detect missing-image MCQs whose choices are only bare letters like ['A', 'B', 'C', 'D']."""
    return bool(choices) and all(len(str(c).strip()) == 1 and str(c).strip().upper() in "ABCDE" for c in choices)

CJK_RE = re.compile(r"[\u4e00-\u9fff]")

# Detects stems that explicitly depend on reading the multiple-choice option list
OPTION_DEPENDENT_RE = re.compile(
    r"(?i)\b(?:"
    r"which (?:one |ones |\w+ )?of the following|(?:of|from|among) the following|"
    r"the following (?:statements?|options?|choices?|pairs?|reactions?|"
    r"equations?|processes?|conditions?|factors?|properties|characteristics|graphs?|expressions?|assertions?|"
    r"descriptions?|combinations?|sequences?|mechanisms?|scenarios?|conclusions?|explanations?|findings?|diagrams?|"
    r"drugs?|tests?|numbers?)|"
    r"following (?:statements?|options?|choices?|pairs?|reactions?|equations?|"
    r"processes?|conditions?|factors?|properties|characteristics|graphs?|expressions?|assertions?|"
    r"descriptions?|combinations?|sequences?|mechanisms?|scenarios?|conclusions?|explanations?|findings?)|"
    r"which (?:statement|option|choice|description|explanation|conclusion|scenario|assertion|"
    r"graph|diagram|equation|expression|pair|combination|sequence|reaction|mechanism|"
    r"condition|factor|property|characteristic|finding|outcome|response|action|"
    r"one|of these|of the above|is true|is false|is correct|is incorrect|is not|best describes|"
    r"best explains|best represents|most accurately|most likely|most appropriate)|"
    r"the above statements?|statements? (?:i|1) and (?:ii|2)|both (?:i|1) and (?:ii|2)|"
    r"select the (?:correct|best|most|appropriate|false|incorrect)|"
    r"choose the (?:correct|best|most|appropriate|false|incorrect)|"
    r"identify the (?:correct|false|incorrect)|"
    r"all of the (?:following|above)|none of the (?:following|above)|"
    r"true or false|correct statement|incorrect statement|false statement|not true|not correct|except"
    r")\b|_{3,}"
)

EXAM_TAG_RE = re.compile(r"(?i)\b(?:AIIMS|NEET|PGI|JIPMER|FMGE|AIPGMEE)\b|\b(?:March|Nov|May|Jan|Feb)\s*20\d{2}\b")

OPTION_REF_ANSWER_RE = re.compile(
    r"(?i)\b(?:all of the above|none of the above|both [a-e] and [a-e]|neither [a-e] nor [a-e]|option [a-j])\b"
)

DIRECT_QUESTION_RE = re.compile(
    r"(?i)(?:\?\s*$|\b(?:calculate|compute|determine|find|evaluate|estimate|derive|solve|what|how many|how much)\b)"
)

# Finance-Alpaca appends ~52k generic Stanford Alpaca rows after row ~17,100 (first 17,000 are ~98.5% pure FiQA finance).
FINANCE_ALPACA_MAX_IDX = 17000

AQUA_PREFIX_RE = re.compile(r"^\s*(?:\([A-Ea-e]\)|[A-Ea-e]\s*[).:\]])\s*")


def _clean_aqua_choice(raw: str) -> str:
    """Strip AQuA-RAT option prefix (including nested double prefixes like 'A)(a) $5,000' or 'B)b) 601')."""
    s = clean_text(AQUA_PREFIX_RE.sub("", str(raw)))
    if not re.search(r"(?i)(?:\(b\)|\bb\))", s[3:]):
        s = clean_text(AQUA_PREFIX_RE.sub("", s))
    return s

TACO_IMAGE_RE = re.compile(
    r"(?i)(?:!\[|<img|\[asy\]|\b(?:shown in the figure|in the figure below|the diagram below|"
    r"see figure|refer to the figure|as shown below|the graph below|the picture below)\b)"
)

# RACE-High questions that are ambiguous or cloze-style without the 4 MCQ options
RACE_AMBIGUOUS_OPEN_RE = re.compile(
    r"(?i)(?:_|best title|main idea|mainly (?:about|tells?|talks?)|"
    r"can be inferred|we can (?:infer|conclude|learn)|can learn from|"
    r"(?:what|which) is true|not mentioned|according to the passage,?\s*which|"
    r"if the passage continues|most probably|probably comes from|written for|purpose of the passage|"
    r"author.?s attitude|tone of the passage|best describes|most properly put|put the sentence|"
    r"refers to|underlined word|closest in meaning|can replace|stands for)"
)

RACE_STRICT_WH_RE = re.compile(
    r"(?i)^(?:who|when|where|why|how (?:many|much|long|old|far)|"
    r"what(?:'s| is| was| are| were| did| does| do| kind of| year| time| name| color| percentage| number))\b"
)


def is_convertible_race_open(query: str, answer_text: str) -> bool:
    """Only convert unambiguous, non-cloze WH reading-comprehension questions from RACE-High to Open-Ended."""
    q = query.strip()
    if not q.endswith("?") or "_" in q:
        return False
    if RACE_AMBIGUOUS_OPEN_RE.search(q) or not RACE_STRICT_WH_RE.match(q):
        return False
    return is_convertible_to_open(q, answer_text)


def shuffle_mcq(record_id: str, choices: List[str], answer_index: int) -> Tuple[List[str], int, str]:
    """Deterministically shuffle MCQ choices by record_id so answer_index is uniform."""
    target = choices[answer_index]
    # Canonical sort first so original option position leaves zero trace, then seeded shuffle
    indexed = list(enumerate(choices))
    indexed.sort(key=lambda pair: (pair[1], pair[0]))
    rng = random.Random(f"mcq-shuffle:{record_id}")
    rng.shuffle(indexed)
    new_choices = [text for _, text in indexed]
    new_idx = new_choices.index(target)
    return new_choices, new_idx, target


def is_convertible_to_open(prompt: str, answer_text: str) -> bool:
    """Return True if an MCQ stem is self-contained and has a standalone factual/quantitative answer."""
    q = prompt.strip()
    a = answer_text.strip()
    if not q or not a or len(q) < 35 or len(a) > 180:
        return False
    if OPTION_DEPENDENT_RE.search(q) or OPTION_REF_ANSWER_RE.search(a):
        return False
    if q.endswith((":", "-", "—", ",")):
        return False
    return bool(DIRECT_QUESTION_RE.search(q))


def _sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _download_with_retries(fn, label: str, retries: int = 5) -> None:
    import time

    for attempt in range(1, retries + 1):
        try:
            fn()
            return
        except Exception as exc:
            if attempt == retries:
                raise
            wait_s = 2 ** (attempt - 1)
            print(f"[RETRY {attempt}/{retries}] {label}: {exc} (waiting {wait_s}s)", flush=True)
            time.sleep(wait_s)


def prepare(download: bool) -> Dict[str, Dict[str, str]]:
    """Ensure supplemental training files and RouterArena holdout exist (downloading if requested)."""
    sup_dir = BASE / "supplement"
    sup_dir.mkdir(parents=True, exist_ok=True)
    holdout_dir = BASE / "holdouts"
    holdout_dir.mkdir(parents=True, exist_ok=True)
    sources: Dict[str, Dict[str, str]] = {}

    for name, (repo, rev, remote) in RAW_URL_SOURCES.items():
        path = sup_dir / name
        url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{remote}"
        if download and not path.exists():
            import shutil
            from huggingface_hub import hf_hub_download

            def _fetch_raw(r=repo, rv=rev, rm=remote, dst=path):
                cached = hf_hub_download(repo_id=r, filename=rm, revision=rv, repo_type="dataset")
                tmp = dst.with_suffix(".part")
                shutil.copyfile(cached, tmp)
                tmp.replace(dst)

            print(f"[DOWNLOAD] {name} <- {repo}@{rev[:8]}:{remote}", flush=True)
            _download_with_retries(_fetch_raw, name)
        if path.exists():
            sources[name] = dict(url=url, sha256=_sha256_file(path))

    for name, (repo, cfg, split) in HF_DATASET_SOURCES.items():
        path = sup_dir / name
        ref = f"hf://datasets/{repo}/{cfg or 'default'}/{split}"
        if download and not path.exists():
            from datasets import load_dataset

            def _fetch_ds(r=repo, c=cfg, sp=split, dst=path):
                ds = load_dataset(r, c, split=sp) if c else load_dataset(r, split=sp)
                tmp = dst.with_suffix(".part")
                ds.to_parquet(str(tmp))
                tmp.replace(dst)

            print(f"[DOWNLOAD] {name} <- {ref}", flush=True)
            _download_with_retries(_fetch_ds, name)
        if path.exists():
            sources[name] = dict(url=ref, sha256=_sha256_file(path))

    for name, (repo, zip_name) in CAMEL_ZIP_SOURCES.items():
        path = sup_dir / name
        ref = f"hf://datasets/{repo}/{zip_name}"
        if download and not path.exists():
            import zipfile
            import pyarrow as pa
            import pyarrow.parquet as pq
            from huggingface_hub import hf_hub_download

            def _fetch_camel(r=repo, zf_name=zip_name, dst=path):
                cached_zip = hf_hub_download(repo_id=r, filename=zf_name, repo_type="dataset")
                msg1_list: List[str] = []
                msg2_list: List[str] = []
                topic_list: List[str] = []
                with zipfile.ZipFile(cached_zip) as zf:
                    for member in zf.namelist():
                        if not member.endswith(".json"):
                            continue
                        try:
                            obj = json.loads(zf.read(member))
                        except Exception:
                            continue
                        if isinstance(obj, dict) and obj.get("message_1") and obj.get("message_2"):
                            msg1_list.append(str(obj["message_1"]))
                            msg2_list.append(str(obj["message_2"]))
                            topic_list.append(str(obj.get("topic") or ""))
                tbl = pa.table({"message_1": msg1_list, "message_2": msg2_list, "topic": topic_list})
                tmp = dst.with_suffix(".part")
                pq.write_table(tbl, str(tmp))
                tmp.replace(dst)

            print(f"[DOWNLOAD] {name} <- {ref}", flush=True)
            _download_with_retries(_fetch_camel, name)
        if path.exists():
            sources[name] = dict(url=ref, sha256=_sha256_file(path))

    # Also ensure RouterArena evaluation holdout is pinned locally for de-contamination
    ra_marker = holdout_dir / "router_arena.parquet"
    legacy_ra = [holdout_dir / f"ir-{k}.parquet" for k in ("full", "sub_10", "robustness")]
    if download and not ra_marker.exists() and not all(p.exists() for p in legacy_ra):
        try:
            from datasets import DatasetDict, concatenate_datasets, load_dataset

            def _fetch_ra():
                loaded = load_dataset("RouteWorks/RouterArena")
                combined = concatenate_datasets(list(loaded.values())) if isinstance(loaded, DatasetDict) else loaded
                tmp = ra_marker.with_suffix(".part")
                combined.to_parquet(str(tmp))
                tmp.replace(ra_marker)

            print("[DOWNLOAD] router_arena.parquet <- RouteWorks/RouterArena", flush=True)
            _download_with_retries(_fetch_ra, "router_arena.parquet", retries=3)
        except Exception as exc:
            print(f"[WARN] RouterArena holdout download skipped: {exc}", flush=True)
    if ra_marker.exists():
        sources["router_arena.parquet"] = dict(
            url="hf://datasets/RouteWorks/RouterArena",
            sha256=_sha256_file(ra_marker),
        )

    return sources


def science_row(row: Dict[str, Any], subject: str) -> Optional[Dict[str, Any]]:
    """Parse and verify an OpenSciReasoning record with deterministic choice shuffling."""
    label = row["expected_answer"]
    checks = row.get("source_verification") or {}
    if not all(isinstance(checks.get(k), dict) for k in ("A", "B")):
        return None
    if row["domain"].lower() != subject or not row["input"].startswith(PREFIX):
        return None
    if any(
        not checks[k].get("problem_valid")
        or not checks[k].get("in_scope")
        or checks[k].get("answer") != label
        for k in ("A", "B")
    ):
        return None
    parts = re.split(r"(?m)^([A-J]):[ \t]+", row["input"][len(PREFIX) :].strip())
    labels = "".join(parts[1::2])
    if len(labels) < 3 or labels != "ABCDEFGHIJ"[: len(labels)] or label not in list(labels):
        return None
    prompt = clean_text(parts[0])
    options = [clean_text(t) for t in parts[2::2]]
    if re.search(r"(?m)^\s*(?:[A-J][:.)]|\([A-J]\))\s", "\n".join(options)):
        return None
    if not all(options) or len({" ".join(o.split()) for o in options}) != len(options) or BAD.search(row["input"]):
        return None
    raw_idx = labels.index(label)
    rec_id = f"osr:{subject}:{row['source_row_id']}"
    shuffled_opts, idx, ans_text = shuffle_mcq(rec_id, options, raw_idx)
    return dict(
        id=rec_id,
        dataset=f"osr_{subject}",
        domain="chemistry_stem" if subject == "chemistry" else subject,
        prompt=prompt,
        choices=shuffled_opts,
        answer_index=idx,
        answer_text=ans_text,
    )


_OVERSIZE_LINE_BYTES = 1_048_576
_META_MARKER = b', "metadata": {'
_META_HEAD_BYTES = 8192
_META_Q_FIELD_RE = re.compile(r'"(question|Question|input)"\s*:\s*"')


def _parse_oversize_eval_line(head_bytes: bytes, meta_pos: int, meta_head_bytes: bytes) -> Optional[Dict[str, Any]]:
    """Parse top-level fields + short metadata question keys from multi-MB JSONL lines without allocating huge blobs."""
    if meta_pos != -1:
        try:
            obj = json.loads(head_bytes[:meta_pos].decode("utf-8", errors="replace") + "}")
        except Exception:
            return None
        if isinstance(obj, dict):
            if meta_head_bytes:
                mh = meta_head_bytes.decode("utf-8", errors="replace")
                dec = json.JSONDecoder()
                extracted: Dict[str, str] = {}
                for m in _META_Q_FIELD_RE.finditer(mh):
                    key = m.group(1)
                    if key in extracted:
                        continue
                    try:
                        val, _ = dec.raw_decode(mh, m.end() - 1)
                        if isinstance(val, str) and val.strip():
                            extracted[key] = val
                    except Exception:
                        pass
                if extracted:
                    obj["metadata"] = extracted
            return obj
        return None
    try:
        obj = json.loads(head_bytes.decode("utf-8", errors="replace"))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _iter_eval_jsonl_light(jsonl_path: Path, is_eval_only: bool) -> Iterable[Dict[str, Any]]:
    """Stream eval rows from normalized.jsonl in 1MB chunks without loading 200MB+ metadata blobs into RAM."""
    chunk_size = 1 << 20
    buf = bytearray()
    meta_pos = -1
    meta_head = bytearray()
    skipping_tail = False

    def _emit() -> Optional[Dict[str, Any]]:
        nonlocal buf, meta_pos, meta_head, skipping_tail
        if not buf:
            meta_pos = -1
            meta_head.clear()
            skipping_tail = False
            return None
        raw = bytes(buf)
        mpos = meta_pos
        mhead = bytes(meta_head)
        was_skipped = skipping_tail
        buf.clear()
        meta_pos = -1
        meta_head.clear()
        skipping_tail = False
        if not raw.strip():
            return None
        if not is_eval_only and b'"split": "train"' in raw[:4096]:
            return None
        if was_skipped or len(raw) > _OVERSIZE_LINE_BYTES:
            return _parse_oversize_eval_line(raw, mpos, mhead)
        try:
            return json.loads(raw.decode("utf-8"))
        except Exception:
            return _parse_oversize_eval_line(raw, mpos, mhead)

    def _feed_segment(seg: bytes) -> None:
        nonlocal meta_pos, skipping_tail
        if not seg:
            return
        if skipping_tail:
            if len(meta_head) < _META_HEAD_BYTES:
                need = _META_HEAD_BYTES - len(meta_head)
                meta_head.extend(seg[:need])
            return
        prev_len = len(buf)
        buf.extend(seg)
        if meta_pos == -1:
            search_from = max(0, prev_len - len(_META_MARKER))
            found = buf.find(_META_MARKER, search_from)
            if found != -1:
                # Confirm this marker sits outside prompt string by testing small prefixes only when oversized
                meta_pos = found
        if meta_pos != -1 and len(buf) > _OVERSIZE_LINE_BYTES:
            # Verify truncation parses cleanly; if marker was inside prompt text, keep scanning for the real marker
            try:
                json.loads(bytes(buf[:meta_pos]).decode("utf-8", errors="replace") + "}")
                after = meta_pos + len(_META_MARKER)
                meta_head.extend(buf[after : after + _META_HEAD_BYTES])
                del buf[meta_pos:]
                skipping_tail = True
            except Exception:
                nxt = buf.find(_META_MARKER, meta_pos + len(_META_MARKER))
                meta_pos = nxt

    with jsonl_path.open("rb") as stream:
        while True:
            chunk = stream.read(chunk_size)
            if not chunk:
                break
            start = 0
            while True:
                nl = chunk.find(b"\n", start)
                if nl == -1:
                    _feed_segment(chunk[start:])
                    break
                _feed_segment(chunk[start:nl])
                rec = _emit()
                if rec is not None and not training(rec):
                    yield rec
                start = nl + 1
    rec = _emit()
    if rec is not None and not training(rec):
        yield rec


def _iter_local_raw_eval_rows() -> Iterable[Dict[str, Any]]:
    """Fast streaming read of non-training (eval/holdout) rows without running heavy re-normalization."""
    reviewed = BASE / "reviewed" / "all_normalized.jsonl"
    if reviewed.exists():
        for r in rows(reviewed):
            if not training(r):
                yield r
        return

    domain_root = BASE / "domain"
    if not domain_root.exists():
        return

    for jsonl_path in sorted(domain_root.glob("*/*/normalized.jsonl")):
        ds_key = jsonl_path.parent.name
        if ds_key not in DATASET_BY_KEY:
            continue
        is_eval_only = ds_key in EVAL_ONLY_DATASETS
        # Skip datasets that are 100% train-only splits so we don't parse multi-GB train JSONL during eval indexing
        meta_path = jsonl_path.parent / "metadata.json"
        if not is_eval_only and meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                splits_dl = [str(s).lower() for s in meta.get("splits_downloaded") or []]
                if splits_dl == ["train"]:
                    continue
            except Exception:
                pass
        yield from _iter_eval_jsonl_light(jsonl_path, is_eval_only=is_eval_only)


def _iter_local_train_rows() -> Iterable[Dict[str, Any]]:
    """Stream ONLY training-eligible rows from data/reviewed or data/domain (upgrading legacy schemas on-the-fly)."""
    reviewed_candidates = BASE / "reviewed" / "train_candidates.jsonl"
    if reviewed_candidates.exists():
        for r in rows(reviewed_candidates):
            if r.get("dataset") in {"hendrycks_math", "math_500"} and r.get("answer_text") and "\\boxed" in r["answer_text"]:
                boxed = extract_boxed(r["answer_text"])
                if boxed:
                    r = dict(r, answer_text=boxed)
            yield r
        return

    domain_root = BASE / "domain"
    if not domain_root.exists():
        return

    for jsonl_path in sorted(domain_root.glob("*/*/normalized.jsonl")):
        ds_key = jsonl_path.parent.name
        spec = DATASET_BY_KEY.get(ds_key)
        if spec is None or ds_key in {"sciq", "winogrande"} or ds_key in EVAL_ONLY_DATASETS:
            continue
        meta_path = jsonl_path.parent / "metadata.json"
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                splits_dl = [str(s).lower() for s in meta.get("splits_downloaded") or []]
                if splits_dl and "train" not in splits_dl:
                    continue
            except Exception:
                pass
        with jsonl_path.open("r", encoding="utf-8") as stream:
            for idx, line in enumerate(stream):
                if not line.strip() or '"split": "train"' not in line:
                    continue
                r = json.loads(line)
                if not training(r):
                    continue
                # Early cheap filters before re-normalizing huge datasets like medmcqa
                if ds_key == "ai2_arc" and r.get("config") == "ARC-Easy":
                    continue
                if ds_key == "medmcqa" and len(str(r.get("prompt") or "")) < 80:
                    continue
                if "answer_status" in r and "answer_text" in r:
                    if ds_key in {"hendrycks_math", "math_500"} and r.get("answer_text") and "\\boxed" in r["answer_text"]:
                        boxed = extract_boxed(r["answer_text"])
                        if boxed:
                            r = dict(r, answer_text=boxed)
                    yield r
                    continue
                raw_meta = r.get("metadata")
                if not isinstance(raw_meta, dict):
                    continue
                try:
                    upgraded = normalize_record(
                        spec=spec,
                        row=raw_meta,
                        repo_id=r.get("repo_id") or spec.repo_id,
                        config_name=r.get("config"),
                        split_name=str(r.get("split") or "train"),
                        index=idx,
                    )
                    if r.get("id"):
                        upgraded["id"] = r["id"]
                    yield upgraded
                except InvalidPrompt:
                    continue


def protected_index(strict_holdouts: bool = False) -> Index:
    """Build compact uint64 13-gram + exact de-contamination index over RouterArena and all evaluation splits."""
    protected = Index(compact=True)
    holdout_dir = BASE / "holdouts"
    holdout_files = sorted(holdout_dir.glob("*.parquet")) if holdout_dir.exists() else []
    if strict_holdouts and not holdout_files:
        raise FileNotFoundError(f"No holdout parquet files found in {holdout_dir}")
    for path in holdout_files:
        for r in rows(path):
            protected.add(questions(r))

    for r in _iter_local_raw_eval_rows():
        protected.add(questions(r))
    return protected.freeze()


def supplements(stats: Dict[str, Any]) -> Iterable[Dict[str, Any]]:
    """Yield verified training records from data/supplement across STEM, Coding, and Law."""
    folder = BASE / "supplement"

    # 1. OpenSciReasoning (Physics, Biology, Chemistry): split into de-optionized Open-Ended + Hard Shuffled MCQ
    for key, (_, expected) in SCIENCE.items():
        path = folder / f"{key}.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"Missing supplement {path}. Run with --download first.")
        n = parsed = converted_open = kept_mcq = 0
        for n, row in enumerate(rows(path), 1):
            item = science_row(row, key)
            if not item:
                continue
            parsed += 1
            if is_convertible_to_open(item["prompt"], item["answer_text"]):
                converted_open += 1
                yield dict(
                    item,
                    id=f"osr_open:{key}:{row['source_row_id']}",
                    dataset=f"osr_{key}_open",
                    choices=None,
                    answer_index=None,
                )
            else:
                kept_mcq += 1
                yield item
        if n != expected:
            raise ValueError(f"Incomplete {key} file: {n} rows")
        stats[key] = dict(read=n, parsed=parsed, open_converted=converted_open, hard_mcq=kept_mcq)

    # 2. MedQuAD (Open-Ended Medicine, >=45-char questions & capped answer length to skip 20-char glossary stubs)
    medquad_path = folder / "medquad.parquet"
    if medquad_path.exists():
        for r in rows(medquad_path):
            q = clean_text(str(r.get("question") or ""))
            a = clean_text(str(r.get("answer") or ""))
            if (
                r.get("question_type") == "information"
                and q
                and a
                and (r.get("question_focus") or "").strip()
                and len(q) >= 45
                and 40 <= len(a) <= 2500
            ):
                yield dict(
                    id=f"medquad:{r['document_source']}:{r['question_id']}",
                    dataset="medquad",
                    domain="medicine",
                    prompt=q,
                    choices=None,
                    answer_index=None,
                    answer_text=a,
                )

    # 2b. Medical-O1-Reasoning-SFT (Open-Ended clinical reasoning across difficulty tiers)
    med_o1_path = folder / "medical_o1.parquet"
    if med_o1_path.exists():
        for idx, r in enumerate(rows(med_o1_path)):
            q = clean_text(str(r.get("Question") or ""))
            a = clean_text(str(r.get("Response") or ""))
            if len(q) >= 40 and 20 <= len(a) <= 2500 and not OPTION_DEPENDENT_RE.search(q):
                yield dict(
                    id=f"medical_o1:train:{idx}",
                    dataset="medical_o1",
                    domain="medicine",
                    prompt=q,
                    choices=None,
                    answer_index=None,
                    answer_text=a,
                )

    # 2c. CAMEL-AI Science (Physics, Biology, Chemistry Open-Ended college/graduate Q&A)
    for camel_file, dom_name, ds_name in (
        ("camel_physics.parquet", "physics", "camel_physics"),
        ("camel_biology.parquet", "biology", "camel_biology"),
        ("camel_chemistry.parquet", "chemistry_stem", "camel_chemistry"),
    ):
        camel_path = folder / camel_file
        if not camel_path.exists():
            continue
        for idx, r in enumerate(rows(camel_path)):
            q = clean_text(str(r.get("message_1") or ""))
            a = clean_text(str(r.get("message_2") or ""))
            if len(q) >= 35 and 30 <= len(a) <= 2500 and not OPTION_DEPENDENT_RE.search(q):
                yield dict(
                    id=f"{ds_name}:train:{idx}",
                    dataset=ds_name,
                    domain=dom_name,
                    prompt=q,
                    choices=None,
                    answer_index=None,
                    answer_text=a,
                )

    # 3. NCERT Class 9–12 English (Math, Physics, Chemistry, Biology Open-Ended)
    for shard_name in ("ncert0.parquet", "ncert1.parquet"):
        ncert_path = folder / shard_name
        if not ncert_path.exists():
            continue
        for r in rows(ncert_path):
            uid = str(r.get("ncert_chapter_uid") or "")
            domain = NCERT_SUBJECT_PREFIXES.get(uid[:4])
            q = clean_text(str(r.get("question") or ""))
            a = clean_text(str(r.get("answer") or ""))
            if domain and q and a and len(q) >= 20 and len(a) <= 2500:
                yield dict(
                    id=f"ncert:{r['QA_uid']}",
                    dataset=f"ncert_{domain}",
                    domain=domain,
                    prompt=q,
                    choices=None,
                    answer_index=None,
                    answer_text=a,
                )

    # 4. AQuA-RAT (5-choice Algebraic Reasoning Math MCQ, prefixes stripped & shuffled)
    aqua_path = folder / "aqua_rat.parquet"
    if aqua_path.exists():
        for idx, r in enumerate(rows(aqua_path)):
            q = clean_text(str(r.get("question") or ""))
            raw_opts = r.get("options")
            correct_letter = str(r.get("correct") or "").strip().upper()
            if not q or not isinstance(raw_opts, list) or len(raw_opts) < 4 or correct_letter not in "ABCDE":
                continue
            letter_idx = "ABCDE".index(correct_letter)
            if letter_idx >= len(raw_opts):
                continue
            cleaned_opts = [_clean_aqua_choice(o) for o in raw_opts]
            if not all(cleaned_opts) or len({" ".join(o.split()) for o in cleaned_opts}) != len(cleaned_opts):
                continue
            rec_id = f"aqua_rat:train:{idx}"
            shuffled_opts, new_idx, ans_text = shuffle_mcq(rec_id, cleaned_opts, letter_idx)
            yield dict(
                id=rec_id,
                dataset="aqua_rat",
                domain="math",
                prompt=q,
                choices=shuffled_opts,
                answer_index=new_idx,
                answer_text=ans_text,
            )

    # 5. MBPP Train + Magicoder-OSS-Instruct-75K (Open-Ended Coding across difficulty spectrum)
    mbpp_path = folder / "mbpp_train.parquet"
    if mbpp_path.exists():
        for idx, r in enumerate(rows(mbpp_path)):
            q = str(r.get("text") or r.get("prompt") or "").strip()
            code = str(r.get("code") or "").strip()
            tests = r.get("test_list") or []
            if not q or not code:
                continue
            hint = f"\n\nExample test: `{tests[0]}`" if isinstance(tests, list) and tests else ""
            yield dict(
                id=f"mbpp_train:full:train:{r.get('task_id', idx)}",
                dataset="mbpp_train",
                domain="coding",
                prompt=q + hint,
                choices=None,
                answer_index=None,
                answer_text=code,
            )

    magicoder_path = folder / "magicoder.parquet"
    if magicoder_path.exists():
        for idx, r in enumerate(rows(magicoder_path)):
            q = str(r.get("problem") or "").strip()
            sol = str(r.get("solution") or "").strip()
            if len(q) < 30 or len(q) > 4500 or len(sol) < 20 or len(sol) > 3500:
                continue
            yield dict(
                id=f"magicoder:train:{idx}",
                dataset="magicoder",
                domain="coding",
                prompt=q,
                choices=None,
                answer_index=None,
                answer_text=sol,
            )

    code_alpaca_path = folder / "code_alpaca.parquet"
    if code_alpaca_path.exists():
        for idx, r in enumerate(rows(code_alpaca_path)):
            q = str(r.get("prompt") or r.get("instruction") or "").strip()
            extra_in = str(r.get("input") or "").strip()
            if extra_in and extra_in not in q:
                q = f"{q}\n\nInput:\n{extra_in}"
            sol = str(r.get("completion") or r.get("output") or "").strip()
            if len(q) < 25 or len(q) > 3500 or len(sol) < 15 or len(sol) > 3000:
                continue
            yield dict(
                id=f"code_alpaca:train:{idx}",
                dataset="code_alpaca",
                domain="coding",
                prompt=q,
                choices=None,
                answer_index=None,
                answer_text=sol,
            )

    taco_path = folder / "taco_verified.parquet"
    if taco_path.exists():
        for idx, r in enumerate(rows(taco_path, columns=["question", "solutions", "picture_num"])):
            pic = r.get("picture_num")
            if pic not in (None, 0, "0", False):
                continue
            q = str(r.get("question") or "").strip()
            sols = r.get("solutions")
            if isinstance(sols, str):
                try:
                    sols = json.loads(sols)
                except Exception:
                    sols = [sols]
            sol = ""
            if isinstance(sols, list):
                for s in sols:
                    if isinstance(s, str) and 20 <= len(s.strip()) <= 3500:
                        sol = s.strip()
                        break
            if len(q) < 40 or len(q) > 4500 or not sol or TACO_IMAGE_RE.search(q):
                continue
            yield dict(
                id=f"taco_verified:train:{idx}",
                dataset="taco_verified",
                domain="coding",
                prompt=q,
                choices=None,
                answer_index=None,
                answer_text=sol,
            )

    # 5b. RACE-High (split into Open-Ended reading comprehension + 4-choice Hard MCQ)
    race_path = folder / "race_high.parquet"
    if race_path.exists():
        for idx, r in enumerate(rows(race_path)):
            art = clean_text(str(r.get("article") or ""))
            query = clean_text(str(r.get("question") or ""))
            opts = r.get("options")
            corr = str(r.get("answer") or "").strip().upper()
            corr_idx = "ABCD".index(corr) if corr in "ABCD" else -1
            if (
                len(art) < 100
                or len(art) > 3500
                or not query
                or not isinstance(opts, list)
                or len(opts) != 4
                or not 0 <= corr_idx < 4
            ):
                continue
            cleaned_opts = [clean_text(str(o)) for o in opts]
            if not all(cleaned_opts) or len({" ".join(o.split()) for o in cleaned_opts}) != 4:
                continue
            full_prompt = f"{art}\n\nQuestion: {query}"
            raw_ans = cleaned_opts[corr_idx]
            if is_convertible_race_open(query, raw_ans):
                yield dict(
                    id=f"race_high_open:train:{idx}",
                    dataset="race_high_open",
                    domain="reasoning_instruction_tools_longctx",
                    prompt=full_prompt,
                    choices=None,
                    answer_index=None,
                    answer_text=raw_ans,
                )
            else:
                rec_id = f"race_high:train:{idx}"
                shuffled_opts, new_idx, ans_text = shuffle_mcq(rec_id, cleaned_opts, corr_idx)
                yield dict(
                    id=rec_id,
                    dataset="race_high",
                    domain="reasoning_instruction_tools_longctx",
                    prompt=full_prompt,
                    choices=shuffled_opts,
                    answer_index=new_idx,
                    answer_text=ans_text,
                )

    # 6b. Finance-Alpaca (pure FiQA finance slice: rows 0..17,000) & Open Australian Legal QA (with court snippet)
    fin_alp_path = folder / "finance_alpaca.parquet"
    if fin_alp_path.exists():
        for idx, r in enumerate(rows(fin_alp_path)):
            if idx >= FINANCE_ALPACA_MAX_IDX:
                break
            instr = clean_text(str(r.get("instruction") or ""))
            extra = clean_text(str(r.get("input") or ""))
            out = clean_text(str(r.get("output") or ""))
            prompt = f"{instr}\n\nContext: {extra}" if extra else instr
            if len(prompt) >= 35 and 25 <= len(out) <= 2500 and not OPTION_DEPENDENT_RE.search(prompt):
                yield dict(
                    id=f"finance_alpaca:train:{idx}",
                    dataset="finance_alpaca",
                    domain="law_finance_social_safety",
                    prompt=prompt,
                    choices=None,
                    answer_index=None,
                    answer_text=out,
                )

    legal_qa_path = folder / "legal_qa.parquet"
    if legal_qa_path.exists():
        for idx, r in enumerate(rows(legal_qa_path)):
            q = clean_text(str(r.get("question") or ""))
            a = clean_text(str(r.get("answer") or ""))
            src = r.get("source")
            doc_text = clean_text(str(src.get("text") or "")) if isinstance(src, dict) else ""
            citation = clean_text(str(src.get("citation") or "")) if isinstance(src, dict) else ""
            if len(q) < 35 or not doc_text or not (25 <= len(a) <= 2500) or OPTION_DEPENDENT_RE.search(q):
                continue
            header = f"Legal Document ({citation}):" if citation else "Legal Document:"
            prompt = f"{header}\n{doc_text}\n\nQuestion: {q}"
            yield dict(
                id=f"legal_qa:train:{idx}",
                dataset="legal_qa",
                domain="law_finance_social_safety",
                prompt=prompt,
                choices=None,
                answer_index=None,
                answer_text=a,
            )

    # 6. LexGLUE CaseHOLD (5-choice Legal Holding Reasoning MCQ, shuffled)
    case_hold_path = folder / "case_hold.parquet"
    if case_hold_path.exists():
        for idx, r in enumerate(rows(case_hold_path)):
            ctx = clean_text(str(r.get("context") or ""))
            holdings = r.get("endings") or r.get("holdings")
            label = r.get("label")
            if (
                len(ctx) < 60
                or not isinstance(holdings, list)
                or len(holdings) < 4
                or not isinstance(label, int)
                or not 0 <= label < len(holdings)
            ):
                continue
            cleaned_opts = [clean_text(str(h)) for h in holdings]
            if not all(cleaned_opts) or len({" ".join(o.split()) for o in cleaned_opts}) != len(cleaned_opts):
                continue
            rec_id = f"case_hold:train:{idx}"
            shuffled_opts, new_idx, ans_text = shuffle_mcq(rec_id, cleaned_opts, label)
            prompt = f"Complete the legal <HOLDING>:\n\n{ctx}"
            yield dict(
                id=rec_id,
                dataset="case_hold",
                domain="law_finance_social_safety",
                prompt=prompt,
                choices=shuffled_opts,
                answer_index=new_idx,
                answer_text=ans_text,
            )


def interleave(pools: Dict[str, List[Dict[str, Any]]], rng: random.Random) -> Iterable[Dict[str, Any]]:
    """Rotate across available sources so large datasets cannot crowd out smaller high-signal ones."""
    active = [list(pools[k]) for k in sorted(pools) if pools[k]]
    for pool in active:
        rng.shuffle(pool)
    while active:
        for pool in active:
            yield pool.pop()
        active = [pool for pool in active if pool]


def _prepare_local_candidate(r: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Filter, shuffle, or de-optionize local data/domain training candidates."""
    ds = r.get("dataset")
    dom = r.get("domain")
    if dom not in DOMAINS or not training(r) or r.get("answer_status") != "ok" or not r.get("answer_text"):
        return None

    # Exclude trivial school SciQ trivia, ARC-Easy, and 2-choice 50%-guessing WinoGrande
    if ds in {"sciq", "winogrande"}:
        return None
    if ds == "ai2_arc" and r.get("config") == "ARC-Easy":
        return None
    # Keep only self-contained QA subtasks from LegalBench (skip promptless classification configs like unfair_tos)
    if ds == "legalbench" and r.get("config") not in LEGALBENCH_SELF_CONTAINED_CONFIGS:
        return None
    # Exclude multi-select, short flashcards, or noisy exam-date tags in MedMCQA
    if ds == "medmcqa":
        meta = r.get("metadata") or {}
        if isinstance(meta, dict) and meta.get("choice_type") == "multi":
            return None
        p_str = str(r.get("prompt") or "")
        if len(p_str) < 100 or EXAM_TAG_RE.search(p_str):
            return None

    rec_id = r["id"]
    prompt = r["prompt"]
    choices = r.get("choices")
    ans_idx = r.get("answer_index")
    ans_text = r["answer_text"]

    # Reject missing-figure MCQs whose options are bare image labels ['A', 'B', 'C', 'D']
    if _is_letter_only_choices(choices):
        return None

    # Convert self-contained USMLE clinical vignettes (MedQA) into Open-Ended clinical diagnosis questions
    if ds == "medqa" and choices and is_convertible_to_open(prompt, ans_text):
        return dict(
            id=f"medqa_open:{rec_id.split(':', 1)[1]}",
            dataset="medqa_open",
            domain=dom,
            prompt=prompt,
            choices=None,
            answer_index=None,
            answer_text=ans_text,
        )

    # Deterministically shuffle all remaining MCQ datasets to eliminate position bias
    if choices is not None:
        if not isinstance(ans_idx, int) or not 0 <= ans_idx < len(choices):
            return None
        choices, ans_idx, ans_text = shuffle_mcq(rec_id, list(choices), ans_idx)

    return dict(
        id=rec_id,
        dataset=ds,
        domain=dom,
        prompt=prompt,
        choices=choices,
        answer_index=ans_idx,
        answer_text=ans_text,
    )


def _iter_local_train_candidates() -> Iterable[Dict[str, Any]]:
    for r in _iter_local_train_rows():
        item = _prepare_local_candidate(r)
        if item is not None:
            yield item


def _reservoir_push(
    pool: List[Dict[str, Any]],
    seen_counts: Dict[Tuple[str, str, str], int],
    bucket_key: Tuple[str, str, str],
    item: Dict[str, Any],
    cap: int,
    rng: random.Random,
) -> None:
    """Bounded deterministic reservoir sampling per (domain, format, dataset) to keep peak RAM low."""
    n = seen_counts[bucket_key] + 1
    seen_counts[bucket_key] = n
    if len(pool) < cap:
        pool.append(item)
    else:
        j = rng.randrange(n)
        if j < cap:
            pool[j] = item


def _rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def sample(rng: random.Random, quota: int, report: Dict[str, Any]) -> Iterable[Dict[str, Any]]:
    """Sample `quota` de-contaminated items per domain enforcing ~75% Open-Ended / ~25% Hard MCQ."""
    print("[STEP 1/3] Building compact uint64 protected de-contamination index...", flush=True)
    protected = protected_index()
    gc.collect()
    print(
        f"[STEP 1/3] Protected index ready: exact={len(protected.exact):,}, "
        f"unique_13grams={0 if protected._sorted is None else protected._sorted.size:,}, "
        f"peak_rss={_rss_mb():.0f}MB",
        flush=True,
    )

    # Keep bounded per-source reservoirs so peak RAM stays safely under ~1GB on 14GiB laptops
    pool_cap = min(max(quota * 3 // 4, 3200), 3600)
    open_pools: Dict[str, Dict[str, List[Dict[str, Any]]]] = {d: defaultdict(list) for d in DOMAINS}
    mcq_pools: Dict[str, Dict[str, List[Dict[str, Any]]]] = {d: defaultdict(list) for d in DOMAINS}
    seen_counts: Dict[Tuple[str, str, str], int] = defaultdict(int)

    print("[STEP 2/3] Loading local and supplemental training candidates (low-RAM reservoir)...", flush=True)
    for item in _iter_local_train_candidates():
        fmt = "mcq" if item["choices"] is not None else "open"
        target = mcq_pools if fmt == "mcq" else open_pools
        cap = 8000 if item["dataset"] == "hotpotqa" else pool_cap
        _reservoir_push(
            target[item["domain"]][item["dataset"]],
            seen_counts,
            (item["domain"], fmt, item["dataset"]),
            item,
            cap,
            rng,
        )

    for item in supplements(report["science"]):
        fmt = "mcq" if item["choices"] is not None else "open"
        target = mcq_pools if fmt == "mcq" else open_pools
        _reservoir_push(
            target[item["domain"]][item["dataset"]],
            seen_counts,
            (item["domain"], fmt, item["dataset"]),
            item,
            pool_cap,
            rng,
        )

    gc.collect()
    print(f"[STEP 3/3] Screening and balancing across 8 domains (peak_rss={_rss_mb():.0f}MB)...", flush=True)

    selected = Index()
    ids: set[str] = set()
    templates: set[str] = set()

    def _draw_from_pool(
        pool_by_ds: Dict[str, List[Dict[str, Any]]],
        needed: int,
        is_code: bool,
    ) -> List[Dict[str, Any]]:
        picked: List[Dict[str, Any]] = []
        if needed <= 0:
            return picked
        for item in interleave(pool_by_ds, rng):
            q = item["prompt"]
            ans = item["answer_text"]
            template = re.sub(r"\d+", "#", " ".join(q.lower().split()))
            bad_text = (
                "\ufffd" in q
                or "\ufffd" in ans
                or "\x00" in q
                or "\x00" in ans
                or bool(CJK_RE.search(q) or CJK_RE.search(ans))
                or bool(AI_REFUSAL_RE.search(ans) or DEGEN_REPEAT_RE.search(ans))
                or _is_letter_only_choices(item.get("choices"))
                or (not is_code and bool(BAD.search(q)))
            )
            if (
                item["id"] in ids
                or template in templates
                or not ans
                or len(q) < 25
                or bad_text
            ):
                report["excluded"]["format_or_template"] += 1
                continue
            texts = questions(item)
            overlap = protected.match(texts) or selected.match(texts)
            if overlap:
                report["excluded"][overlap] += 1
                continue
            selected.add(texts)
            ids.add(item["id"])
            templates.add(template)
            picked.append(item)
            if len(picked) == needed:
                break
        return picked

    for domain in DOMAINS:
        is_code = domain == "coding"
        mcq_ratio = DOMAIN_MCQ_RATIO.get(domain, 0.25)
        target_mcq = int(round(quota * mcq_ratio))
        target_open = quota - target_mcq

        picked_open = _draw_from_pool(open_pools[domain], target_open, is_code=is_code)
        picked_mcq = _draw_from_pool(mcq_pools[domain], target_mcq, is_code=is_code)

        # If one format fell slightly short, top up from the other format in the same domain
        shortfall = quota - (len(picked_open) + len(picked_mcq))
        if shortfall > 0 and len(picked_open) == target_open:
            picked_open.extend(_draw_from_pool(open_pools[domain], shortfall, is_code=is_code))
        shortfall = quota - (len(picked_open) + len(picked_mcq))
        if shortfall > 0 and len(picked_mcq) == target_mcq:
            picked_mcq.extend(_draw_from_pool(mcq_pools[domain], shortfall, is_code=is_code))

        domain_items = picked_open + picked_mcq
        open_pools[domain].clear()
        mcq_pools[domain].clear()
        if len(domain_items) < quota:
            raise ValueError(
                f"Insufficient candidates for {domain}: {len(domain_items)}/{quota} "
                f"(open={len(picked_open)}/{target_open}, mcq={len(picked_mcq)}/{target_mcq})"
            )
        for item in domain_items:
            yield item
        gc.collect()


def build(output: Path, seed: int = 42, quota: int = 5000, download: bool = False) -> Dict[str, Any]:
    """Build train (80%), validation (10%), and test (10%) stratified by both domain and format."""
    if quota <= 0 or quota % 10:
        raise ValueError("Quota must be a positive multiple of 10")
    report: Dict[str, Any] = dict(
        seed=seed,
        per_domain=quota,
        sources=prepare(download),
        science={},
        excluded=Counter(),
        splits={},
        by_dataset=Counter(),
        format_by_domain={},
    )
    rng = random.Random(seed)

    # Group by (domain, format) so 80/10/10 split stratifies BOTH domain AND open/mcq ratio
    open_buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    mcq_buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for item in sample(rng, quota, report):
        clean_item = {key: item[key] for key in FIELDS}
        if clean_item["choices"] is None:
            open_buckets[item["domain"]].append(clean_item)
        else:
            mcq_buckets[item["domain"]].append(clean_item)
        report["by_dataset"][item["dataset"]] += 1

    splits: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for domain in DOMAINS:
        d_open = open_buckets[domain]
        d_mcq = mcq_buckets[domain]
        rng.shuffle(d_open)
        rng.shuffle(d_mcq)
        report["format_by_domain"][domain] = dict(open=len(d_open), mcq=len(d_mcq))
        # Interleave open & mcq evenly across 10 deciles so 80/10/10 gets exact quota*8/10, quota/10, quota/10
        combined: List[Dict[str, Any]] = []
        n_total = len(d_open) + len(d_mcq)
        oi = mi = 0
        for step in range(1, n_total + 1):
            want_mcq = round(step * len(d_mcq) / n_total)
            if mi < want_mcq and mi < len(d_mcq):
                combined.append(d_mcq[mi])
                mi += 1
            elif oi < len(d_open):
                combined.append(d_open[oi])
                oi += 1
            else:
                combined.append(d_mcq[mi])
                mi += 1
        for name, start, end in (("train", 0, 8), ("validation", 8, 9), ("test", 9, 10)):
            chunk = combined[start * quota // 10 : end * quota // 10]
            splits[name].extend(chunk)

    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        for name, records in splits.items():
            rng.shuffle(records)
            counts: Counter[str] = Counter()
            fmt_counts: Counter[str] = Counter()
            with (Path(tmp) / f"{name}.jsonl").open("w", encoding="utf-8") as stream:
                for r in records:
                    counts[r["domain"]] += 1
                    fmt_counts["mcq" if r["choices"] is not None else "open"] += 1
                    stream.write(json.dumps(dict(r, source_split="train", split=name), ensure_ascii=False) + "\n")
            report["splits"][name] = dict(total=len(records), by_domain=dict(counts), by_format=dict(fmt_counts))
        report["excluded"] = dict(report["excluded"])
        report["by_dataset"] = dict(report["by_dataset"])
        (Path(tmp) / "distribution.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        for path in Path(tmp).iterdir():
            path.replace(output / path.name)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=BASE / "balanced")
    parser.add_argument("--download", action="store_true", help="Download missing supplemental training files.")
    parser.add_argument("--prepare-only", action="store_true", help="Only download/verify supplemental files and exit.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--per-domain", type=int, default=5000)
    args = parser.parse_args()
    if args.prepare_only:
        print(json.dumps(prepare(args.download), indent=2))
    else:
        print(json.dumps(build(args.output_dir, args.seed, args.per_domain, args.download), indent=2))
