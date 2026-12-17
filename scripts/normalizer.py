"""Unified schema normalizer for heterogeneous Hugging Face domain datasets.

Every record is normalized into a consistent JSONL schema suitable for:
  - Fine-tuning a lightweight complexity-aware LLM router
  - Running quality & quantization-degradation evaluations across difficulty tiers
"""

from __future__ import annotations

import ast
import datetime
import math
import operator
import html
import unicodedata
import json
import random
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .domain_registry import DatasetSpec


def to_jsonable(value: Any) -> Any:
    """Recursively convert arbitrary HF/Arrow/PIL objects into JSON-serializable data."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, bytes):
        return {"_type": "bytes", "length": len(value)}
    if isinstance(value, (datetime.datetime, datetime.date)):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_jsonable(v) for v in value]
    # Handle numpy scalars / arrays without requiring numpy import
    item_fn = getattr(value, "item", None)
    if callable(item_fn):
        try:
            return to_jsonable(item_fn())
        except Exception:
            pass
    tolist_fn = getattr(value, "tolist", None)
    if callable(tolist_fn):
        try:
            return to_jsonable(tolist_fn())
        except Exception:
            pass
    # Handle PIL Images or HF Image objects gracefully
    cls_name = type(value).__name__
    if "Image" in cls_name and hasattr(value, "size"):
        return {
            "_type": "image",
            "mode": getattr(value, "mode", None),
            "size": list(value.size) if isinstance(getattr(value, "size", None), (list, tuple)) else None,
        }
    return str(value)


def matches_row_filter(row: Dict[str, Any], row_filter: Optional[Dict[str, List[str]]]) -> bool:
    """Return True if a row passes all case-insensitive field inclusion filters."""
    if not row_filter:
        return True
    for field_name, allowed_values in row_filter.items():
        allowed_lower = {v.strip().lower() for v in allowed_values}
        raw_val = row.get(field_name)
        if raw_val is None:
            # Try case-insensitive key lookup if exact key wasn't found
            for k, v in row.items():
                if k.lower() == field_name.lower():
                    raw_val = v
                    break
        if raw_val is None:
            return False
        if str(raw_val).strip().lower() not in allowed_lower:
            return False
    return True


def _map_level_string(level_val: Any) -> Optional[Tuple[str, str]]:
    """Map MATH-style 'Level 1'..'Level 5' or numeric 1..5 to canonical difficulty."""
    if level_val is None:
        return None
    text = str(level_val).strip()
    m = re.search(r"(\d+)", text)
    if not m:
        return None
    lvl = int(m.group(1))
    if lvl <= 2:
        return ("easy", f"level_{lvl}")
    if lvl == 3:
        return ("medium", f"level_{lvl}")
    return ("hard", f"level_{lvl}")


def _map_difficulty_word(val: Any) -> Optional[Tuple[str, str]]:
    """Map common difficulty strings (easy/middle/medium/hard/expert) to canonical tier."""
    if val is None:
        return None
    low = str(val).strip().lower()
    if not low:
        return None
    if low in {"easy", "simple", "basic", "low", "elementary"}:
        return ("easy", low)
    if low in {"medium", "middle", "moderate", "intermediate"}:
        return ("medium", low)
    if low in {"hard", "difficult", "high", "expert", "challenging", "competition", "olympiad"}:
        return ("hard", low)
    return None


def resolve_difficulty(
    spec: DatasetSpec,
    row: Dict[str, Any],
    config_name: Optional[str] = None,
    source_file: Optional[str] = None,
) -> Tuple[str, str]:
    """Determine (canonical_difficulty, fine_difficulty_label) for a single record.

    Priority:
      1. Explicit per-row level/difficulty metadata (MATH, SuperGPQA, LiveCodeBench, LongBench-v2)
      2. Explicit per-config mapping (ARC-Easy vs ARC-Challenge, MMLU sub-levels)
      3. Filename hints for raw snapshot datasets (e.g. BFCL simple vs multi_turn)
      4. DatasetSpec default difficulty
    """
    # 1. Per-row `level` (e.g. Hendrycks MATH / MATH-500)
    if "level" in row and row["level"] is not None:
        mapped = _map_level_string(row["level"])
        if mapped:
            return mapped

    # 2. Per-row `difficulty` (e.g. SuperGPQA, LiveCodeBench, LongBench-v2)
    for key in ("difficulty", "Difficulty", "question_difficulty"):
        if key in row and row[key] is not None:
            mapped = _map_difficulty_word(row[key])
            if mapped:
                return mapped

    # 3. Per-config difficulty map
    if config_name and config_name in spec.config_difficulty_map:
        tier = spec.config_difficulty_map[config_name]
        return (tier, f"{tier}:{config_name}")

    # 4. Snapshot filename hints (useful for BFCL jsonl categories)
    if source_file:
        fname = source_file.lower()
        if any(tok in fname for tok in ("multi_turn", "irrelevance", "live_multiple", "live_parallel", "memory")):
            return ("hard", f"hard:{source_file}")
        if any(tok in fname for tok in ("multiple", "parallel", "java", "javascript", "rest")):
            return ("medium", f"medium:{source_file}")
        if "simple" in fname:
            return ("easy", f"easy:{source_file}")

    return (spec.difficulty, spec.difficulty_label)


class InvalidPrompt(ValueError):
    """A row cannot safely be rendered as a model input."""


def _format_messages(messages: Any) -> str:
    """Render known text fields only, never stringify arbitrary objects."""
    if isinstance(messages, str):
        return messages.strip()
    if isinstance(messages, dict):
        messages = [messages]
    if not isinstance(messages, list):
        raise InvalidPrompt("unsupported prompt type")
    parts = []
    for item in messages:
        if not isinstance(item, dict):
            parts.append(_format_messages(item))
            continue
        role = item.get("role") or item.get("from") or ""
        if not isinstance(role, str):
            raise InvalidPrompt("invalid role")
        content = item.get("content") or item.get("value") or item.get("text")
        text = _format_messages(content)
        if not text:
            raise InvalidPrompt("empty message")
        parts.append(f"[{role}] {text}" if role else text)
    if messages and isinstance(messages[-1], dict):
        last = messages[-1]
        if str(last.get("role") or last.get("from")).lower() in {"assistant", "gpt", "model"}:
            raise InvalidPrompt("conversation ends with model response")
    return "\n\n".join(p for p in parts if p)


def _join_non_empty(parts: Iterable[Optional[str]], sep: str = "\n\n") -> str:
    cleaned = [_format_messages(p) for p in parts if p is not None]
    return sep.join(cleaned)


_CTRL_CF_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u00ad\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]")


def clean_text(text: str) -> str:
    if "&" in text:
        text = html.unescape(text)
    text = _CTRL_CF_RE.sub("", text)
    if not text.isascii():
        text = unicodedata.normalize("NFC", text)
    return text.strip()


def has_media(value: Any) -> bool:
    if isinstance(value, (list, tuple)):
        return any(has_media(v) for v in value)
    if not isinstance(value, dict):
        return False
    if value.get("type") in ("image", "image_url", "input_image", "audio", "video"):
        return True
    for key, item in value.items():
        if re.fullmatch(r"(images?|img|figures?|audio|video)([ _]?(url|path|bytes|data|\d+))?", str(key), re.I):
            if item is not None and item is not False and (not isinstance(item, (list, dict, bytes, str)) or len(item)):
                return True
        if has_media(item):
            return True
    return False


def _option(value):
    return "" if value is None else clean_text(str(value))


def _reference(spec, row, choices, answer):
    """Map supported MCQ encodings to a zero-based index without guessing invalid labels."""
    if not choices:
        return None, answer
    labels = [chr(65 + i) for i in range(len(choices))]
    for field in ("choices", "options"):
        options = row.get(field)
        if isinstance(options, dict):
            if "text" in options:
                if isinstance(options.get("label"), list):
                    labels = [str(label) for label in options["label"]]
            else:
                labels = sorted(options)
    idx = None
    if isinstance(row.get("mc1_targets"), dict):
        flags = row["mc1_targets"].get("labels", [])
        if isinstance(flags, list) and flags.count(1) == 1:
            idx = flags.index(1)
    elif row.get("cop") is not None or row.get("answer_index") is not None:
        raw = row["cop"] if row.get("cop") is not None else row["answer_index"]
        idx = int(raw) if str(raw).isdecimal() else -1
    elif spec.key == "winogrande" and answer and answer.isdecimal():
        idx = int(answer) - 1
    elif (spec.key.startswith("mmlu") or spec.key == "hellaswag" or isinstance(row.get("answer"), int)) and answer and answer.isdecimal():
        idx = int(answer)
    elif ("answerKey" in row or spec.key.startswith("mmlu")) and answer in labels:
        idx = labels.index(answer)
    elif "label" in row and isinstance(row.get("options"), dict) and answer in labels:
        idx = labels.index(answer)
    elif answer in choices:
        idx = choices.index(answer)
    elif answer in labels:
        idx = labels.index(answer)
    elif row.get("answer_idx") in labels:
        idx = labels.index(row["answer_idx"])
    if idx is None or not 0 <= idx < len(choices):
        return None, None
    return idx, choices[idx]


def _shuffled(options: list, prompt: str) -> List[str]:
    # Start from a canonical order so source position cannot encode the label.
    choices = sorted(_option(x) for x in options)
    random.Random(prompt).shuffle(choices)
    return choices


def _extract_choices(row: Dict[str, Any], prompt: str) -> Optional[List[str]]:
    """Extract multiple-choice options from common Hugging Face benchmark formats."""
    # Standard list fields: `choices`, `options`, `endings`
    for field_name in ("choices", "options", "endings"):
        val = row.get(field_name)
        if val is None:
            continue
        if isinstance(val, list):
            return [_option(x) for x in val]
        if isinstance(val, dict):
            # AI2-ARC format: {"label": ["A", ...], "text": ["...", ...]}
            if "text" in val and isinstance(val["text"], list):
                return [_option(x) for x in val["text"]]
            # MedQA dict format: {"A": "...", "B": "..."}
            if all(isinstance(k, str) for k in val.keys()):
                return [_option(v) for k, v in sorted(val.items())]

    # MedMCQA format: opa, opb, opc, opd
    if all(k in row for k in ("opa", "opb", "opc", "opd")):
        return [_option(row[k]) for k in ("opa", "opb", "opc", "opd")]

    # LongBench-v2 format: choice_A .. choice_D
    if any(k in row for k in ("choice_A", "choice_B")):
        return [_option(row[k]) for k in ("choice_A", "choice_B", "choice_C", "choice_D") if k in row]

    # WinoGrande format: option1, option2
    if "option1" in row and "option2" in row:
        return [_option(row["option1"]), _option(row["option2"])]

    # GPQA format: Correct Answer + Incorrect Answer 1..3
    if "Correct Answer" in row and "Incorrect Answer 1" in row:
        opts = [
            row.get("Correct Answer"),
            row.get("Incorrect Answer 1"),
            *(row[k] for k in ("Incorrect Answer 2", "Incorrect Answer 3") if k in row),
        ]
        return _shuffled(opts, prompt)

    # SciQ format: correct_answer + distractor1..3
    if "correct_answer" in row and "distractor1" in row:
        opts = [
            row.get("correct_answer"),
            row.get("distractor1"),
            row.get("distractor2"),
            row.get("distractor3"),
        ]
        return _shuffled(opts, prompt)

    # LAB-Bench format: ideal + distractors
    if "ideal" in row and isinstance(row.get("distractors"), list):
        return _shuffled([row["ideal"], *row["distractors"]], prompt)

    # TruthfulQA multiple_choice format
    if isinstance(row.get("mc1_targets"), dict) and isinstance(row["mc1_targets"].get("choices"), list):
        return [_option(x) for x in row["mc1_targets"]["choices"]]

    return None


def _format_finqa_prompt(row: Dict[str, Any]) -> str:
    """Reconstruct complete FinQA prompt with pre_text, clean table rows, post_text, and question."""
    parts: List[str] = []
    pre = row.get("pre_text")
    if isinstance(pre, list) and pre:
        text = " ".join(str(x).strip() for x in pre if str(x).strip())
        if text:
            parts.append(text)
    table = row.get("table")
    if isinstance(table, list) and table:
        lines: List[str] = []
        for trow in table:
            if isinstance(trow, list) and trow:
                cells = [str(c).strip().replace("|", "/") for c in trow]
                lines.append(" | ".join(cells))
        if lines:
            parts.append("Table:\n" + "\n".join(lines))
    post = row.get("post_text")
    if isinstance(post, list) and post:
        text = " ".join(str(x).strip() for x in post if str(x).strip())
        if text:
            parts.append(text)
    q = _format_messages(row.get("question"))
    if not q:
        raise InvalidPrompt("empty finqa question")
    parts.append(f"Question: {q}")
    return "\n\n".join(parts)


def _extract_prompt(spec: DatasetSpec, row: Dict[str, Any]) -> str:
    """Extract the user-facing prompt string across all Group 1 dataset formats."""
    for key in ("question", "Question"):
        if key in row and not _format_messages(row[key]):
            raise InvalidPrompt(f"empty {key}")
    # FinQA: pre_text + Markdown table + post_text + question
    if spec.key == "finqa" and ("table" in row or "pre_text" in row) and "question" in row:
        return _format_finqa_prompt(row)
    # LegalBench QA configs with separate clause/contract text + question
    if spec.key == "legalbench":
        if "contract" in row and "question" in row:
            return _join_non_empty([f"Contract: {_format_messages(row['contract'])}", f"Question: {_format_messages(row['question'])}"])
        if "text" in row and "question" in row:
            return _join_non_empty([f"Excerpt: {_format_messages(row['text'])}", f"Question: {_format_messages(row['question'])}"])
        if "contract" in row and not row.get("question"):
            return _format_messages(row["contract"])
    # SVAMP: Body + Question
    if "Body" in row and "Question" in row:
        return _join_non_empty([row.get("Body"), row.get("Question")])

    # MuSR: narrative + question
    if "narrative" in row and "question" in row:
        return _join_non_empty([row.get("narrative"), row.get("question")])

    # PubMedQA: context (dict with contexts list) + question
    if "context" in row and "question" in row:
        ctx = row["context"]
        if isinstance(ctx, dict) and isinstance(ctx.get("contexts"), list):
            ctx_text = "\n".join(_format_messages(c) for c in ctx["contexts"])
        elif isinstance(ctx, dict) and isinstance(ctx.get("sentences"), list):
            # HotpotQA distractor context
            titles = ctx.get("title") or []
            sents = ctx.get("sentences") or []
            blocks = []
            for idx, sent_list in enumerate(sents):
                title = _format_messages(titles[idx]) if idx < len(titles) else f"Doc {idx + 1}"
                body = " ".join(_format_messages(s) for s in sent_list) if isinstance(sent_list, list) else _format_messages(sent_list)
                blocks.append(f"### {title}\n{body}")
            ctx_text = "\n\n".join(blocks)
        else:
            ctx_text = _format_messages(ctx)
        return _join_non_empty([ctx_text, f"Question: {_format_messages(row['question'])}"])

    # LongBench / FinQA / SciQ / HaluEval with context/support/knowledge + input/question
    if "context" in row and "input" in row:
        if not _format_messages(row["input"]):
            raise InvalidPrompt("empty input")
        return _join_non_empty([row["context"], row["input"]])
    if "knowledge" in row and "question" in row:
        return _join_non_empty([f"Knowledge: {_format_messages(row['knowledge'])}", f"Question: {_format_messages(row['question'])}"])
    if "document" in row and "summary" in row:
        return _join_non_empty([f"Document: {_format_messages(row['document'])}", f"Summary: {_format_messages(row['summary'])}"])
    if "dialogue_history" in row and "response" in row:
        return _join_non_empty([f"Dialogue: {_format_messages(row['dialogue_history'])}", f"Response: {_format_messages(row['response'])}"])
    if "support" in row and "question" in row:
        return _join_non_empty([row.get("support"), row.get("question")])

    # Arena-Hard / WildBench / HealthBench / BFCL multi-turn
    for conv_key in ("conversation_input", "turns"):
        if conv_key in row and row[conv_key]:
            return _format_messages(row[conv_key])

    # General single-field priority list covering Math, Physics, Coding, SWE, Legal, QA, Safety
    for field_name in (
        "problem_statement",  # SWE-bench
        "instruct_prompt",  # BigCodeBench
        "complete_prompt",  # BigCodeBench fallback
        "question_content",  # LiveCodeBench
        "problem",  # MATH, AIME, OlympiadBench, UGPhysics, PHYSICS
        "question",  # GSM8K, MMLU, MMLU-Pro, MedQA, MedMCQA, SuperGPQA, HLE, LAB-Bench, BFCL
        "Question",  # GPQA
        "prompt",  # IFEval, HumanEval, HealthBench, WildGuardMix
        "input",  # BBH, GSM-HARD, RULER
        "ctx",  # HellaSwag
        "sentence",  # WinoGrande
        "text",  # MBPP, LegalBench
        "query",  # Generic QA
        "user_query",  # HaluEval general
    ):
        val = row.get(field_name)
        if val is not None:
            if spec.task_type in {"code_gen", "swe", "tool_use"} and isinstance(val, str) and val.strip():
                return val
            formatted = _format_messages(val)
            if formatted:
                return formatted

    raise InvalidPrompt("missing or unsupported prompt")


def _extract_answer(row: Dict[str, Any], choices: Optional[List[str]]) -> Optional[str]:
    """Extract reference answer or target label as a string when available."""
    for field_name in (
        "final_answer",
        "answer",
        "Answer",
        "Correct Answer",
        "correct_answer",
        "answer_choice",
        "ideal",
        "final_decision",
        "target",
        "solution",
        "canonical_solution",
        "code",
        "patch",
        "best_answer",
        "right_answer",
        "answerKey",
        "answer_index",
        "answer_idx",
        "cop",
        "label",
        "hallucination",
        "prompt_harm_label",
        "ground_truth",
    ):
        val = row.get(field_name)
        if val is None:
            continue
        if isinstance(val, dict):
            # TriviaQA answer dict: {"value": "...", "aliases": [...]}
            if "value" in val:
                return str(val["value"])
            return json.dumps(to_jsonable(val), ensure_ascii=False)
        if isinstance(val, list):
            if not val:
                continue
            return json.dumps(to_jsonable(val), ensure_ascii=False)
        # Resolve numeric choice index to readable text when helpful while keeping index
        if field_name in {"cop", "label", "answer_index"} and isinstance(val, int) and choices:
            if 0 <= val < len(choices):
                return f"{val} ({choices[val]})"
        if field_name in {"canonical_solution", "code", "patch"} and isinstance(val, str) and val.strip():
            return val
        text = str(val).strip()
        if text:
            return text
    return None


def extract_boxed(text: str) -> Optional[str]:
    """Extract the last balanced \\boxed{...} expression from a LaTeX math solution."""
    if not text:
        return None
    idx = text.rfind("\\boxed{")
    if idx < 0:
        m = re.search(r"\\boxed\s+([^\s.$,]+)", text)
        return clean_text(m.group(1)) or None if m else None
    i = idx + len("\\boxed{")
    depth = 1
    out: List[str] = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
        i += 1
    if depth != 0 or not out:
        return None
    return clean_text("".join(out)) or None


def _svamp_number(node):
    """Evaluate only the numeric arithmetic used by SVAMP. Never execute dataset code."""
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_svamp_number(node.operand)
    if isinstance(node, ast.BinOp):
        operations = {ast.Add: operator.add, ast.Sub: operator.sub,
                      ast.Mult: operator.mul, ast.Div: operator.truediv}
        if type(node.op) in operations:
            return operations[type(node.op)](_svamp_number(node.left), _svamp_number(node.right))
    raise ValueError("unsupported arithmetic")


def _validate_svamp(row):
    try:
        expr = ast.parse(row["Equation"].strip(), mode="eval")
        expected = _svamp_number(expr.body)
        actual = float(row["Answer"])
    except (ArithmeticError, AttributeError, KeyError, RecursionError, SyntaxError, TypeError, ValueError) as exc:
        raise InvalidPrompt("unreadable SVAMP arithmetic") from exc
    if not math.isclose(expected, actual, abs_tol=1e-6, rel_tol=1e-6):
        raise InvalidPrompt("SVAMP equation and answer disagree")


def normalize_record(
    spec: DatasetSpec,
    row: Dict[str, Any],
    repo_id: str,
    config_name: Optional[str],
    split_name: str,
    index: int,
    source_file: Optional[str] = None,
    min_tokens: int = 1,
    max_tokens: int = 131072,
) -> Dict[str, Any]:
    """Convert a raw dataset row into the canonical normalized dictionary."""
    if has_media(row):
        raise InvalidPrompt("multimodal")
    original = row
    if spec.key == "svamp" and "Equation" in row:
        _validate_svamp(row)
    if spec.key == "medqa":
        if isinstance(row.get("data"), dict):
            data = row["data"]
            opts = data.get("Options") or {}
            key = data.get("Correct Option")
            if not isinstance(opts, dict) or key not in opts or opts[key] != data.get("Correct Answer"):
                raise InvalidPrompt("inconsistent MedQA label")
            row = dict(question=data.get("Question"), options=opts, answer_index=sorted(opts).index(key))
        elif "sent1" in row:
            row = dict(question=_join_non_empty([row["sent1"], row.get("sent2")]),
                       choices=[row.get(f"ending{i}") for i in range(4)], answer_index=row.get("label"))
    elif spec.key == "physics_yale":
        row = dict(question=row.get("questions"), final_answer=row.get("final_answers"))
    elif spec.key == "ugphysics":
        row = dict(row, final_answer=row.get("answers"))
    elif spec.key == "sciq":
        # Support passages often state the answer verbatim. Keep them in metadata only.
        row = {k: v for k, v in row.items() if k != "support"}
    prompt = _extract_prompt(spec, row)
    code = spec.task_type in {"code_gen", "swe", "tool_use"} or "`" in prompt
    if not code:
        prompt = clean_text(prompt)
    if len(prompt.strip()) < 2:
        raise InvalidPrompt("prompt too short")
    if not code and re.search(r"(?i)\b(?:see|refer to|shown in) (?:the )?(?:figure|image|diagram)\b|<image>|!\[.*?\]\(", prompt):
        raise InvalidPrompt("possible missing image")
    tokens = sum(1 for _ in re.finditer(r"\w+|[^\w\s]", prompt))
    if not min_tokens <= tokens <= max_tokens:
        raise InvalidPrompt("prompt token count out of range")
    choices = _extract_choices(row, prompt)
    if choices is not None:
        if len(choices) < 2 or not all(choices):
            raise InvalidPrompt("empty or insufficient choices")
        if len({" ".join(x.split()) for x in choices}) != len(choices):
            raise InvalidPrompt("duplicate choices")
    answer = _extract_answer(row, choices)
    if answer and not code:
        answer = clean_text(answer) or None
    if spec.key == "medmcqa" and row.get("cop") == -1:
        answer = None
    answer_index, answer_text = _reference(spec, row, choices, answer)
    if spec.key == "gsm8k" and answer and "####" in answer:
        answer_text = answer.rsplit("####", 1)[1].strip() or None
    elif spec.key in {"hendrycks_math", "math_500"} and answer_text and "\\boxed" in answer_text:
        boxed = extract_boxed(answer_text)
        if boxed:
            answer_text = boxed
    if spec.task_type == "mcq" and not choices:
        answer_text = None
    status = "ok" if answer_text else ("unresolved" if answer else "missing")
    difficulty, difficulty_label = resolve_difficulty(
        spec=spec,
        row=row,
        config_name=config_name,
        source_file=source_file,
    )

    cfg_tag = config_name or "default"
    record_id = f"{spec.key}:{cfg_tag}:{split_name}:{index}"

    # Keep raw fields in metadata (sanitized so images/bytes never break JSONL serialization)
    sanitized_meta = to_jsonable(original)
    if source_file:
        sanitized_meta["_source_file"] = source_file

    return {
        "id": record_id,
        "dataset": spec.key,
        "dataset_name": spec.name,
        "domain": spec.domain,
        "subdomain": spec.subdomain,
        "difficulty": difficulty,
        "difficulty_label": difficulty_label,
        "task_type": spec.task_type,
        "repo_id": repo_id,
        "config": config_name,
        "split": split_name,
        "prompt": prompt,
        "choices": choices,
        "answer": answer,
        "answer_index": answer_index,
        "answer_text": answer_text,
        "answer_status": status,
        "prompt_tokens": tokens,
        "metadata": sanitized_meta,
    }
