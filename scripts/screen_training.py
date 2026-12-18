"""Screen merged training candidates against evaluation sets. Run with python -m scripts.screen_training."""
import argparse
import gzip
import hashlib
import json
import re
import tempfile
from collections import Counter
from pathlib import Path

from .normalizer import clean_text


def rows(path, columns=None):
    if path.suffix == ".parquet":
        from pyarrow.parquet import ParquetFile
        for batch in ParquetFile(path).iter_batches(batch_size=512, columns=columns):
            yield from batch.to_pylist()
    else:
        if path.suffix == ".jsonl" and not path.exists():
            compressed = path.with_suffix(".jsonl.gz")
            if compressed.is_file():
                path = compressed
        reader = gzip.open if path.suffix == ".gz" else open
        with reader(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)


EVAL_ONLY_DATASETS = {
    "gsm_hard",
    "math_500",
    "aime_2022_2025",
    "aime_2024",
    "aime_2025",
    "olympiadbench_math",
    "olympiadbench_physics",
    "ugphysics",
    "physics_yale",
    "phybench",
    "scibench",
    "lab_bench",
    "gpqa_diamond",
    "gpqa_diamond_biology",
    "chembench",
    "supergpqa",
    "hle",
    "medxpertqa",
    "healthbench",
    "humaneval",
    "bigcodebench",
    "livecodebench",
    "swe_bench_verified",
    "bbh",
    "musr",
    "arena_hard",
    "wildbench",
    "ruler",
    "longbench",
    "longbench_v2",
    "truthfulqa",
    "halueval",
    "simpleqa",
}


def training(row):
    source = f"{row.get('repo_id', '')} {row.get('dataset', '')}"
    return (str(row.get("split")).lower() == "train"
            and row.get("dataset") not in EVAL_ONLY_DATASETS
            and not re.search(r"router[\W_]*arena", source, re.I))


from array import array


MAX_GRAM_WINDOW = 256
_TOKEN_RE = re.compile(r"\w+|[^\w\s]")
_TOKEN_HASH_CACHE: dict[str, int] = {}
_MIX_MUL = 0x9E3779B97F4A7C15
_MASK64 = 0xFFFFFFFFFFFFFFFF


def _tok_u64(tok: str) -> int:
    val = _TOKEN_HASH_CACHE.get(tok)
    if val is None:
        val = int.from_bytes(hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest(), "little")
        if len(_TOKEN_HASH_CACHE) < 100_000:
            _TOKEN_HASH_CACHE[tok] = val
    return val


def _extract_tokens(text: str):
    """Tokenize text, avoiding full clean/regex tokenization of multi-hundred-KB long contexts."""
    if len(text) > 16000:
        head_clean = clean_text(text[:8000])
        tail_clean = clean_text(text[-8000:])
        if not head_clean and not tail_clean:
            return None
        head = _TOKEN_RE.findall(head_clean.casefold())[:MAX_GRAM_WINDOW]
        tail = _TOKEN_RE.findall(tail_clean.casefold())[-MAX_GRAM_WINDOW:]
        full_tag = f"__FULL_{hashlib.blake2b(text.strip().casefold().encode('utf-8', errors='replace'), digest_size=12).hexdigest()}__"
        return tuple(head + [full_tag] + tail)
    cleaned = clean_text(text)
    if not cleaned:
        return None
    return tuple(_TOKEN_RE.findall(cleaned.casefold()))


def questions(row):
    # Also index bare questions when the normalized prompt includes context.
    values = [row.get("prompt"), row.get("question"), row.get("Question")]
    meta = row.get("metadata")
    if isinstance(meta, dict) and not meta.get("Body") and not meta.get("narrative"):
        values.extend([meta.get("question"), meta.get("Question"), meta.get("input")])
    out = set()
    for v in values:
        if isinstance(v, str) and v.strip():
            toks = _extract_tokens(v)
            if toks:
                out.add(toks)
    return out


def digest(tokens):
    return hashlib.blake2b(" ".join(tokens).encode(), digest_size=16).digest()


def _gram_windows(tokens):
    n = len(tokens)
    if n < 13:
        return ()
    if n <= MAX_GRAM_WINDOW * 2:
        return (tokens,)
    return (tokens[:MAX_GRAM_WINDOW], tokens[-MAX_GRAM_WINDOW:])


def _window_grams_np(window):
    import numpy as np

    ids = np.fromiter((_tok_u64(t) for t in window), dtype=np.uint64, count=len(window))
    m = len(ids) - 12
    h = ids[:m].copy()
    mul = np.uint64(_MIX_MUL)
    with np.errstate(over="ignore"):
        for k in range(1, 13):
            h = (h * mul) ^ ids[k : k + m]
    return h


def grams(tokens):
    for window in _gram_windows(tokens):
        for g in _window_grams_np(window).tolist():
            yield g


class Index:
    """Memory-efficient exact + 13-gram index (supports compact uint64 sorted array mode)."""

    def __init__(self, compact: bool = False):
        self.exact = set()
        self.compact = compact
        self.fragments = set()
        self._buf = array("Q") if compact else None
        self._sorted = None

    def _flush(self):
        if not self.compact or not self._buf:
            return
        import numpy as np

        chunk = np.unique(np.frombuffer(self._buf, dtype=np.uint64))
        self._buf = array("Q")
        if self._sorted is None or self._sorted.size == 0:
            self._sorted = chunk
        else:
            merged = np.concatenate((self._sorted, chunk))
            del chunk
            self._sorted = None
            merged.sort()
            if merged.size > 1:
                mask = np.empty(merged.size, dtype=bool)
                mask[0] = True
                mask[1:] = merged[1:] != merged[:-1]
                self._sorted = merged[mask]
                del mask
            else:
                self._sorted = merged
            del merged

    def freeze(self):
        self._flush()
        return self

    def add(self, texts):
        for tokens in texts:
            self.exact.add(digest(tokens))
            if self.compact:
                for window in _gram_windows(tokens):
                    self._buf.frombytes(_window_grams_np(window).tobytes())
                if len(self._buf) >= 1_000_000:
                    self._flush()
            else:
                self.fragments.update(grams(tokens))

    def match(self, texts):
        if any(digest(t) in self.exact for t in texts):
            return "exact"
        if self.compact:
            if self._buf:
                self._flush()
            arr = self._sorted
            if arr is None or arr.size == 0:
                return None
            import numpy as np

            q_parts = [_window_grams_np(w) for t in texts for w in _gram_windows(t)]
            if not q_parts:
                return None
            q_arr = np.concatenate(q_parts) if len(q_parts) > 1 else q_parts[0]
            pos = np.searchsorted(arr, q_arr)
            valid = pos < arr.size
            if np.any(valid) and np.any(arr[pos[valid]] == q_arr[valid]):
                return "shared_13gram"
            return None
        if any(g in self.fragments for t in texts for g in grams(t)):
            return "shared_13gram"
        return None


def screen(merged, holdouts):
    if not holdouts:
        raise ValueError("Provide at least one external holdout")
    protected, accepted = Index(), Index()
    coverage = {}
    for path in [*holdouts, merged]:
        indexed = empty = 0
        for row in rows(path):
            if path == merged and training(row):
                continue
            texts = questions(row)
            if not texts:
                empty += 1
                continue
            protected.add(texts)
            indexed += 1
        if path != merged and not indexed:
            raise ValueError(f"No usable questions in {path}")
        coverage[str(path)] = dict(indexed=indexed, empty=empty)

    counts = Counter()
    with tempfile.TemporaryDirectory(dir=merged.parent) as tmp:
        output = Path(tmp) / "train_candidates.jsonl"
        log = Path(tmp) / "screened_out.jsonl"
        with output.open("w", encoding="utf-8") as out, log.open("w", encoding="utf-8") as rejected:
            for row in rows(merged):
                if not training(row):
                    counts["protected"] += 1
                    continue
                texts = questions(row)
                reason = None
                if not texts or not row.get("prompt"):
                    reason = "no_prompt"
                elif "[asy]" in row["prompt"].lower():
                    reason = "embedded_diagram"
                elif row.get("dataset") == "medmcqa" and row.get("metadata", {}).get("choice_type") == "multi":
                    reason = "multi_requires_review"
                elif row.get("answer_status") != "ok" or not row.get("answer_text"):
                    reason = "no_reference"
                else:
                    for category, index in (("holdout", protected), ("train", accepted)):
                        match = index.match(texts)
                        if match:
                            reason = f"{category}_{match}"
                            break
                if reason:
                    rejected.write(json.dumps(dict(id=row.get("id"), reason=reason)) + "\n")
                    counts[reason] += 1
                    continue
                accepted.add(texts)
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                counts["accepted"] += 1
        report = dict(coverage=coverage, counts=dict(counts))
        summary = Path(tmp) / "screening_report.json"
        summary.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        for path in (log, summary, output):
            path.replace(merged.parent / path.name)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("merged", type=Path)
    parser.add_argument("--holdout", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    print(json.dumps(screen(args.merged, args.holdout), indent=2))
