"""Check exported balanced splits against each other and locally available evaluation holdouts."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from .balance_dataset import DOMAINS, FIELDS, NCERT_SUBJECT_PREFIXES, protected_index
from .screen_training import Index, questions, rows


def source_from_id(record_id: str, domain: str = "") -> str:
    """Recover canonical dataset key from exported record_id."""
    key, _, rest = record_id.partition(":")
    if key == "osr":
        return "osr_" + rest.partition(":")[0]
    if key == "osr_open":
        return f"osr_{rest.partition(':')[0]}_open"
    if key == "ncert":
        return f"ncert_{domain}" if domain else "ncert"
    return key


def audit(folder: Path, strict_holdouts: bool = False):
    report = json.loads((folder / "distribution.json").read_text(encoding="utf-8"))
    quota = report["per_domain"]
    protected = protected_index(strict_holdouts=strict_holdouts)
    seen = Index()
    ids = set()
    totals = Counter()
    sources = Counter()
    formats = Counter()

    for split, factor in (("train", 8), ("validation", 1), ("test", 1)):
        counts = Counter()
        split_fmt = Counter()
        for r in rows(folder / f"{split}.jsonl"):
            texts = questions(r)
            if (
                not texts
                or r["id"] in ids
                or r["source_split"] != "train"
                or r["split"] != split
                or not str(r["answer_text"]).strip()
                or protected.match(texts)
                or seen.match(texts)
            ):
                raise ValueError(f"Invalid, overlapping or repeated input {r['id']}")
            if r["choices"] is not None:
                i = r["answer_index"]
                if not isinstance(i, int) or not 0 <= i < len(r["choices"]) or r["choices"][i] != r["answer_text"]:
                    raise ValueError(f"Inconsistent MCQ {r['id']}")
                split_fmt["mcq"] += 1
                formats["mcq"] += 1
            else:
                if r["answer_index"] is not None:
                    raise ValueError(f"Open-ended record has non-null answer_index {r['id']}")
                split_fmt["open"] += 1
                formats["open"] += 1
            if set(r) != {*FIELDS, "source_split", "split"}:
                raise ValueError(f"Unexpected fields in {r['id']}")
            seen.add(texts)
            ids.add(r["id"])
            counts[r["domain"]] += 1
            sources[source_from_id(r["id"], r["domain"])] += 1
            totals[split] += 1

        expected_by_domain = {d: quota * factor // 10 for d in DOMAINS}
        rep_split = report["splits"][split]
        if counts != expected_by_domain or rep_split["total"] != totals[split] or rep_split["by_domain"] != dict(counts):
            raise ValueError(f"Unbalanced split {split}")

    if dict(sources) != report["by_dataset"]:
        raise ValueError(f"Source totals changed: {dict(sources)} vs {report['by_dataset']}")

    return dict(
        unique_ids=len(ids),
        splits=dict(totals),
        by_format=dict(formats),
        by_dataset=dict(sources),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, default=Path("data/balanced"), nargs="?")
    parser.add_argument("--strict-holdouts", action="store_true", help="Require data/holdouts/*.parquet to exist.")
    args = parser.parse_args()
    print(json.dumps(audit(args.folder, strict_holdouts=args.strict_holdouts), indent=2))
