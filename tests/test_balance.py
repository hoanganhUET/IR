import gzip
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from scripts import balance_dataset as b
from scripts import check_balance as cb


class BalanceTests(unittest.TestCase):
    def test_compressed_inputs_and_precedence(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "records.jsonl"
            with gzip.open(path.with_suffix(".jsonl.gz"), "wt", encoding="utf-8") as stream:
                stream.write('{"prompt":"Vật lý"}\n')
            self.assertEqual(list(b.rows(path)), [{"prompt": "Vật lý"}])
            path.write_text('{"prompt":"Toán"}\n', encoding="utf-8")
            self.assertEqual(list(b.rows(path)), [{"prompt": "Toán"}])

    def test_science_no_rationale_or_answer_in_prompt(self):
        check = dict(problem_valid=True, in_scope=True, answer="B", rationale="not for model")
        row = dict(
            source_row_id=42,
            domain="PHYSICS",
            expected_answer="B",
            input=b.PREFIX + "\n\nWhat is x?\nA: one\nB: two\nC: three",
            source_verification={"A": check, "B": check},
        )
        item = b.science_row(row, "physics")
        self.assertEqual(item["prompt"], "What is x?")
        self.assertEqual(item["answer_text"], "two")
        self.assertEqual(item["choices"][item["answer_index"]], "two")
        self.assertEqual(set(item), {*b.FIELDS, "dataset"})
        self.assertIsNone(b.science_row(dict(row, source_verification=None), "physics"))
        self.assertIsNone(b.science_row(dict(row, expected_answer="A"), "physics"))

    def test_shuffle_mcq_eliminates_position_bias(self):
        positions = Counter()
        for i in range(200):
            choices, idx, text = b.shuffle_mcq(f"rec:{i}", ["opt0", "opt1", "opt2", "opt3"], 0)
            self.assertEqual(choices[idx], "opt0")
            self.assertEqual(text, "opt0")
            positions[idx] += 1
        # All 4 positions must be well-represented (no collapse onto index 0)
        self.assertEqual(len(positions), 4)
        for pos, cnt in positions.items():
            self.assertGreater(cnt, 25, f"Position {pos} underrepresented: {cnt}")

    def test_deoptionize_detection(self):
        self.assertTrue(
            b.is_convertible_to_open(
                "A particle of mass 2 kg moves at 3 m/s. What is its kinetic energy in Joules?",
                "9 J",
            )
        )
        self.assertFalse(
            b.is_convertible_to_open(
                "Which of the following statements best describes quantum tunneling in a potential barrier?",
                "Wavefunction decays exponentially inside the barrier",
            )
        )
        self.assertFalse(
            b.is_convertible_to_open(
                "What is the primary cause of this condition in adults?",
                "All of the above",
            )
        )

    def test_race_open_and_aqua_prefix_filters(self):
        self.assertTrue(
            b.is_convertible_race_open(
                "How many tips does the author give on career management in the article?",
                "4.",
            )
        )
        self.assertFalse(
            b.is_convertible_race_open(
                "We can conclude from what Charles Vest says that   _  .",
                "improving science education helps the economy",
            )
        )
        self.assertFalse(
            b.is_convertible_race_open(
                "What is TRUE about the earthquake according to the passage?",
                "It caused yet another natural disaster.",
            )
        )
        self.assertEqual(b._clean_aqua_choice("A)(a) $5,000"), "$5,000")
        self.assertEqual(b._clean_aqua_choice("B)b) 601"), "601")
        self.assertEqual(b._clean_aqua_choice("B)(b) 4/9"), "4/9")
        self.assertEqual(b._clean_aqua_choice("D)d)\t$ 5,400"), "$ 5,400")
        self.assertEqual(b._clean_aqua_choice("C)C. 14"), "14")
        self.assertEqual(
            b._clean_aqua_choice("A)(a) x=0, (b) y=1"),
            "(a) x=0, (b) y=1",
        )
        self.assertTrue(b._is_letter_only_choices(["A", "B", "C", "D"]))
        self.assertFalse(b._is_letter_only_choices(["A", "B", "Vitamin C", "D"]))
        self.assertTrue(bool(b.AI_REFUSAL_RE.search("As an AI language model, I cannot directly analyze this.")))
        self.assertTrue(bool(b.DEGEN_REPEAT_RE.search("header\n" + "|\n" * 12)))
        self.assertFalse(
            b.is_convertible_to_open(
                "According to Hill's Muscle Model, which statement is correct?",
                "Force production decreases as contraction velocity increases",
            )
        )
        self.assertFalse(
            b.is_convertible_to_open(
                "Of the following medication, which most likely contributed to this presentation?",
                "Pioglitazone",
            )
        )
        self.assertTrue(bool(b.TACO_IMAGE_RE.search("See the grid shown in the figure below.")))
        self.assertTrue(bool(b.TACO_IMAGE_RE.search("![board](https://example.com/a.png)")))

    def test_oversize_eval_jsonl_streaming_skips_blob_preserves_question(self):
        import json

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "normalized.jsonl"
            big_blob = "X" * (b._OVERSIZE_LINE_BYTES + 200_000)
            row = {
                "id": "livecodebench:default:train:0",
                "dataset": "livecodebench",
                "repo_id": "PrimeIntellect/LiveCodeBench-v5",
                "split": "train",
                "prompt": "Find the shortest path in a weighted graph.",
                "metadata": {"question": "What is the shortest path?", "blob": big_blob},
            }
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            items = list(b._iter_eval_jsonl_light(path, is_eval_only=True))
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0]["prompt"], row["prompt"])
            self.assertEqual(items[0]["metadata"].get("question"), "What is the shortest path?")
            self.assertNotIn("blob", items[0]["metadata"])

    def test_stratified_splits_and_audit(self):
        pool = []
        for d in b.DOMAINS:
            for i in range(20):
                is_mcq = d != "coding" and i >= 15  # 15 open (75%) + 5 mcq (25%)
                choices = ["alpha", "beta", "gamma", "delta"] if is_mcq else None
                ans_idx = 2 if is_mcq else None
                ans_txt = "gamma" if is_mcq else f"ans_{i}"
                pool.append(
                    dict(
                        domain=d,
                        id=f"demo:{d}:{i}",
                        dataset="demo",
                        repo_id="demo",
                        prompt=f"Distinct question text for {d} number {i}?",
                        choices=choices,
                        answer_index=ans_idx,
                        answer_text=ans_txt,
                        difficulty="easy",
                        sampling_tier="easy",
                        tier_basis="legacy",
                        proxy_score=123,
                    )
                )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(b, "prepare", return_value={}),
            patch.object(b, "sample", return_value=pool),
            patch.object(cb, "protected_index", return_value=b.Index()),
        ):
            out_dir = Path(tmp)
            report = b.build(out_dir, quota=20)
            self.assertEqual(report["per_domain"], 20)
            seen = set()
            for name, expected in (("train", 16), ("validation", 2), ("test", 2)):
                items = list(b.rows(out_dir / f"{name}.jsonl"))
                counts = Counter(r["domain"] for r in items)
                self.assertEqual(set(counts), set(b.DOMAINS))
                self.assertEqual(set(counts.values()), {expected})
                for r in items:
                    self.assertFalse({"difficulty", "sampling_tier", "tier_basis", "proxy_score"} & r.keys())
                    self.assertFalse({"dataset", "repo_id"} & r.keys())
                    self.assertNotIn(r["id"], seen)
                    seen.add(r["id"])
            self.assertEqual(len(seen), 20 * len(b.DOMAINS))
            audit_res = cb.audit(out_dir)
            self.assertEqual(audit_res["unique_ids"], 20 * len(b.DOMAINS))

    def test_quota(self):
        with self.assertRaises(ValueError):
            b.build(Path("unused"), quota=7)
