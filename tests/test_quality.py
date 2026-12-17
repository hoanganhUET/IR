import io
import json
import tempfile
import unittest
from pathlib import Path

from scripts.crawl_domain_datasets import RecordWriter
from scripts.domain_registry import DATASET_BY_KEY
from scripts.normalizer import InvalidPrompt, normalize_record
from scripts.screen_training import screen


def normalize(row, key="gsm8k", **kwargs):
    return normalize_record(DATASET_BY_KEY[key], row, "source", None, "train", 0, **kwargs)


class QualityTests(unittest.TestCase):
    def test_media(self):
        for row in ({"question": "What?", "image": b"png"},
                    {"question": "See figure. What is x?"},
                    {"prompt": [{"type": "image_url", "url": "url"}]}):
            with self.subTest(row=row), self.assertRaises(InvalidPrompt):
                normalize(row)
        self.assertEqual(normalize({"question": "Valid?", "image": None})["prompt"], "Valid?")

    def test_normalization(self):
        r = normalize({"question": "e\u0301 &amp;\u200b x\x00", "answer": "a&amp;b"})
        self.assertEqual((r["prompt"], r["answer_text"]), ("é & x", "a&b"))
        code = "def f():\n    print('&amp;')\n    "
        self.assertEqual(normalize({"prompt": code}, "humaneval")["prompt"], code)

    def test_length(self):
        for text in ("x", "\u200b", "one two three four"):
            with self.assertRaises(InvalidPrompt):
                normalize({"question": text}, max_tokens=3)
        with self.assertRaises(InvalidPrompt):
            normalize({"question": "one two"}, min_tokens=3)
        self.assertEqual(normalize({"question": "one two!"}, max_tokens=3)["prompt_tokens"], 3)

    def test_choices(self):
        for opts in ([], ["", "a"], [None, "b"], ["a", "a\u200b"], ["é", "e\u0301"]):
            with self.assertRaises(InvalidPrompt):
                normalize({"question": "Q?", "choices": opts})

    def test_labels(self):
        cases = [
            ("mmlu_physics_easy", dict(choices=["a", "b", "c"], answer=2), 2, "c"),
            ("medmcqa", dict(opa="a", opb="b", opc="c", opd="d", cop=2), 2, "c"),
            ("ai2_arc", dict(choices=dict(label=["1","2"], text=["a","b"]), answerKey="2"), 1, "b"),
            ("winogrande", dict(option1="a", option2="b", answer="1"), 0, "a"),
            ("mmlu_pro", dict(options=["a", "b"], answer="B"), 1, "b"),
        ]
        for key, fields, idx, text in cases:
            r = normalize(dict(question="Question?", **fields), key)
            self.assertEqual((r["answer_index"], r["answer_text"], r["answer_status"]), (idx, text, "ok"))

    def test_quality_counts(self):
        writer = RecordWriter(io.StringIO(), io.StringIO(), None, 1, 10)
        for idx, row in enumerate([{"question": "Q?"}, {"question": "x"},
                                   {"question": "Why?", "choices": ["a", "b"], "answer": 9}]):
            writer.write(DATASET_BY_KEY["mmlu_physics_easy"], row, "demo", None, "train", idx)
        self.assertEqual(writer.answers, {"missing": 1, "unresolved": 1})
        self.assertEqual(writer.reasons, {"prompt too short": 1})
        self.assertEqual(writer.lengths, {2: 2})

    def test_screening(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            external = root / "arena.jsonl"
            merged = root / "all_normalized.jsonl"
            common = " ".join(str(i) for i in range(13))
            external.write_text(json.dumps({"Question": common + " end"}) + "\n")
            rows = [
                dict(prompt="blocked?", split="test"),
                dict(prompt="BLOCKED?", choices=["a","b"]),
                dict(prompt="start " + common),
                dict(prompt="arena?", dataset="RouterArena"),
                dict(prompt="missing?", answer_status="missing"),
                dict(prompt="valid?"), dict(prompt="valid?"),
                dict(prompt="context BLOCKED?", metadata={"question": "blocked?"}),
            ]
            base = dict(split="train", answer_text="yes", answer_status="ok")
            merged.write_text("".join(json.dumps(base | row) + "\n" for row in rows))
            counts = screen(merged, [external])["counts"]
            self.assertEqual(counts, dict(protected=2, holdout_exact=2, holdout_shared_13gram=1,
                                          accepted=1, train_exact=1, no_reference=1))
            self.assertEqual(json.loads((root / "train_candidates.jsonl").read_text())["prompt"], "valid?")
            external.write_text('{"Question": ""}\n')
            with self.assertRaises(ValueError):
                screen(merged, [external])

    def test_compact_index_matches_dynamic(self):
        from scripts.screen_training import Index, questions

        dyn, comp = Index(compact=False), Index(compact=True)
        tail_q = "What is the exact largest positive real eigenvalue of this symmetric square matrix today?"
        long_doc = " ".join(f"tok{i}" for i in range(1500)) + " " + tail_q
        for row in (
            {"prompt": "Short exact prompt?"},
            {"prompt": long_doc},
        ):
            t = questions(row)
            dyn.add(t)
            comp.add(t)
        comp.freeze()
        for probe, expected in (
            ({"prompt": "short exact prompt?"}, "exact"),
            ({"prompt": f"prefix {tail_q} suffix"}, "shared_13gram"),
            ({"prompt": "completely unrelated prompt with zero overlapping tokens anywhere here"}, None),
        ):
            t = questions(probe)
            self.assertEqual(dyn.match(t), expected)
            self.assertEqual(comp.match(t), expected)


class DownloadedSchemaTests(unittest.TestCase):
    def test_svamp_equation(self):
        row = dict(Body="4 apples.", Question="How many?", Equation="((4.0-2.0)+3.0)", Answer="1")
        with self.assertRaisesRegex(InvalidPrompt, "disagree"):
            normalize(row, "svamp")
        self.assertEqual(normalize(dict(row, Answer="5"), "svamp")["answer_text"], "5")
        with self.assertRaises(InvalidPrompt):
            normalize(dict(row, Equation="sum([2, 3])"), "svamp")

    def test_medqa_both_schemas(self):
        nested = {"Question": "Q?", "Options": {"B": "two", "A": "one"},
                  "Correct Option": "B", "Correct Answer": "two"}
        for row in (dict(data=nested), dict(sent1="Q?", sent2="", ending0="one", ending1="two",
                                            ending2="three", ending3="four", label=1)):
            r = normalize(row, "medqa")
            self.assertEqual((r["prompt"], r["answer_index"], r["answer_text"]), ("Q?", 1, "two"))
        nested["Correct Answer"] = "one"
        with self.assertRaises(InvalidPrompt):
            normalize(dict(data=nested), "medqa")

    def test_physics_references(self):
        row = dict(questions="Q?", figures=None, solutions="Explanation", final_answers=["a", "b"])
        r = normalize(row, "physics_yale")
        self.assertEqual(json.loads(r["answer_text"]), ["a", "b"])
        with self.assertRaises(InvalidPrompt):
            normalize(dict(row, figures=["figure"]), "physics_yale")
        r = normalize(dict(problem="Q?", solution="Explanation", answers="42"), "ugphysics")
        self.assertEqual(r["answer_text"], "42")

    def test_sciq_and_missing_label(self):
        r = normalize(dict(question="Q?", support="See figure. Solution: yes.", correct_answer="yes",
                           distractor1="no", distractor2="x", distractor3="y"), "sciq")
        self.assertEqual(r["prompt"], "Q?")
        self.assertIn("support", r["metadata"])
        r = normalize(dict(question="Q?", opa="a", opb="b", opc="c", opd="d", cop=-1), "medmcqa")
        self.assertEqual(r["answer_status"], "missing")
        self.assertIsNone(r["answer_text"])

    def test_benchmark_and_context(self):
        from scripts.screen_training import training, questions
        self.assertFalse(training(dict(dataset="gsm_hard", split="train")))
        self.assertFalse(training(dict(dataset="aime_2022_2025", split="train")))
        self.assertEqual(len(questions(dict(prompt="4 apples. How many?",
                                            metadata=dict(Body="4 apples.", Question="How many?")))), 1)
        r = normalize(dict(question="Q?", answer="details #### 42"))
        self.assertEqual(r["answer_text"], "42")
        hm = normalize(
            dict(problem="Solve x.", solution="Step 1 [asy]draw((0,0));[/asy] Thus \\boxed{\\frac{3}{4}}."),
            "hendrycks_math",
        )
        self.assertEqual(hm["answer_text"], "\\frac{3}{4}")
        fq = normalize(
            dict(
                pre_text=["Company X revenue summary."],
                table=[["Year", "Rev"], ["2020", "100"], ["2021", "125"]],
                post_text=["All figures in USD millions."],
                question="What was the growth?",
                answer="25%",
            ),
            "finqa",
        )
        self.assertIn("Year | Rev", fq["prompt"])
        self.assertIn("Company X revenue summary.", fq["prompt"])
        self.assertIn("Question: What was the growth?", fq["prompt"])
        self.assertEqual(fq["answer_text"], "25%")
        lb = normalize(
            dict(contract="Clause 1: No resale.", question="Is resale allowed?", answer="No"),
            "legalbench",
        )
        self.assertIn("Clause 1: No resale.", lb["prompt"])
        self.assertIn("Question: Is resale allowed?", lb["prompt"])
