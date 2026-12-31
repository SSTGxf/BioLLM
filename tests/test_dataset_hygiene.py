"""Synthetic tests for src/dataset_hygiene.py.

Run: python -m unittest discover -s tests -p "test_dataset_hygiene.py" -v
No real dataset, cohort, checkpoint, or network access is involved.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dataset_hygiene import (  # noqa: E402
    Document,
    audit,
    containment,
    find_contamination,
    find_exact_duplicates,
    find_near_duplicates,
    load_documents,
    main,
    normalize,
)

Q = "What is a senescent cell and why does it refuse to die quietly"
LONG = (
    "Mitochondria generate most of the chemical energy needed to power "
    "the biochemical reactions of the cell through oxidative phosphorylation"
)


class NormalizeTests(unittest.TestCase):
    def test_case_punctuation_and_spacing_collapse(self):
        self.assertEqual(
            normalize("What  is a Senescent Cell?"), "what is a senescent cell"
        )

    def test_unicode_compatibility_forms_collapse(self):
        self.assertEqual(normalize("ﬁbroblast"), normalize("fibroblast"))


class DedupTests(unittest.TestCase):
    def test_exact_duplicates_ignore_formatting(self):
        docs = [Document("a", Q + "?"), Document("b", Q.upper()),
                Document("c", LONG)]
        groups = find_exact_duplicates(docs)
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0].document_ids, ["a", "b"])

    def test_empty_documents_are_not_duplicates(self):
        docs = [Document("a", "   "), Document("b", "?!")]
        self.assertEqual(find_exact_duplicates(docs), [])

    def test_near_duplicate_light_edit_flagged(self):
        edited = LONG.replace("most of the", "much of the")
        pairs = find_near_duplicates(
            [Document("a", LONG), Document("b", edited), Document("c", Q)],
            threshold=0.5, n=4,
        )
        self.assertEqual([(p.left_id, p.right_id) for p in pairs], [("a", "b")])
        self.assertGreaterEqual(pairs[0].similarity, 0.5)

    def test_exact_pair_not_double_reported_as_near(self):
        pairs = find_near_duplicates(
            [Document("a", LONG), Document("b", LONG)], threshold=0.5, n=4
        )
        self.assertEqual(pairs, [])

    def test_bad_threshold_rejected(self):
        with self.assertRaises(ValueError):
            find_near_duplicates([Document("a", LONG)], threshold=0.0)


class ContaminationTests(unittest.TestCase):
    def test_verbatim_question_inside_corpus_block(self):
        train = [Document("corpus:0", f"Intro text. {Q}? More text follows.")]
        heldout = [Document("bench:24", Q + "?")]
        hits = find_contamination(train, heldout)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].kind, "verbatim-substring")
        self.assertEqual(hits[0].heldout_id, "bench:24")

    def test_exact_match_kind(self):
        hits = find_contamination([Document("t", Q)], [Document("h", Q.upper())])
        self.assertEqual(hits[0].kind, "exact")

    def test_lightly_reworded_leak_flagged_by_shingles(self):
        reworded = LONG.replace("generate", "produce")
        hits = find_contamination(
            [Document("t", LONG)], [Document("h", reworded)],
            threshold=0.5, n=4,
        )
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].kind, "shingle-overlap")

    def test_clean_heldout_passes(self):
        train = [Document("t", LONG)]
        heldout = [Document("h", "Which organ pumps blood around the body")]
        self.assertEqual(find_contamination(train, heldout), [])

    def test_containment_not_jaccard_for_short_needle(self):
        needle = {(f"w{i}",) for i in range(4)}
        haystack = needle | {(f"x{i}",) for i in range(1000)}
        self.assertEqual(containment(needle, haystack), 1.0)


class AuditAndIoTests(unittest.TestCase):
    def test_audit_report_shape_and_counts(self):
        train = [Document("a", LONG), Document("b", LONG), Document("c", Q)]
        heldout = [Document("h", Q)]
        report = audit(train, heldout)
        data = report.to_dict()
        self.assertEqual(data["duplicate_documents"], 1)
        self.assertEqual(data["contaminated_heldout_ids"], ["h"])
        self.assertFalse(data["clean"])

    def test_load_benchmark_json_shape(self):
        payload = {"questions": [
            {"id": 24, "question": Q + "?",
             "options": ["A dead cell", "A stem cell"]},
        ]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bench.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            docs = load_documents(path)
        self.assertEqual(docs[0].id, "bench.json:24")
        self.assertIn("dead cell", docs[0].text)

    def test_load_text_blocks(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "qa.txt"
            path.write_text("First block.\n\nSecond block.\n", encoding="utf-8")
            docs = load_documents(path)
        self.assertEqual([d.id for d in docs], ["qa.txt:0", "qa.txt:1"])

    def test_cli_fail_on_contamination_exit_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            train = Path(tmp) / "train.txt"
            held = Path(tmp) / "held.txt"
            train.write_text(Q + "?\n", encoding="utf-8")
            held.write_text(Q + "?\n", encoding="utf-8")
            code = main(["--train", str(train), "--heldout", str(held),
                         "--fail-on-contamination"])
            clean_code = main(["--train", str(train)])
        self.assertEqual(code, 2)
        self.assertEqual(clean_code, 0)

    def test_cli_missing_file_is_error_not_clean(self):
        self.assertEqual(main(["--train", "/nonexistent/nope.txt"]), 1)


if __name__ == "__main__":
    unittest.main()
