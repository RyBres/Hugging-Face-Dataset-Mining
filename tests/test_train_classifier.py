"""Offline tests for multi-label commit classification (#92)."""
import csv
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from train_classifier import (COUNTS, KEYWORDS, featurize, main, predict_labels,
                              prepare_training_data, train_classifier)


class TrainingDataTest(unittest.TestCase):
    def prepare(self, rows, labels):
        features = io.StringIO()
        writer = csv.DictWriter(features, fieldnames=[
            "DatasetID", "CommitId", "analyzed", "message", "extensions", *COUNTS
        ])
        writer.writeheader()
        for dataset, sha, values in rows:
            writer.writerow({"DatasetID": dataset, "CommitId": sha, "analyzed": 1,
                             "message": "update", "extensions": "csv", **values})
        features.seek(0)
        annotations = io.StringIO()
        writer = csv.writer(annotations)
        writer.writerow(["DatasetID", "CommitId", "label"])
        writer.writerows(labels)
        annotations.seek(0)
        return prepare_training_data(features, annotations)

    def test_aligns_features_and_labels_by_dataset_and_commit(self):
        features, labels = self.prepare(
            [("b", "001", {"n_files": 3}), ("a", "001", {"n_files": 2}),
             ("a", "002", {"n_files": 1})],
            [("a", "001", "rename file"), ("b", "001", "not-a-refactoring")])
        self.assertEqual(features.index.tolist(), [("b", "001"), ("a", "001")])
        self.assertEqual(features["n_files"].tolist(), [3, 2])
        self.assertEqual(features.columns.tolist(), [*COUNTS, *KEYWORDS, "ext_csv"])
        self.assertEqual(labels, [set(), {"rename file"}])

    def test_groups_multiple_labels_per_commit(self):
        features, labels = self.prepare(
            [("a", "1", {})],
            [("a", "1", "merge"), ("a", "1", "standardize"), ("a", "1", "merge")])
        self.assertEqual(len(features), 1)
        self.assertEqual(labels, [{"merge", "standardize"}])

    def test_excludes_failed_analyses(self):
        with self.assertWarnsRegex(UserWarning, "Excluded 1"):
            features, labels = self.prepare(
                [("a", "1", {"analyzed": 0}), ("a", "2", {"n_files": 1})],
                [("a", "1", "merge"), ("a", "2", "standardize")])
        self.assertEqual(features.index.tolist(), [("a", "2")])
        self.assertEqual(labels, [{"standardize"}])

    def test_missing_deltas_are_distinct_from_zero(self):
        features, _ = self.prepare(
            [("a", "1", {"n_compared": 0}), ("a", "2", {"n_compared": 1,
              "n_cols_added": 0, "n_cols_removed": 0, "n_delim_changed": 0})],
            [("a", "1", "merge"), ("a", "2", "standardize")])
        for column in ("n_cols_added", "n_cols_removed", "n_delim_changed"):
            self.assertTrue(pd.isna(features.iloc[0][column]))
            self.assertEqual(features.iloc[1][column], 0)

    def test_keywords_ignore_file_names(self):
        messages = ["Clean up repo", "Upload clean_data_0.csv",
                    "Remove duplicate rows from train.csv", "Upload merged_s.csv."]
        features, _ = self.prepare(
            [("a", str(i), {"message": m}) for i, m in enumerate(messages)],
            [("a", str(i), "merge") for i in range(len(messages))])
        self.assertEqual(features["kw_cleaning"].tolist(), [1, 0, 0, 0])
        self.assertEqual(features["kw_deduplication"].tolist(), [0, 0, 1, 0])
        self.assertEqual(features["kw_merge"].tolist(), [0, 0, 0, 0])

    def test_file_names_may_span_spaces_and_long_extensions(self):
        messages = ["Upload cleaned_data - cleaned_data (5).csv", "Upload merged_train.parquet",
                    "Upload cleanpasswordlist(modified).csv", "Dedup:data.csv",
                    "Merge(train.csv, test.csv)", "Clean - data.csv",
                    "Merge 'main' of https://huggingface.co/datasets/a/merged"]
        features, _ = self.prepare(
            [("a", str(i), {"message": m}) for i, m in enumerate(messages)],
            [("a", str(i), "merge") for i in range(len(messages))])
        self.assertEqual(features["kw_cleaning"].tolist(), [0, 0, 0, 0, 0, 1, 0])
        self.assertEqual(features["kw_merge"].tolist(), [0, 0, 0, 0, 1, 0, 1])
        self.assertEqual(features["kw_deduplication"].tolist(), [0, 0, 0, 1, 0, 0, 0])

    def test_keyword_stems_cover_variants(self):
        messages = ["normal json", "Reformat repo", "Refactor metadata structure"]
        features, _ = self.prepare(
            [("a", str(i), {"message": m}) for i, m in enumerate(messages)],
            [("a", str(i), "merge") for i in range(len(messages))])
        self.assertEqual(features["kw_normalize"].tolist(), [1, 1, 0])
        self.assertEqual(features["kw_restructure"].tolist(), [0, 0, 1])

    def test_one_indicator_per_training_extension(self):
        features, _ = self.prepare(
            [("a", "1", {"extensions": "csv;tsv"}), ("a", "2", {"extensions": "parquet"}),
             ("a", "3", {"extensions": ""})],
            [("a", "1", "merge"), ("a", "2", "merge"), ("a", "3", "merge")])
        self.assertEqual(features.filter(like="ext_").to_dict("list"), {
            "ext_csv": [1, 0, 0], "ext_parquet": [0, 1, 0], "ext_tsv": [1, 0, 0]})

    def test_given_extensions_replace_those_found(self):
        rows = pd.DataFrame([{"message": "", "extensions": "parquet;csv",
                              **{name: "0" for name in COUNTS}}])
        features = featurize(rows, ["csv", "json"])
        self.assertEqual(features.filter(like="ext_").to_dict("list"),
                         {"ext_csv": [1], "ext_json": [0]})

    def test_rejects_conflicting_labels(self):
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            self.prepare([("a", "1", {})],
                         [("a", "1", "merge"), ("a", "1", "not-a-refactoring")])

    def test_rejects_empty_training_set(self):
        with self.assertRaisesRegex(ValueError, "No analyzed commits"):
            self.prepare([("a", "1", {})], [("a", "2", "merge")])

    def test_rejects_duplicate_feature_rows(self):
        with self.assertRaisesRegex(ValueError, "one feature row"):
            self.prepare([("a", "1", {}), ("a", "1", {})], [("a", "1", "merge")])


class ClassifierTest(unittest.TestCase):
    def setUp(self):
        self.features = pd.DataFrame({"n_cols_added": [0, 1, 1],
                                      "n_cols_removed": [0, 0, 1]})
        self.labels = [set(), {"add column(s)"}, {"add column(s)", "delete column(s)"}]

    def test_predicts_multiple_labels_for_one_commit(self):
        model, encoder = train_classifier(self.features, self.labels)
        predictions = predict_labels(model, encoder, self.features.iloc[[2, 0, 1]])
        self.assertEqual(predictions, [self.labels[2], set(), self.labels[1]])

    def test_selects_training_columns_by_name(self):
        model, encoder = train_classifier(self.features, self.labels)
        reordered = self.features[self.features.columns[::-1]]
        self.assertEqual(predict_labels(model, encoder, reordered), self.labels)

    def test_predictions_are_reproducible(self):
        first = train_classifier(self.features, self.labels)
        second = train_classifier(self.features, self.labels)
        self.assertEqual(predict_labels(*first, self.features),
                         predict_labels(*second, self.features))

    def test_single_label_with_missing_and_zero_counts(self):
        features = pd.DataFrame({"n_cols_added": [float("nan"), 0]})
        labels = [set(), {"standardize"}]
        model, encoder = train_classifier(features, labels)
        self.assertEqual(predict_labels(model, encoder, features), labels)
        self.assertTrue(pd.isna(features.iloc[0, 0]))

    def test_rejects_all_negative_training_set(self):
        with self.assertRaisesRegex(ValueError, "positive refactoring label"):
            train_classifier(self.features, [set(), set(), set()])


class PredictionCsvTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.training = root / "train.csv"
        self.labels = root / "labels.csv"
        self.candidates = root / "candidates.csv"
        self.output = root / "predictions.csv"
        self.write_features(self.training, [("1", 1, 0), ("2", 1, 2)])
        self.labels.write_text(
            "DatasetID,CommitId,label\nds,1,not-a-refactoring\n"
            "ds,2,standardize\nds,2,add column(s)\n", encoding="utf-8")

    def write_features(self, path, rows):
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["DatasetID", "CommitId", "analyzed", "message", "extensions",
                             *reversed(COUNTS)])
            for sha, analyzed, added, *text in rows:
                message, extensions = text or ("update", "csv")
                counts = {name: 0 if analyzed else "" for name in COUNTS}
                counts["n_cols_added"] = added
                writer.writerow(["ds", sha, analyzed, message if analyzed else "",
                                 extensions if analyzed else "", *reversed(counts.values())])

    def run_cli(self):
        main([str(p) for p in (self.training, self.labels, self.candidates, self.output)])
        with self.output.open(newline="", encoding="utf-8") as stream:
            return list(csv.reader(stream))

    def test_preserves_commit_order_and_distinguishes_failed_from_negative(self):
        self.write_features(self.candidates, [("009", 1, 2), ("003", 0, ""), ("006", 1, 0)])
        self.assertEqual(self.run_cli(), [
            ["DatasetID", "CommitId", "analyzed", "predicted_label"],
            ["ds", "009", "1", "add column(s)"],
            ["ds", "009", "1", "standardize"],
            ["ds", "003", "0", ""],
            ["ds", "006", "1", "not-a-refactoring"],
        ])

    def test_message_separates_types_with_identical_counts(self):
        self.write_features(self.training, [
            ("1", 1, 0, "Remove duplicate rows", "csv"),
            ("2", 1, 0, "Standardize date format", "csv"),
            ("3", 1, 0, "Upload data.csv", "csv")])
        self.labels.write_text("DatasetID,CommitId,label\nds,1,deduplication\n"
                               "ds,2,standardize\nds,3,not-a-refactoring\n",
                               encoding="utf-8")
        self.write_features(self.candidates, [
            ("7", 1, 0, "Drop duplicates", "csv"),
            ("8", 1, 0, "standardise encoding", "csv"),
            ("9", 1, 0, "Upload dedup.json", "json")])
        self.assertEqual(self.run_cli()[1:], [
            ["ds", "7", "1", "deduplication"],
            ["ds", "8", "1", "standardize"],
            ["ds", "9", "1", "not-a-refactoring"],
        ])

    def test_no_analyzable_candidates(self):
        for rows in ([], [("003", 0, "")]):
            with self.subTest(rows=rows):
                self.write_features(self.candidates, rows)
                expected = [["ds", "003", "0", ""]] if rows else []
                self.assertEqual(self.run_cli()[1:], expected)

    def test_refuses_to_overwrite_input(self):
        self.output = self.labels
        original = self.labels.read_bytes()
        with redirect_stderr(io.StringIO()) as error, self.assertRaises(SystemExit):
            self.run_cli()
        self.assertIn("separate from the input", error.getvalue())
        self.assertEqual(self.labels.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
