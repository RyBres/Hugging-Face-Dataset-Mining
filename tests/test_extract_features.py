"""Feature extraction over temporary Git repositories and labeled CSVs (#89)."""
import csv
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import commit_evidence as ce
from extract_features import CommitFeatures, FeatureExtractor


class ExtractFeaturesTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.repo = self.root / "repo"
        self.repo.mkdir()
        self.git("init", "-q")
        self.git("config", "user.email", "t@example.com")
        self.git("config", "user.name", "t")
        clone = mock.patch.object(ce, "_clone", return_value=str(self.repo))
        clone.start()
        self.addCleanup(clone.stop)
        self.extractor = FeatureExtractor()

    def git(self, *args):
        return subprocess.run(["git", *args], cwd=self.repo, check=True,
                              capture_output=True, text=True).stdout.strip()

    def commit(self, files, msg="c", delete=()):
        for path, contents in files.items():
            (self.repo / path).write_text(contents, encoding="utf-8")
        for path in delete:
            (self.repo / path).unlink()
        self.git("add", "-A")
        self.git("commit", "-q", "-m", msg)
        return self.git("rev-parse", "HEAD")

    def write_input(self, rows):
        source = self.root / "input.csv"
        with source.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["DatasetID", "CommitId", "label"])
            writer.writerows(rows)
        return source

    def extract_csv(self, rows):
        source = self.write_input(rows)
        target = self.root / "output.csv"
        self.extractor.run(source, target)
        with target.open(newline="", encoding="utf-8") as stream:
            return list(csv.DictReader(stream))

    def test_column_changes_summed_across_files(self):
        self.commit({"train.csv": "a,b\n1,2\n", "test.csv": "x,y\n3,4\n"})
        sha = self.commit({"train.csv": "a,c,d\n1,3,4\n",
                           "test.csv": "x;y;z\n3;4;5\n"}, "Update columns")
        row = self.extractor.extract("fake/ds", sha)
        self.assertEqual((row.DatasetID, row.CommitId), ("fake/ds", sha))
        self.assertEqual((row.analyzed, row.failure, row.message), (1, "", "Update columns"))
        self.assertEqual((row.n_files, row.n_modified, row.n_compared), (2, 2, 2))
        self.assertEqual((row.n_cols_added, row.n_cols_removed), (3, 1))
        self.assertEqual(row.n_delim_changed, 1)

    def test_unchanged_headers_have_zero_deltas(self):
        self.commit({"data.csv": "a,b\n1,2\n"})
        sha = self.commit({"data.csv": "a,b\n3,4\n"})
        row = self.extractor.extract("fake/ds", sha)
        self.assertEqual(row.n_compared, 1)
        self.assertEqual((row.n_cols_added, row.n_cols_removed, row.n_delim_changed),
                         (0, 0, 0))

    def test_lfs_pointer_without_contents_is_unread(self):
        pointer = "version https://git-lfs.github.com/spec/v1\noid sha256:{}\nsize 10\n"
        self.commit({"data.csv": pointer.format("a" * 64)})
        sha = self.commit({"data.csv": pointer.format("b" * 64)})
        analysis = ce.analyze_commit("fake/ds", sha, download=False)
        row = CommitFeatures.from_analysis(analysis)
        self.assertEqual((row.n_lfs, row.n_unread, row.n_compared), (1, 1, 0))
        self.assertIsNone(row.n_cols_added)
        self.assertIsNone(row.n_cols_removed)
        self.assertIsNone(row.n_delim_changed)

    def test_added_and_deleted_files(self):
        self.commit({"old.tsv": "a\tb\n1\t2\n"})
        sha = self.commit({"new.CSV": "x,y\n3,4\n"}, delete=["old.tsv"])
        row = self.extractor.extract("fake/ds", sha)
        self.assertEqual((row.n_files, row.n_added, row.n_deleted), (2, 1, 1))
        self.assertEqual((row.n_modified, row.n_renamed, row.n_compared), (0, 0, 0))
        self.assertEqual(row.extensions, "csv;tsv")

    def test_renamed_file(self):
        self.commit({"old.csv": "a,b\n1,2\n"})
        (self.repo / "old.csv").rename(self.repo / "new.csv")
        sha = self.commit({}, "Rename data file")
        row = self.extractor.extract("fake/ds", sha)
        self.assertEqual((row.n_files, row.n_renamed), (1, 1))
        self.assertEqual((row.n_added, row.n_deleted), (0, 0))
        self.assertEqual((row.n_modified, row.n_compared), (0, 0))

    def assert_interrupted_run(self, target):
        self.commit({"data.csv": "a,b\n1,2\n"})
        first = self.commit({"data.csv": "a,b\n3,4\n"})
        second = self.commit({"data.csv": "a,b\n5,6\n"})
        source = self.write_input([("fake/ds", first, "update"),
                                   ("fake/ds", second, "update")])

        def analyze(dataset, sha, download):
            if sha == second:
                raise RuntimeError("connection lost")
            return ce.analyze_commit(dataset, sha, download)

        before = set(self.root.iterdir())
        with self.assertRaisesRegex(RuntimeError, "connection lost"):
            FeatureExtractor(analyze).run(source, target)
        self.assertEqual(set(self.root.iterdir()), before, "Unexpected output or temporary file")

    def test_unexpected_failure_leaves_no_output(self):
        target = self.root / "output.csv"
        self.assert_interrupted_run(target)
        self.assertFalse(target.exists())

    def test_unexpected_failure_preserves_existing_output(self):
        target = self.root / "output.csv"
        original = b"DatasetID,CommitId\r\nprevious/ds,abc123\r\n"
        target.write_bytes(original)
        self.assert_interrupted_run(target)
        self.assertEqual(target.read_bytes(), original)

    @unittest.skipUnless(os.name == "posix", "Requires POSIX file permissions")
    def test_output_mode_follows_umask(self):
        source = self.write_input([])
        for mask, expected in [(0o022, 0o644), (0o027, 0o640), (0o077, 0o600)]:
            with self.subTest(mask=oct(mask)):
                target = self.root / f"features-{mask:o}.csv"
                previous = os.umask(mask)
                try:
                    self.extractor.run(source, target)
                finally:
                    os.umask(previous)
                self.assertEqual(stat.S_IMODE(target.stat().st_mode), expected)

    def test_successful_run_replaces_existing_output(self):
        target = self.root / "output.csv"
        target.write_bytes(b"previous output\n")
        self.commit({"data.csv": "a,b\n1,2\n"})
        sha = self.commit({"data.csv": "a,b\n3,4\n"})
        row, = self.extract_csv([("fake/ds", sha, "update")])
        self.assertEqual((row["DatasetID"], row["CommitId"], row["analyzed"]),
                         ("fake/ds", sha, "1"))
        self.assertNotIn(b"previous output", target.read_bytes())

    def test_missing_commit_leaves_features_blank_and_continues(self):
        self.commit({"data.csv": "a,b\n1,2\n"})
        sha = self.commit({"data.csv": "a,b\n3,4\n"})
        missing = "0" * 40
        failed, valid = self.extract_csv([("fake/ds", missing, "unknown"),
                                          ("fake/ds", sha, "update")])
        self.assertEqual(failed["CommitId"], missing)
        self.assertEqual(failed["analyzed"], "0")
        self.assertEqual(failed["failure"], ce.missing_commit("fake/ds", missing))
        for field, value in failed.items():
            if field not in ("DatasetID", "CommitId", "analyzed", "failure"):
                self.assertEqual(value, "", field)
        self.assertEqual((valid["CommitId"], valid["analyzed"]), (sha, "1"))

    def test_duplicate_labels_analyze_each_pair_once_in_input_order(self):
        self.commit({"data.csv": "a,b\n1,2\n"})
        sha = self.commit({"data.csv": "a,c\n1,3\n"})
        analyzer = mock.Mock(wraps=ce.analyze_commit)
        self.extractor = FeatureExtractor(analyzer)
        rows = self.extract_csv([("z/ds", sha, "add column"),
                                 ("a/ds", sha, "update"),
                                 ("z/ds", sha, "remove column")])
        self.assertEqual(analyzer.call_args_list, [
            mock.call("z/ds", sha, download=True),
            mock.call("a/ds", sha, download=True),
        ])
        self.assertEqual([(r["DatasetID"], r["CommitId"]) for r in rows],
                         [("z/ds", sha), ("a/ds", sha)])
        self.assertNotIn("label", rows[0])


if __name__ == "__main__":
    unittest.main()
