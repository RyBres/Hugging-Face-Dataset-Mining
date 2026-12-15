"""Tests for `analyze_commit()`, the evidence a classifier reads (#11).

What these pin is the returned `CommitAnalysis` itself, field by field, rather
than the report `inspect()` prints from it: a featurizer codes against these
values, so a change that kept the printed text and broke a field must fail here.
Over throwaway git repos, so git runs for real; nothing touches the network.
"""
import io, os, shutil, subprocess, sys, tempfile, unittest
from contextlib import redirect_stdout, redirect_stderr
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "analysis"))
import commit_evidence as ce

POINTER = "version https://git-lfs.github.com/spec/v1\noid sha256:{oid}\nsize {size}\n"


def git(repo, *args):
    return subprocess.run(["git", "-C", repo, *args], check=True,
                          capture_output=True, text=True).stdout.strip()


class AnalyzeCommitTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        git(self.tmp, "init", "-q", ".")
        git(self.tmp, "config", "user.email", "t@example.com")
        git(self.tmp, "config", "user.name", "t")
        clone = mock.patch.object(ce, "_clone", lambda ds, note: self.tmp)
        clone.start()
        self.addCleanup(clone.stop)

    def commit(self, files, msg="c", delete=()):
        """Write `files` ({path: text}), delete `delete`, commit, return the SHA."""
        for path, text in files.items():
            full = os.path.join(self.tmp, path)
            os.makedirs(os.path.dirname(full), exist_ok=True)
            with open(full, "w", encoding="utf-8") as f:
                f.write(text)
            git(self.tmp, "add", path)
        for path in delete:
            git(self.tmp, "rm", "-q", path)
        git(self.tmp, "commit", "-q", "--allow-empty", "-m", msg)
        return git(self.tmp, "rev-parse", "HEAD")

    def analyze(self, sha, download=False):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            a = ce.analyze_commit("fake/ds", sha, download)
        # The whole point of analyze_commit: findings are data, never output.
        self.assertEqual(out.getvalue(), "")
        self.assertEqual(err.getvalue(), "")
        return a

    def file(self, a, path):
        return next(f for f in a.files if f.path == path)

    def test_commit_level_fields(self):
        parent = self.commit({"data.csv": "a,b\n1,2\n"}, "first")
        sha = self.commit({"data.csv": "a,b\n3,4\n"}, "Update data.csv")
        a = self.analyze(sha)
        self.assertEqual((a.dataset, a.sha, a.parent, a.message),
                         ("fake/ds", sha, parent, "Update data.csv"))
        self.assertEqual(a.notes, [])

    def test_column_change_is_compared(self):
        self.commit({"data.csv": "a,b,c\n1,2,3\n"})
        sha = self.commit({"data.csv": "a,c,d\n1,3,4\n"})
        f = self.file(self.analyze(sha), "data.csv")
        self.assertEqual((f.status, f.outcome, f.lfs), ("M", "compared", False))
        self.assertEqual(f.before.columns, ["a", "b", "c"])
        self.assertEqual(f.after.columns, ["a", "c", "d"])
        self.assertEqual(f.columns_removed, ["b"])
        self.assertEqual(f.columns_added, ["d"])
        self.assertFalse(f.delimiter_changed)

    def test_unchanged_columns_are_compared_not_absent(self):
        """#11: an empty column delta must be a finding, not a missing value."""
        self.commit({"data.csv": "a,b\n1,2\n"})
        sha = self.commit({"data.csv": "a,b\n9,9\n"})
        f = self.file(self.analyze(sha), "data.csv")
        self.assertEqual(f.outcome, "compared")
        self.assertEqual((f.columns_added, f.columns_removed), ([], []))

    def test_delimiter_change_is_its_own_finding(self):
        """#79: a new separator is not a rewrite of every column."""
        self.commit({"data.csv": "a,b,c\n1,2,3\n"})
        sha = self.commit({"data.csv": "a;b;c\n1;2;3\n"})
        f = self.file(self.analyze(sha), "data.csv")
        self.assertTrue(f.delimiter_changed)
        self.assertEqual((f.before.delim, f.after.delim), (",", ";"))
        self.assertEqual((f.columns_added, f.columns_removed), ([], []))

    def test_unreadable_format_is_skipped_with_a_reason(self):
        """#55: a modified file never opened must not look like an unchanged one."""
        self.commit({"README.md": "one\n", "data.parquet": "x"})
        sha = self.commit({"README.md": "two\n", "data.parquet": "y"})
        a = self.analyze(sha)
        self.assertEqual([f.path for f in a.skipped], ["README.md", "data.parquet"])
        for f in a.skipped:
            self.assertEqual(f.outcome, "skipped")
            self.assertIn("#43", f.skip_reason)
            self.assertIsNone(f.before)
            self.assertIsNone(f.delimiter_changed)

    def test_lfs_file_without_download_is_unread_not_unchanged(self):
        self.commit({"data.csv": POINTER.format(oid="aa", size=10)})
        sha = self.commit({"data.csv": POINTER.format(oid="bb", size=20)})
        f = self.file(self.analyze(sha), "data.csv")
        self.assertTrue(f.lfs)
        self.assertEqual(f.outcome, "unread")
        self.assertEqual(f.unread.kind, "no_download")
        self.assertIsNone(f.columns_added)  # no delta claimed when none was read
        self.assertIsNone(f.delimiter_changed)

    def test_parent_side_unread_is_recorded(self):
        """The commit side read, the parent side did not: no delta is invented."""
        self.commit({"data.csv": POINTER.format(oid="aa", size=10)})
        sha = self.commit({"data.csv": "a,b\n1,2\n"})
        f = self.file(self.analyze(sha), "data.csv")
        self.assertEqual(f.outcome, "parent_unread")
        self.assertEqual(f.unread.kind, "no_download")
        self.assertEqual(f.after.columns, ["a", "b"])
        self.assertIsNone(f.columns_removed)
        self.assertIsNone(f.delimiter_changed)

    def test_added_and_deleted_files_carry_their_ops(self):
        self.commit({"old.csv": POINTER.format(oid="aa", size=1)})
        sha = self.commit({"new.csv": "a\n1\n"}, delete=["old.csv"])
        a = self.analyze(sha)
        ops = {f.path: (f.status, f.outcome) for f in a.files}
        self.assertEqual(ops, {"new.csv": ("A", None), "old.csv": ("D", None)})
        self.assertEqual([f.delimiter_changed for f in a.files], [None, None])
        # A delete leaves no blob at the commit, so LFS is read off the parent.
        self.assertTrue(self.file(a, "old.csv").lfs)
        self.assertFalse(self.file(a, "new.csv").lfs)

    def test_empty_commit_has_no_files(self):
        self.commit({"data.csv": "a\n1\n"})
        sha = self.commit({}, "nothing")
        a = self.analyze(sha)
        self.assertEqual((a.files, a.skipped), ([], []))

    def test_missing_commit_raises_rather_than_exits(self):
        """#71, for a caller looping over many commits: catchable, and says why."""
        self.commit({"data.csv": "a\n1\n"})
        missing = "0" * 40
        with self.assertRaises(ce.CommitNotFound) as e:
            self.analyze(missing)
        self.assertIsInstance(e.exception, ce.AnalysisFailed)
        self.assertIn(missing, e.exception.message)
        self.assertEqual(e.exception.notes, [])

    def test_clone_failure_raises_with_notes_so_far(self):
        def failing(ds, note):
            note("[note] renamed")
            raise ce.CloneFailed("gone", status=None)
        seen = []
        with mock.patch.object(ce, "_clone", failing):
            with self.assertRaises(ce.CloneFailed) as e:
                ce.analyze_commit("fake/ds", "0" * 40, False, note=seen.append)
        self.assertEqual(e.exception.message, "gone")
        self.assertEqual(e.exception.notes, ["[note] renamed"])
        self.assertEqual(seen, ["[note] renamed"])  # handed over as it was found

    def test_provenance_notes_are_kept_on_the_result(self):
        def renamed(ds, note):
            note("[note] renamed")
            return self.tmp
        sha = self.commit({"data.csv": "a\n1\n"})
        with mock.patch.object(ce, "_clone", renamed):
            a = self.analyze(sha)
        self.assertEqual(a.notes, ["[note] renamed"])


if __name__ == "__main__":
    unittest.main()
