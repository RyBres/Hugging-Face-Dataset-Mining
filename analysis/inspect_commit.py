#!/usr/bin/env python3
"""Verification helper for message-visible data-refactoring candidates.

Given a Hugging Face dataset and a commit, show enough to decide whether the
commit is a genuine data refactoring, WITHOUT downloading large LFS payloads.

Usage:
  python analysis/inspect_commit.py <dataset_id> <commit_sha>
  python analysis/inspect_commit.py --list [--type TYPE]   # list candidates from the CSV

What you see:
  - the commit message
  - file-level changes (rename/add/delete/modify), each flagged if the file is
    stored in Git LFS at that commit
  - for MODIFIED tabular files, the column-header diff vs the parent commit.
    Tabular means CSV, TSV or TAB, each optionally gzipped. The field separator
    is read out of each revision's own bytes rather than assumed from the file
    name, and a commit that changes it is reported as that rather than as a
    rewrite of every column (#79)
  - LFS-tracked files are flagged (download a version to inspect those)
  - with --show_rows, the head of the file at both revisions, for the case where
    the column set holds still and only the values move
  - a list of modified files left unanalyzed because their format is not one of
    the above, so that silence is never mistaken for "the data did not change"
  - when the dataset cannot be cloned at all, why: deleted or made private,
    restricted, renamed, or a failure on our side rather than the Hub's
  - when the commit is not in the repository, that it was never found, rather
    than the empty report a commit that changed nothing would produce

Renames/adds/deletes are visible from Git history alone (no download). Only
in-file changes to LFS-stored files (often parquet) need an actual download, and
that download is a ranged HTTP read of the first few lines, not a full payload.
"""
import argparse, csv, difflib, os, subprocess, sys, time, zlib

import requests

# Everything this report reads comes from the shared evidence module (#11), and
# is re-exported so that `inspect_commit.X` keeps naming what it always named.
from commit_evidence import *  # noqa: F401,F403
from commit_evidence import _clone, _fetch, _fetch_once, _auth_headers  # noqa: F401

CSV = os.path.join(os.path.dirname(__file__), "..", *CANDIDATES.split("/"))

def _to_stderr(line):
    print(line, file=sys.stderr)

def clone(ds):
    """Path to a local clone of ds; exits with the reason when there is none."""
    try:
        return _clone(ds, _to_stderr)
    except CloneFailed as e:
        sys.exit(e.message)

DIFF_MAX_LINES = 50        # lines of diff printed before we say what we cut

def explain(u, path, sha):
    """A rater-facing line for a header we could not read, keyed by disposition."""
    at = f"{path} at {sha[:10]}"
    if u.kind == "content_absent":
        return (f"no content for {at} on the Hub ({u.detail}); the object was never "
                f"uploaded for this revision, so a retry will not help")
    if u.kind == "access":
        return (f"cannot read {at} ({u.detail}); the repo looks private or gated, "
                f"set HF_TOKEN or HUGGINGFACE_HUB_TOKEN")
    if u.kind == "transport":
        return (f"could not fetch {at} ({u.detail}) after {RETRIES} tries; this is a "
                f"transport error, a later retry may succeed")
    if u.kind == "not_tabular":
        why = f" ({u.detail})" if u.detail else ""
        return (f"{at} did not resolve to readable delimited text{why}; likely a "
                f"format this tool does not read (see #43), not a fetch failure")
    return f"could not read {at}"

def print_capped(lines, indent="  "):
    """Print at most DIFF_MAX_LINES lines, and say so when there were more.

    Silent truncation reads as a short diff, which is a different claim.
    """
    for line in lines[:DIFF_MAX_LINES]:
        print(indent + line)
    if len(lines) > DIFF_MAX_LINES:
        print(f"{indent}... {len(lines) - DIFF_MAX_LINES} further lines not shown "
              f"(cap is {DIFF_MAX_LINES})")

def local_diff(repo, parent, sha, path):
    """Row diff for a file git actually holds. No network, no color, no textconv.

    Passing --no-textconv matters: git enables textconv drivers by default for
    `git diff`, and .gitattributes on a Hub dataset sets diff=lfs, so a driver
    could reach for the payload behind our back.
    """
    r = run("git", "-C", repo, "diff", "--no-color", "--no-textconv",
            parent, sha, "--", path)
    lines = r.stdout.splitlines()
    if not lines:
        print("  no textual difference in the file")
        return
    print_capped(lines)

def head_lines(ds, repo, rev, path):
    """First ROW_SAMPLE_LINES lines of rev:path, or an Unread.

    Reads the local blob where git holds the content and the Hub where git holds
    only an LFS pointer, decompressing a gzipped payload either way.
    """
    blob = show_blob(repo, rev, path)
    if blob is None:
        return ABSENT
    if looks_like_pointer(blob):
        return fetch_rows(ds, rev, path)
    text = gunzip_head(blob, ROW_READ_CAP).decode("utf-8", errors="replace")
    return text.split("\n")[:ROW_SAMPLE_LINES]

def row_sample(ds, repo, parent, sha, path):
    """Show the head of `path` at both revisions, for a values-only change.

    LFS-tracked blobs are read over the resolve endpoint, the same path
    fetch_header takes. The local clone cannot answer this: it is cloned under
    GIT_LFS_SKIP_SMUDGE, so `git diff` there prints the pointer's oid and size
    (#52), or, where smudge can still reach a classic LFS object, quietly pulls
    the whole payload, which is the download this tool exists to avoid.

    A gzipped file goes the same way even when git holds it in full, because
    `git diff` on compressed bytes reports only that they differ.

    What comes back is the head of the file, not a diff of it. A value change
    below the sample does not appear here, so an identical sample is reported as
    an identical sample rather than as "no change" (the #48 trap, one level down).

    Only reached once both headers read, which for an LFS-tracked file means
    that --download was passed: without it header() returns NO_DOWNLOAD and
    inspect() has already said so.
    """
    lfs = any(lfs_status(repo, rev, path) == "lfs" for rev in (parent, sha))
    if not lfs and not is_compressed(path):
        local_diff(repo, parent, sha, path)
        return

    if lfs:
        old_size, new_size = pointer_size(repo, parent, path), pointer_size(repo, sha, path)
        if old_size is not None and new_size is not None:
            if old_size != new_size:
                print(f"  payload size {old_size:,} -> {new_size:,} bytes "
                      f"({new_size - old_size:+,}): the data did change")
            else:
                print(f"  payload size unchanged at {old_size:,} bytes "
                      f"(equal size is not equal content)")

    old, new = head_lines(ds, repo, parent, path), head_lines(ds, repo, sha, path)
    for rev, rows in ((parent, old), (sha, new)):
        if isinstance(rows, Unread):
            print(f"  [warn] {explain(rows, path, rev)}; rows not shown",
                  file=sys.stderr)
    if isinstance(old, Unread) or isinstance(new, Unread):
        return

    diff = list(difflib.unified_diff(old, new, fromfile=f"{path}@{parent[:10]}",
                                     tofile=f"{path}@{sha[:10]}", lineterm=""))
    if not diff:
        print(f"  first {len(old)} lines identical at both revisions; whatever "
              f"changed is further into the file than this sample reaches")
        return
    print(f"  first {ROW_SAMPLE_LINES} lines at each revision (head sample, not a "
          f"diff of the whole file):")
    print_capped(diff)

def inspect(ds, sha, download, show_rows):
    try:
        a = analyze_commit(ds, sha, download, note=_to_stderr)
    except AnalysisFailed as e:
        sys.exit(e.message)
    print(f"# {ds} @ {sha[:10]}")
    print("message:", a.message, "\n")
    print("file changes:")
    if not a.files:
        # The revision resolved, so this is the genuine case analyze_commit keeps
        # distinguishable: a commit that exists and touched no files.
        print("  (none)")
    for f in a.files:
        print(f.line + ("   [stored in Git LFS]" if f.lfs else ""))

    # Warnings go to stderr at the point the file is reported, not while it is
    # analyzed: archive_evidence merges the two streams, and a [warn] belongs
    # next to the file it warns about.
    for f in a.files:
        if f.outcome == "unread":
            # Each disposition gets its own line: a rater must be able to tell a
            # retryable transport error from bytes that are simply not there (#47).
            if f.unread.kind == "absent":
                print(f"  [warn] git could not read {f.path} at {sha[:10]}; skipping",
                      file=sys.stderr)
            elif f.unread.kind == "no_download":
                print(f"\n[{f.path}] LFS-tracked -> download a version to inspect the "
                      f"data change")
            else:
                print(f"  [warn] {explain(f.unread, f.path, sha)}; cannot compare columns",
                      file=sys.stderr)
        elif f.outcome == "parent_unread":
            # Any Unread on the parent: we cannot diff columns. Say so rather than
            # silently falling through to "no column change".
            print(f"  [warn] could not read parent columns for {f.path}; "
                  f"column diff skipped", file=sys.stderr)
        elif f.outcome == "compared":
            # The separator is named on every report, changed or not, because a
            # column list read under one is not comparable to a column list read
            # under another and a reader cannot see which produced these (#79).
            if f.delimiter_changed:
                print(f"\n[{f.path}] delimiter change: {f.before.delim!r} -> {f.after.delim!r}")
                print(f"  the field separator itself changed. That is a data "
                      f"refactoring in its own right, and it is what this commit "
                      f"did to the file; the columns below are each read under "
                      f"their own revision's separator, so it does not also "
                      f"arrive as a rewrite of every column (#79)")
            else:
                print(f"\n[{f.path}] delimiter {f.after.delim!r} at both revisions")
            if f.columns_removed or f.columns_added:
                print("  column change:")
                print(f"    removed: {f.columns_removed}")
                print(f"    added:   {f.columns_added}")
            else:
                # #48: the column sets match. Say so rather than printing nothing,
                # which reads the same as "not looked at". The blob may still differ
                # in values (a column recomputed in place), which a header-only diff
                # cannot see.
                print("  no column-set change (values may still differ)")
            # Both headers read, so both revisions resolve and a row sample is
            # worth asking for. This runs for a changed column set too: a rater
            # who passed --show_rows should not get silence back.
            if show_rows:
                row_sample(ds, a.repo, a.parent, sha, f.path)

    if a.skipped:
        # Every modified file the tool declined to open is named. A README and a
        # parquet land here alike: the point is not to classify them but to keep
        # "not looked at" from reading as "looked at and found unchanged".
        print("\nnot analyzed:")
        for f in a.skipped:
            print(f"  {f.path}   [{f.skip_reason}]")
        print("  Nothing above says whether the contents of these changed.")

def list_candidates(typ=None):
    with open(CSV, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if typ and row["tentative_type"] != typ: continue
            print(f"{row['tentative_type']:32} {row['DatasetID']:42} {row['CommitId'][:10]}  {row['log_message'][:55]}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", nargs="?"); ap.add_argument("commit", nargs="?")
    ap.add_argument("--list", action="store_true"); ap.add_argument("--type")
    ap.add_argument("--download", action="store_true",
                    help="read LFS-tracked content over the Hub's resolve endpoint")
    ap.add_argument("--show_rows", action="store_true",
                    help=f"show the first {ROW_SAMPLE_LINES} lines of each modified "
                         f"table at both revisions; needs --download for LFS-tracked "
                         f"files")
    a = ap.parse_args()
    if a.list: list_candidates(a.type)
    elif a.dataset and a.commit: inspect(a.dataset, a.commit,a.download,a.show_rows)
    else: ap.print_help()
