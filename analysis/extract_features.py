"""Write one feature row per distinct dataset commit, ignoring annotation labels."""
import argparse
import csv
import os
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass, fields
from typing import Optional

if __package__:
    from .commit_evidence import AnalysisFailed, CommitAnalysis, analyze_commit
else:
    from commit_evidence import AnalysisFailed, CommitAnalysis, analyze_commit


@dataclass(frozen=True)
class CommitFeatures:
    """Fields follow the CSV schema. None serializes as an empty cell."""

    DatasetID: str
    CommitId: str
    analyzed: int
    failure: str = ""
    message: Optional[str] = None
    n_files: Optional[int] = None
    n_added: Optional[int] = None
    n_modified: Optional[int] = None
    n_deleted: Optional[int] = None
    n_renamed: Optional[int] = None
    n_lfs: Optional[int] = None
    extensions: Optional[str] = None
    n_compared: Optional[int] = None
    n_cols_added: Optional[int] = None
    n_cols_removed: Optional[int] = None
    n_delim_changed: Optional[int] = None
    n_skipped: Optional[int] = None
    n_unread: Optional[int] = None
    n_parent_unread: Optional[int] = None

    @classmethod
    def from_analysis(cls, analysis: CommitAnalysis):
        """Summarize file operations and only measure deltas for compared files."""
        files = analysis.files
        ops = Counter(f.status[:1] for f in files)  # R100 is a rename.
        outcomes = Counter(f.outcome for f in files)
        compared = [f for f in files if f.outcome == "compared"]
        extensions = {os.path.splitext(f.path)[1][1:].lower() for f in files}
        return cls(
            DatasetID=analysis.dataset,
            CommitId=analysis.sha,
            analyzed=1,
            message=analysis.message,
            n_files=len(files),
            n_added=ops["A"],
            n_modified=ops["M"],
            n_deleted=ops["D"],
            n_renamed=ops["R"],
            n_lfs=sum(f.lfs is True for f in files),
            extensions=";".join(sorted(extensions - {""})),
            n_compared=len(compared),
            n_cols_added=sum(len(f.columns_added) for f in compared) if compared else None,
            n_cols_removed=sum(len(f.columns_removed) for f in compared) if compared else None,
            n_delim_changed=sum(f.delimiter_changed for f in compared) if compared else None,
            n_skipped=outcomes["skipped"],
            n_unread=outcomes["unread"],
            n_parent_unread=outcomes["parent_unread"],
        )


class FeatureExtractor:
    """Analyze each input pair once, preserving first appearance order."""

    def __init__(self, analyzer=analyze_commit):
        self.analyzer = analyzer

    def extract(self, dataset, sha) -> CommitFeatures:
        try:
            analysis = self.analyzer(dataset, sha, download=True)
        except AnalysisFailed as error:
            return CommitFeatures(dataset, sha, analyzed=0, failure=error.message)
        return CommitFeatures.from_analysis(analysis)

    def run(self, input_path, output_path):
        with open(input_path, newline="", encoding="utf-8-sig") as source:
            reader = csv.DictReader(source)
            if not {"DatasetID", "CommitId"}.issubset(reader.fieldnames or ()):
                raise ValueError("Input CSV requires DatasetID and CommitId columns")
            commits = dict.fromkeys((r["DatasetID"], r["CommitId"]) for r in reader)

        # Publish only a complete CSV, keeping any previous output on failure.
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", newline="", encoding="utf-8", delete=False,
                dir=os.path.dirname(os.path.abspath(output_path)),
            ) as target:
                temp_path = target.name
                writer = csv.DictWriter(target, fieldnames=[f.name for f in fields(CommitFeatures)])
                writer.writeheader()
                for dataset, sha in commits:
                    writer.writerow(asdict(self.extract(dataset, sha)))

            os.replace(temp_path, output_path)
            temp_path = None
        finally:
            if temp_path is not None:
                os.unlink(temp_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv")
    parser.add_argument("output_csv")
    args = parser.parse_args()
    FeatureExtractor().run(args.input_csv, args.output_csv)


if __name__ == "__main__":
    main()
