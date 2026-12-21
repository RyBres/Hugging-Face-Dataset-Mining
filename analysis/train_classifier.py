"""Train a multi-label decision tree on commit features for Stage 2 (#92)."""
import argparse
import csv
import os
import tempfile
import warnings
from pathlib import Path

import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.tree import DecisionTreeClassifier

# Note that this only a baseline. Currently, the only features used are counts
# (structural features). Commit message (lexical/embeddings) and distinct file 
# extensions have not been incorporated (they should as a next step). Also note
# that the textual features will add hundreds of features, so would easily cause
# overfitting if only the gold-set is used.

KEY = ["DatasetID", "CommitId"]
COUNTS = [
    "n_files", "n_added", "n_modified", "n_deleted", "n_renamed", "n_lfs",
    "n_compared", "n_cols_added", "n_cols_removed", "n_delim_changed",
    "n_skipped", "n_unread", "n_parent_unread",
]


def read_features(path):
    """Use the same commit keys and numeric column order for both stages."""
    features = pd.read_csv(path, dtype=str, keep_default_na=False,
                           usecols=KEY + ["analyzed"] + COUNTS).set_index(KEY)
    if not features.index.is_unique:
        raise ValueError("Expected one feature row per dataset and commit")
    if not features["analyzed"].isin(["0", "1"]).all():
        raise ValueError("Expected analyzed to be 0 or 1")
    return features


def prepare_training_data(features_path, labels_path):
    """Join by DatasetID and CommitId, grouping labels per analyzed commit.

    Return a numeric DataFrame and a list of label sets in feature-file order.
    Commit keys are the index only. Missing deltas remain NaN, and a verified
    negative has an empty set. Unlabeled commits are excluded from training.
    """
    features = read_features(features_path)
    labels = pd.read_csv(labels_path, dtype=str, keep_default_na=False,
                         usecols=KEY + ["label"])
    labels["label"] = labels["label"].str.strip()
    if labels["label"].eq("").any():
        raise ValueError("Training labels cannot be blank")
    targets = labels.groupby(KEY, sort=False)["label"].agg(set)
    matched = features.loc[features.index.isin(targets.index)]
    failed = matched["analyzed"].eq("0")
    if failed.any():
        warnings.warn(f"Excluded {failed.sum()} labeled commits with failed analyses")
    training = matched.loc[~failed, COUNTS]
    if training.empty:
        raise ValueError("No analyzed commits matched the training labels")

    label_sets = []
    for key, types in targets.reindex(training.index).items():
        if "not-a-refactoring" in types and len(types) > 1:
            raise ValueError(f"Conflicting refactoring labels for {key}")
        label_sets.append(types - {"not-a-refactoring"})
    return training.apply(pd.to_numeric), label_sets


def train_classifier(features, label_sets):
    """Fit a shallow multi-output tree with one binary target per type."""
    encoder = MultiLabelBinarizer()
    targets = encoder.fit_transform(label_sets)
    if not len(encoder.classes_):
        raise ValueError("Training requires at least one positive refactoring label")

    # Counts are nonnegative, so -1 distinguishes missing evidence from zero.
    model = DecisionTreeClassifier(max_depth=4, random_state=42)
    model.fit(features.fillna(-1), targets)
    return model, encoder


def predict_labels(model, encoder, features):
    """Return one set of refactoring types per commit in input order."""
    predictions = model.predict(features.fillna(-1))
    # A tree trained on one label returns a vector, even for a 2D target.
    if predictions.ndim == 1:
        predictions = predictions.reshape(-1, 1)
    return [set(types) for types in encoder.inverse_transform(predictions)]


def export_predictions(model, encoder, features_path, output_path):
    """Write one row per predicted type, retaining failed analyses in input order."""
    features = read_features(features_path)
    analyzed = features["analyzed"].eq("1")
    counts = features.loc[analyzed, COUNTS].apply(pd.to_numeric)
    predictions = {}
    if not counts.empty:
        predictions = dict(zip(counts.index, predict_labels(model, encoder, counts)))

    output = Path(output_path)
    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        pending = Path(staging) / "predictions.csv"
        with pending.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow([*KEY, "analyzed", "predicted_label"])
            for key, success in analyzed.items():
                if not success:
                    writer.writerow([*key, 0, ""])
                    continue
                for label in sorted(predictions[key]) or ["not-a-refactoring"]:
                    writer.writerow([*key, 1, label])
        os.replace(pending, output)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Each predicted type gets one row. Empty predictions use "
               "'not-a-refactoring'. Failed analyses have a blank label.",
    )
    parser.add_argument("training_features_csv", type=Path, help="Extracted training features")
    parser.add_argument("training_labels_csv", type=Path, help="Gold labels, one row per type")
    parser.add_argument("prediction_features_csv", type=Path, help="Extracted features to classify")
    parser.add_argument("predictions_csv", type=Path, help="Destination for predicted labels")
    args = parser.parse_args(argv)
    inputs = (args.training_features_csv, args.training_labels_csv, args.prediction_features_csv)
    if args.predictions_csv.resolve() in {path.resolve() for path in inputs}:
        parser.error("The predictions file must be separate from the input files")
    try:
        features, labels = prepare_training_data(args.training_features_csv, args.training_labels_csv)
        model, encoder = train_classifier(features, labels)
        export_predictions(model, encoder, args.prediction_features_csv, args.predictions_csv)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
