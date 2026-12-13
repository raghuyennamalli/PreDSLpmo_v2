#!/usr/bin/env python3

"""
PredLPMO SGD Model Training

1. Train eight binary family-vs-Non-LPMO classifiers.
2. Train three nine-class multiclass SGD classifiers:
       - log_loss
       - hinge
       - modified_huber

The binary models are separate family-vs-Non-LPMO classifiers.
The multiclass model predicts one of nine classes:
AA9, AA10, AA11, AA13, AA14, AA15, AA16, AA17, Non-LPMO.
"""

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


warnings.filterwarnings("ignore", category=ConvergenceWarning)



BASE = Path(
    "/media/ragothaman/yennamalli/Sweety/LPMO_NEW/New_Version/"
    "Cluster_Aware_Spliting_Changed/Training_Validation_Final"
)

FEATURE_DIR = BASE / "Feature_Extraction"

BINARY_DATASET_DIR = (
    FEATURE_DIR / "EFS" / "binary_datasets"
)

BINARY_EFS_DIR = (
    FEATURE_DIR / "EFS" / "binary_results"
)

MULTICLASS_DATASET = (
    FEATURE_DIR
    / "combined_dataset"
    / "multiclass_training"
    / "PredLPMO_multiclass_training_clean.csv"
)

MULTICLASS_EFS = (
    FEATURE_DIR
    / "EFS"
    / "multiclass_results"
    / "multiclass_EFS_gt_0.5.csv"
)

FOLD_DIR = (
    FEATURE_DIR
    / "Cluster_Aware_CV"
    / "fold_assignments"
)

OUTPUT_DIR = (
    FEATURE_DIR
    / "Cluster_Aware_CV"
    / "SGD_FINAL_MODELS"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)



RANDOM_STATE = 42
N_SPLITS = 5

FAMILIES = [
    "AA9",
    "AA10",
    "AA11",
    "AA13",
    "AA14",
    "AA15",
    "AA16",
    "AA17",
]

CLASS_NAMES = {
    0: "AA9",
    1: "AA10",
    2: "AA11",
    3: "AA13",
    4: "AA14",
    5: "AA15",
    6: "AA16",
    7: "AA17",
    8: "Non-LPMO",
}

CLASS_LABELS = list(CLASS_NAMES.keys())

LOSS_FUNCTIONS = [
    "log_loss",
    "hinge",
    "modified_huber",
]

ALPHAS = [
    1e-7,
    1e-6,
    1e-5,
    1e-4,
    1e-3,
    1e-2,
    1e-1,
    1.0,
]

MAX_ITERS = [
    1000,
    2000,
]

EXPECTED_BINARY_EFS_COUNTS = {
    "AA9": 13,
    "AA10": 11,
    "AA11": 14,
    "AA13": 9,
    "AA14": 5,
    "AA15": 5,
    "AA16": 8,
    "AA17": 1,
}

EXPECTED_MULTICLASS_EFS_COUNT = 12



def normalize_id(value):
    """Normalize a sequence identifier."""

    value = str(value).strip().lstrip(">")

    if not value or value.lower() == "nan":
        raise ValueError("Empty or missing sequence ID encountered.")

    return value.split()[0]


def find_column(df, candidates, description):
    """Find a column using candidate names."""

    lower_map = {
        str(column).strip().lower(): column
        for column in df.columns
    }

    for candidate in candidates:

        if candidate in df.columns:
            return candidate

        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]

    raise ValueError(
        f"Could not identify {description} column.\n"
        f"Candidates: {candidates}\n"
        f"Available columns: {list(df.columns)}"
    )


def load_efs_features(efs_file):
    """
    Read selected EFS feature names.

    Supports:
      - EFS ranking files with a Feature column.
      - Reduced EFS datasets whose columns represent features.
    """

    if not efs_file.exists():
        raise FileNotFoundError(
            f"EFS file not found: {efs_file}"
        )

    header = pd.read_csv(efs_file, nrows=0)

    feature_column = next(
        (
            column
            for column in header.columns
            if str(column).strip().lower() == "feature"
        ),
        None,
    )

    if feature_column is not None:

        efs = pd.read_csv(efs_file)

        features = (
            efs[feature_column]
            .dropna()
            .astype(str)
            .str.strip()
            .tolist()
        )

        features = list(dict.fromkeys(features))

    else:

        metadata_columns = {
            "Sequence ID_#",
            "Sequence_ID",
            "Sequence_ID_#",
            "ID",
            "Class",
            "class",
            "Binary_Class",
            "binary_class",
            "Label",
            "label",
            "Target",
            "target",
        }

        features = [
            column
            for column in header.columns
            if column not in metadata_columns
        ]

    if not features:
        raise ValueError(
            f"No EFS features found in {efs_file}"
        )

    return features


def read_training_csv(dataset_file, feature_names):
    """Read training IDs, labels, and selected EFS features."""

    if not dataset_file.exists():
        raise FileNotFoundError(
            f"Training dataset not found: {dataset_file}"
        )

    header = pd.read_csv(dataset_file, nrows=0)

    id_column = find_column(
        header,
        [
            "Sequence ID_#",
            "Sequence_ID",
            "Sequence_ID_#",
            "ID",
        ],
        "sequence ID",
    )

    class_column = find_column(
        header,
        [
            "Binary_Class",
            "binary_class",
            "Class",
            "class",
            "Label",
            "label",
        ],
        "class label",
    )

    missing_features = [
        feature
        for feature in feature_names
        if feature not in header.columns
    ]

    if missing_features:
        raise ValueError(
            f"{dataset_file.name} is missing "
            f"{len(missing_features)} selected features.\n"
            f"Examples: {missing_features[:10]}"
        )

    df = pd.read_csv(
        dataset_file,
        usecols=[
            id_column,
            class_column,
        ] + feature_names,
    )

    df = df.rename(
        columns={
            id_column: "Sequence_ID",
            class_column: "Class",
        }
    )

    df["Sequence_ID"] = df["Sequence_ID"].map(normalize_id)

    df["Class"] = pd.to_numeric(
        df["Class"],
        errors="raise",
    ).astype(int)

    if df["Sequence_ID"].duplicated().any():
        raise ValueError(
            f"Duplicate sequence IDs in {dataset_file}"
        )

    return df


def load_groups(dataset, fold_file):
    """
    Load cluster IDs for grouped cross-validation.

    The cluster IDs ensure that sequences belonging to the same
    cluster are kept together in each CV split.
    """

    if not fold_file.exists():
        raise FileNotFoundError(
            f"Cluster/fold assignment file not found: {fold_file}"
        )

    folds = pd.read_csv(fold_file)

    id_column = find_column(
        folds,
        [
            "Sequence_ID",
            "Sequence ID_#",
            "Sequence_ID_#",
            "ID",
        ],
        "sequence ID in cluster assignment file",
    )

    cluster_column = find_column(
        folds,
        [
            "Cluster_ID",
            "Cluster",
            "cluster_id",
            "cluster",
        ],
        "cluster ID",
    )

    cluster_data = folds[
        [id_column, cluster_column]
    ].copy()

    cluster_data.columns = [
        "Sequence_ID",
        "Cluster_ID",
    ]

    cluster_data["Sequence_ID"] = (
        cluster_data["Sequence_ID"].map(normalize_id)
    )

    cluster_data["Cluster_ID"] = (
        cluster_data["Cluster_ID"].astype(str)
    )

    if cluster_data["Sequence_ID"].duplicated().any():
        raise ValueError(
            f"Duplicate sequence IDs in {fold_file}"
        )

    merged = dataset[
        ["Sequence_ID", "Class"]
    ].merge(
        cluster_data,
        on="Sequence_ID",
        how="left",
        validate="one_to_one",
    )

    if merged["Cluster_ID"].isna().any():
        missing_count = int(
            merged["Cluster_ID"].isna().sum()
        )

        raise ValueError(
            f"{missing_count} training sequences lack cluster IDs."
        )

    return merged["Cluster_ID"].to_numpy()


def make_pipeline():
    """
    Build the complete preprocessing and classification pipeline.

    Imputation and scaling are fitted separately inside each CV
    training fold and are retained in the saved final model.
    """

    return Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="mean"),
        ),
        (
            "scaler",
            StandardScaler(),
        ),
        (
            "classifier",
            SGDClassifier(
                penalty="elasticnet",
                learning_rate="adaptive",
                eta0=0.1,
                l1_ratio=0.15,
                class_weight="balanced",
                early_stopping=False,
                tol=1e-4,
                random_state=RANDOM_STATE,
            ),
        ),
    ])


def validate_cv_splits(X, y, groups, task_name):
    """Create grouped CV splits and check for cluster leakage."""

    if len(np.unique(groups)) < N_SPLITS:
        raise ValueError(
            f"{task_name}: fewer than {N_SPLITS} distinct clusters."
        )

    cv = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    splits = list(cv.split(X, y, groups))

    for fold_number, (train_idx, val_idx) in enumerate(
        splits,
        start=1,
    ):

        train_groups = set(groups[train_idx])
        val_groups = set(groups[val_idx])

        if train_groups & val_groups:
            raise ValueError(
                f"{task_name}: cluster leakage in fold {fold_number}."
            )

        train_classes = set(np.unique(y[train_idx]))
        all_classes = set(np.unique(y))

        if train_classes != all_classes:
            raise ValueError(
                f"{task_name}: training fold {fold_number} lacks "
                "one or more classes. Review the cluster assignments."
            )

    return splits


# TRAIN BINARY MODELS

def train_binary_models():
    """Train eight family-vs-Non-LPMO binary classifiers."""

    print("\n" + "=" * 80)
    print("TRAINING EIGHT BINARY SGD MODELS")
    print("=" * 80)

    for family in FAMILIES:

        print("\n" + "-" * 70)
        print(f"Binary model: {family} vs Non-LPMO")
        print("-" * 70)

        dataset_file = (
            BINARY_DATASET_DIR
            / f"EFS_{family}_vs_NonLPMO_training.csv"
        )

        efs_file = (
            BINARY_EFS_DIR
            / family
            / f"{family}_EFS_gt_0.5.csv"
        )

        fold_file = (
            FOLD_DIR
            / f"{family}_vs_NonLPMO_training_cluster_aware_5fold.csv"
        )

        features = load_efs_features(efs_file)

        expected_count = EXPECTED_BINARY_EFS_COUNTS[family]

        if len(features) != expected_count:
            raise ValueError(
                f"{family}: expected {expected_count} EFS features, "
                f"but found {len(features)}. Check the EFS file."
            )

        dataset = read_training_csv(
            dataset_file,
            features,
        )

        observed_classes = set(dataset["Class"].unique())

        if observed_classes != {0, 1}:
            raise ValueError(
                f"{family}: expected binary class labels {{0, 1}}, "
                f"but found {observed_classes}."
            )

        groups = load_groups(
            dataset,
            fold_file,
        )

        X = dataset[features]
        y = dataset["Class"].to_numpy()

        splits = validate_cv_splits(
            X,
            y,
            groups,
            f"Binary_{family}",
        )

        search = GridSearchCV(
            estimator=make_pipeline(),
            param_grid={
                "classifier__loss": LOSS_FUNCTIONS,
                "classifier__alpha": ALPHAS,
                "classifier__max_iter": MAX_ITERS,
            },
            scoring="f1",
            cv=splits,
            n_jobs=-1,
            refit=True,
            verbose=1,
            return_train_score=False,
            error_score="raise",
        )

        print(f"Training sequences: {len(dataset)}")
        print(f"Selected EFS features: {len(features)}")
        print("Hyperparameter tuning started...")

        search.fit(X, y)

        model = search.best_estimator_

        model_name = f"binary_{family}_vs_NonLPMO"

        model_file = OUTPUT_DIR / f"{model_name}.joblib"

        joblib.dump(
            model,
            model_file,
        )

        metadata = {
            "task": "binary family-vs-Non-LPMO",
            "family": family,
            "n_training_sequences": int(len(dataset)),
            "n_features": len(features),
            "features": features,
            "best_params": search.best_params_,
            "best_cv_f1": float(search.best_score_),
            "scoring": "f1",
            "class_mapping": {
                "0": "Non-LPMO",
                "1": family,
            },
            "model_file": str(model_file),
        }

        with open(
            OUTPUT_DIR / f"{model_name}_metadata.json",
            "w",
        ) as handle:
            json.dump(
                metadata,
                handle,
                indent=2,
            )

        print(f"\nBest CV F1-score: {search.best_score_:.5f}")
        print(f"Best parameters: {search.best_params_}")
        print(f"Saved model: {model_file}")


# TRAIN MULTICLASS MODELS

def train_multiclass_models():
    """
    Train three nine-class SGD models.

    Each model uses one fixed loss function.
    Alpha and max_iter are selected using grouped CV.
    """

    print("\n" + "=" * 80)
    print("TRAINING THREE MULTICLASS SGD MODELS")
    print("=" * 80)

    features = load_efs_features(
        MULTICLASS_EFS
    )

    if len(features) != EXPECTED_MULTICLASS_EFS_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_MULTICLASS_EFS_COUNT} multiclass "
            f"EFS features, but found {len(features)}."
        )

    dataset = read_training_csv(
        MULTICLASS_DATASET,
        features,
    )

    observed_classes = set(dataset["Class"].unique())

    if observed_classes != set(CLASS_LABELS):
        raise ValueError(
            "Multiclass label encoding does not match the expected "
            f"mapping {CLASS_NAMES}.\n"
            f"Observed labels: {sorted(observed_classes)}"
        )

    fold_file = (
        FOLD_DIR
        / "multiclass_training_cluster_aware_5fold.csv"
    )

    groups = load_groups(
        dataset,
        fold_file,
    )

    X = dataset[features]
    y = dataset["Class"].to_numpy()

    splits = validate_cv_splits(
        X,
        y,
        groups,
        "Multiclass",
    )

    print(f"Training sequences: {len(dataset)}")
    print(f"Selected EFS features: {len(features)}")
    print("Classes:", CLASS_NAMES)

    for loss in LOSS_FUNCTIONS:

        print("\n" + "-" * 70)
        print(f"Training multiclass SGD: loss={loss}")
        print("-" * 70)

        search = GridSearchCV(
            estimator=make_pipeline(),
            param_grid={
                "classifier__loss": [loss],
                "classifier__alpha": ALPHAS,
                "classifier__max_iter": MAX_ITERS,
            },
            scoring="f1_weighted",
            cv=splits,
            n_jobs=-1,
            refit=True,
            verbose=1,
            return_train_score=False,
            error_score="raise",
        )

        search.fit(X, y)

        model = search.best_estimator_

        model_name = f"multiclass_SGD_{loss}"

        model_file = OUTPUT_DIR / f"{model_name}.joblib"

        joblib.dump(
            model,
            model_file,
        )

        metadata = {
            "task": "nine-class multiclass",
            "loss": loss,
            "class_mapping": {
                str(key): value
                for key, value in CLASS_NAMES.items()
            },
            "n_training_sequences": int(len(dataset)),
            "features": features,
            "n_features": len(features),
            "best_params": search.best_params_,
            "best_cv_weighted_f1": float(search.best_score_),
            "scoring": "f1_weighted",
            "model_file": str(model_file),
        }

        with open(
            OUTPUT_DIR / f"{model_name}_metadata.json",
            "w",
        ) as handle:
            json.dump(
                metadata,
                handle,
                indent=2,
            )

        print(f"\nLoss function: {loss}")
        print(
            f"Best CV weighted F1-score: "
            f"{search.best_score_:.5f}"
        )
        print(f"Best parameters: {search.best_params_}")
        print(f"Saved model: {model_file}")


#  MAIN

def main():

    print("=" * 80)
    print("PredLPMO SGD MODEL TRAINING")
    print("=" * 80)

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    # Train eight binary models.
    train_binary_models()

    # Train three multiclass models.
    train_multiclass_models()

    print("\n" + "=" * 80)
    print("TRAINING COMPLETED")
    print("=" * 80)

    print("\nAll trained models and metadata are saved in:")
    print(OUTPUT_DIR)

    print("\nMulticlass models:")
    print("  multiclass_SGD_log_loss.joblib")
    print("  multiclass_SGD_hinge.joblib")
    print("  multiclass_SGD_modified_huber.joblib")

    print("\nBinary models:")
    for family in FAMILIES:
        print(f"  binary_{family}_vs_NonLPMO.joblib")

    print(
        "\nNext step: use evaluate_predlpmo_independent.py "
        "to evaluate a separate independent dataset."
    )


if __name__ == "__main__":
    main()
