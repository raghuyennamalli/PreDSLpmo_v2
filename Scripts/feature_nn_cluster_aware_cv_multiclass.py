#!/usr/bin/env python3

# FEATURE-BASED NEURAL NETWORK — MULTICLASS

#
# Classes:
#   0 = AA9
#   1 = AA10
#   2 = AA11
#   3 = AA13
#   4 = AA14
#   5 = AA15
#   6 = AA16
#   7 = AA17
#   8 = Non-LPMO

#
# CPU:
#   TensorFlow intra-op threads = 50
#   TensorFlow inter-op threads = 50


import os

os.environ["OMP_NUM_THREADS"] = "50"
os.environ["TF_NUM_INTRAOP_THREADS"] = "50"
os.environ["TF_NUM_INTEROP_THREADS"] = "50"


import gc
import json
import random
import time
import warnings

import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow.keras.layers import (
    Input,
    Dense,
    Dropout,
    BatchNormalization
)

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau
)

from tensorflow.keras.optimizers import Adam

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_class_weight

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    average_precision_score
)

warnings.filterwarnings("ignore")



try:

    tf.config.threading.set_intra_op_parallelism_threads(50)

    tf.config.threading.set_inter_op_parallelism_threads(50)

except RuntimeError as e:

    print(
        "WARNING: TensorFlow threading configuration could not be changed:"
    )

    print(e)


print(
    "TensorFlow intra-op threads:",
    tf.config.threading.get_intra_op_parallelism_threads()
)

print(
    "TensorFlow inter-op threads:",
    tf.config.threading.get_inter_op_parallelism_threads()
)


BASE_PATH = (
    "/media/ragothaman/yennamalli/Sweety/LPMO_NEW/"
    "New_Version/Cluster_Aware_Spliting_Changed"
)

TRAINING_VALIDATION_PATH = os.path.join(
    BASE_PATH,
    "Training_Validation_Final"
)

FEATURE_DIR = os.path.join(
    TRAINING_VALIDATION_PATH,
    "Feature_Extraction"
)


MULTICLASS_DATASET = os.path.join(
    FEATURE_DIR,
    "combined_dataset",
    "multiclass_training",
    "PredLPMO_multiclass_training_clean.csv"
)



EFS_FILE = os.path.join(
    FEATURE_DIR,
    "EFS",
    "multiclass_results",
    "multiclass_EFS_gt_0.5.csv"
)



FOLD_FILE = os.path.join(
    FEATURE_DIR,
    "Cluster_Aware_CV",
    "fold_assignments",
    "multiclass_training_cluster_aware_5fold.csv"
)



OUTPUT_DIR = os.path.join(
    FEATURE_DIR,
    "Cluster_Aware_CV",
    "Feature_NN_FINAL"
)



RANDOM_STATE = 42

N_OUTER_FOLDS = 5

N_INNER_FOLDS = 5

N_CLASSES = 9

EXPECTED_SEQUENCE_COUNT = 40410

EXPECTED_CLUSTER_COUNT = 5325

EXPECTED_EFS_FEATURE_COUNT = 12



LEARNING_RATE = 0.0001

MAX_EPOCHS = 200

BATCH_SIZE = 128


EARLY_STOP_PATIENCE = 15

EARLY_STOP_MIN_DELTA = 0.001

REDUCE_LR_FACTOR = 0.2

REDUCE_LR_PATIENCE = 7

MIN_LR = 1e-6


CLASS_NAMES = {
    0: "AA9",
    1: "AA10",
    2: "AA11",
    3: "AA13",
    4: "AA14",
    5: "AA15",
    6: "AA16",
    7: "AA17",
    8: "Non-LPMO"
}


def set_seed(seed):

    os.environ["PYTHONHASHSEED"] = str(seed)

    random.seed(seed)

    np.random.seed(seed)

    tf.keras.utils.set_random_seed(seed)

    try:

        tf.config.experimental.enable_op_determinism()

    except Exception:

        pass



def normalize_sequence_id(value):



    return (
        str(value)
        .strip()
        .lstrip(">")
        .split()[0]
    )


def find_column(
    dataframe,
    candidates,
    description
):


    # Exact match
    for candidate in candidates:

        if candidate in dataframe.columns:

            return candidate

    # Case-insensitive match
    lower_map = {
        str(column).strip().lower(): column
        for column in dataframe.columns
    }

    for candidate in candidates:

        key = candidate.lower()

        if key in lower_map:

            return lower_map[key]

    raise ValueError(
        f"Could not identify the {description} column.\n"
        f"Available columns include:\n"
        f"{list(dataframe.columns[:30])}"
    )



def load_efs_features():

    print()

    print(
        "Loading multiclass EFS feature list:"
    )

    print(EFS_FILE)

    if not os.path.exists(EFS_FILE):

        raise FileNotFoundError(
            f"EFS file not found:\n{EFS_FILE}"
        )

    efs = pd.read_csv(
        EFS_FILE
    )


    if "Feature" not in efs.columns:

        raise ValueError(
            "The EFS file does not contain a 'Feature' column.\n"
            f"Columns found:\n{list(efs.columns)}"
        )

    features = (
        efs["Feature"]
        .dropna()
        .astype(str)
        .tolist()
    )

    # Remove accidental duplicates while preserving order
    features = list(
        dict.fromkeys(features)
    )

    print(
        f"EFS features found: {len(features)}"
    )

    if len(features) != EXPECTED_EFS_FEATURE_COUNT:

        raise ValueError(
            f"Expected exactly "
            f"{EXPECTED_EFS_FEATURE_COUNT} "
            f"features from multiclass EFS > 0.5, "
            f"but found {len(features)}."
        )

    print()

    print(
        "Features used:"
    )

    for i, feature in enumerate(
        features,
        start=1
    ):

        print(
            f"{i:2d}. {feature}"
        )

    return features


def load_dataset(features):

    print()

    print(
        "Loading multiclass feature dataset:"
    )

    print(MULTICLASS_DATASET)

    if not os.path.exists(
        MULTICLASS_DATASET
    ):

        raise FileNotFoundError(
            f"Multiclass dataset not found:\n"
            f"{MULTICLASS_DATASET}"
        )

    df = pd.read_csv(
        MULTICLASS_DATASET
    )

    print()

    print(
        f"Dataset rows    : {len(df):,}"
    )

    print(
        f"Dataset columns : {len(df.columns):,}"
    )


    sequence_id_column = find_column(
        df,
        [
            "Sequence ID_#",
            "Sequence_ID",
            "Sequence_ID_#",
            "ID"
        ],
        "sequence ID"
    )


    class_column = find_column(
        df,
        [
            "Class",
            "class",
            "Label",
            "label"
        ],
        "class"
    )

    print()

    print(
        f"Sequence ID column: {sequence_id_column}"
    )

    print(
        f"Class column      : {class_column}"
    )


    sequence_ids = (
        df[sequence_id_column]
        .astype(str)
        .map(normalize_sequence_id)
        .to_numpy()
    )


    duplicate_mask = pd.Series(
        sequence_ids
    ).duplicated(
        keep=False
    )

    duplicate_count = int(
        duplicate_mask.sum()
    )

    if duplicate_count > 0:

        duplicate_examples = (
            pd.Series(sequence_ids)[
                duplicate_mask
            ]
            .head(10)
            .tolist()
        )

        raise ValueError(
            "Duplicate sequence IDs found in "
            "multiclass feature dataset.\n"
            f"Number of duplicate rows: "
            f"{duplicate_count}\n"
            f"Examples: {duplicate_examples}"
        )


    y = (
        pd.to_numeric(
            df[class_column],
            errors="raise"
        )
        .astype(int)
        .to_numpy()
    )


    observed_classes = sorted(
        np.unique(y).tolist()
    )

    expected_classes = list(
        range(N_CLASSES)
    )

    if observed_classes != expected_classes:

        raise ValueError(
            "Unexpected multiclass labels.\n"
            f"Expected: {expected_classes}\n"
            f"Found   : {observed_classes}"
        )

    print()

    print(
        "Class distribution:"
    )

    class_counts = (
        pd.Series(y)
        .value_counts()
        .sort_index()
    )

    for class_id, count in class_counts.items():

        print(
            f"  {class_id} "
            f"({CLASS_NAMES[class_id]}): "
            f"{count:,}"
        )

    missing_features = [
        feature
        for feature in features
        if feature not in df.columns
    ]

    if missing_features:

        raise ValueError(
            "The following EFS features are missing "
            "from the multiclass dataset:\n"
            + "\n".join(
                missing_features
            )
        )


    X = (
        df[features]
        .apply(
            pd.to_numeric,
            errors="raise"
        )
        .astype(float)
        .to_numpy()
    )

    if np.isnan(X).any():

        raise ValueError(
            "NaN values found in the selected feature matrix."
        )

    if np.isinf(X).any():

        raise ValueError(
            "Infinite values found in the selected feature matrix."
        )


    if len(df) != EXPECTED_SEQUENCE_COUNT:

        print()

        print(
            "WARNING:"
        )

        print(
            f"Expected {EXPECTED_SEQUENCE_COUNT:,} "
            f"sequences but found {len(df):,}."
        )

    return (
        X,
        y,
        sequence_ids
    )



def load_fold_assignments():

    print()

    print(
        "Loading existing cluster-aware fold assignments:"
    )

    print(FOLD_FILE)

    if not os.path.exists(
        FOLD_FILE
    ):

        raise FileNotFoundError(
            f"Fold assignment file not found:\n"
            f"{FOLD_FILE}"
        )

    folds_df = pd.read_csv(
        FOLD_FILE
    )

    print()

    print(
        f"Fold assignment rows: "
        f"{len(folds_df):,}"
    )


    id_column = find_column(
        folds_df,
        [
            "Sequence ID_#",
            "Sequence_ID",
            "Sequence_ID_#",
            "ID"
        ],
        "sequence ID in fold file"
    )

    class_column = find_column(
        folds_df,
        [
            "Class",
            "class"
        ],
        "class in fold file"
    )

    fold_column = find_column(
        folds_df,
        [
            "Fold",
            "fold"
        ],
        "fold"
    )

    cluster_column = find_column(
        folds_df,
        [
            "Cluster_ID",
            "Cluster",
            "cluster_id",
            "cluster"
        ],
        "cluster ID"
    )


    folds = pd.DataFrame({

        "Sequence_ID":
            folds_df[id_column]
            .astype(str)
            .map(normalize_sequence_id),

        "Fold":
            pd.to_numeric(
                folds_df[fold_column],
                errors="raise"
            ).astype(int),

        "Cluster_ID":
            folds_df[cluster_column]
            .astype(str),

        "Fold_Class":
            pd.to_numeric(
                folds_df[class_column],
                errors="raise"
            ).astype(int)
    })


    duplicate_ids = (
        folds["Sequence_ID"]
        .duplicated()
        .sum()
    )

    if duplicate_ids > 0:

        raise ValueError(
            f"Fold assignment file contains "
            f"{duplicate_ids} duplicate sequence IDs."
        )


    observed_folds = sorted(
        folds["Fold"]
        .unique()
        .tolist()
    )

    expected_folds = list(
        range(
            1,
            N_OUTER_FOLDS + 1
        )
    )

    if observed_folds != expected_folds:

        raise ValueError(
            "Unexpected outer fold labels.\n"
            f"Expected: {expected_folds}\n"
            f"Found   : {observed_folds}"
        )


    n_clusters = (
        folds["Cluster_ID"]
        .nunique()
    )

    print(
        f"Unique clusters: {n_clusters:,}"
    )

    if n_clusters != EXPECTED_CLUSTER_COUNT:

        print()

        print(
            "WARNING:"
        )

        print(
            f"Expected {EXPECTED_CLUSTER_COUNT:,} "
            f"clusters but found {n_clusters:,}."
        )


    cluster_fold_counts = (
        folds
        .groupby(
            "Cluster_ID"
        )["Fold"]
        .nunique()
    )

    split_clusters = (
        cluster_fold_counts[
            cluster_fold_counts > 1
        ]
    )

    if len(split_clusters) > 0:

        raise ValueError(
            "OUTER CLUSTER INTEGRITY FAILURE.\n"
            f"{len(split_clusters)} clusters "
            "occur in multiple folds."
        )

    print(
        "Outer cluster integrity: PASS"
    )

    return folds



def prepare_data(
    X,
    y,
    sequence_ids,
    folds_df
):


    data_df = pd.DataFrame({

        "Sequence_ID":
            sequence_ids,

        "Class":
            y,

        "Row_Index":
            np.arange(
                len(y)
            )
    })


    merged = data_df.merge(

        folds_df[
            [
                "Sequence_ID",
                "Fold",
                "Cluster_ID",
                "Fold_Class"
            ]
        ],

        on="Sequence_ID",

        how="left",

        validate="one_to_one"
    )


    missing_assignments = (
        merged["Fold"].isna()
    )

    if missing_assignments.any():

        missing_ids = (
            merged.loc[
                missing_assignments,
                "Sequence_ID"
            ]
            .head(10)
            .tolist()
        )

        raise ValueError(
            f"{missing_assignments.sum():,} "
            "sequences have no cluster-aware "
            "fold assignment.\n"
            f"Examples: {missing_ids}"
        )


    class_mismatch = (
        merged["Class"]
        !=
        merged["Fold_Class"]
    )

    if class_mismatch.any():

        mismatch_df = merged.loc[
            class_mismatch,
            [
                "Sequence_ID",
                "Class",
                "Fold_Class"
            ]
        ]

        raise ValueError(
            "CLASS LABEL MISMATCH between "
            "feature dataset and fold assignment file.\n"
            f"Number of mismatches: "
            f"{len(mismatch_df)}\n"
            f"Examples:\n"
            f"{mismatch_df.head(10)}"
        )

    print(
        "Dataset/fold class consistency: PASS"
    )


    final_folds = (
        merged["Fold"]
        .astype(int)
        .to_numpy()
    )

    final_clusters = (
        merged["Cluster_ID"]
        .astype(str)
        .to_numpy()
    )

    return (
        final_folds,
        final_clusters
    )


def create_feature_nn(
    input_dimension
):

    model = tf.keras.Sequential([

        Input(
            shape=(input_dimension,)
        ),

        # Hidden layer 1


        Dense(
            128,
            activation="relu"
        ),

        Dropout(
            0.5
        ),

        BatchNormalization(),

        # Hidden layer 2

        Dense(
            64,
            activation="relu"
        ),

        Dropout(
            0.3
        ),

        # Hidden layer 3

        Dense(
            32,
            activation="relu"
        ),

        BatchNormalization(),

        # Output layer

        Dense(
            N_CLASSES,
            activation="softmax"
        )
    ])

    model.compile(

        optimizer=Adam(
            learning_rate=LEARNING_RATE
        ),

        loss=(
            "sparse_categorical_crossentropy"
        ),

        metrics=[
            "accuracy"
        ]
    )

    return model


def create_callbacks():

    early_stopping = EarlyStopping(

        monitor="val_loss",

        patience=EARLY_STOP_PATIENCE,

        min_delta=EARLY_STOP_MIN_DELTA,

        restore_best_weights=True,

        verbose=0
    )

    reduce_lr = ReduceLROnPlateau(

        monitor="val_loss",

        factor=REDUCE_LR_FACTOR,

        patience=REDUCE_LR_PATIENCE,

        min_lr=MIN_LR,

        verbose=0
    )

    return [
        early_stopping,
        reduce_lr
    ]


# CREATE INNER CLUSTER-AWARE VALIDATION SPLIT

def create_inner_validation_split(

    X_outer_train,
    y_outer_train,
    clusters_outer_train,
    seed
):

    """
    Generate a cluster-aware internal validation split.

    The first split of a 5-fold StratifiedGroupKFold is used:

        ~80% inner training
        ~20% inner validation

    Clusters are never shared between these two sets.
    """

    splitter = StratifiedGroupKFold(

        n_splits=N_INNER_FOLDS,

        shuffle=True,

        random_state=seed
    )

    inner_train_idx, inner_validation_idx = next(

        splitter.split(

            X_outer_train,

            y_outer_train,

            groups=clusters_outer_train
        )
    )

    return (
        inner_train_idx,
        inner_validation_idx
    )


# VERIFY INNER CLUSTER INTEGRITY

def verify_inner_cluster_integrity(

    clusters,

    train_indices,

    validation_indices,

    fold_number
):

    train_clusters = set(
        clusters[
            train_indices
        ]
    )

    validation_clusters = set(
        clusters[
            validation_indices
        ]
    )

    overlap = (
        train_clusters
        &
        validation_clusters
    )

    if overlap:

        raise ValueError(
            f"Inner cluster leakage detected "
            f"in outer fold {fold_number}.\n"
            f"Overlapping clusters: "
            f"{len(overlap)}"
        )



def calculate_class_weights(
    y_train
):

    classes = np.unique(
        y_train
    )

    weights = compute_class_weight(

        class_weight="balanced",

        classes=classes,

        y=y_train
    )

    class_weights = {

        int(class_id):
            float(weight)

        for class_id, weight
        in zip(
            classes,
            weights
        )
    }

    return class_weights


# CALCULATE MULTICLASS METRICS

def calculate_multiclass_metrics(

    y_true,

    y_pred,

    y_probability
):

    metrics = {}

    metrics["Accuracy"] = (
        accuracy_score(
            y_true,
            y_pred
        )
    )


    metrics["Balanced_Accuracy"] = (
        balanced_accuracy_score(
            y_true,
            y_pred
        )
    )


    metrics["Macro_Precision"] = (
        precision_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        )
    )

    metrics["Macro_Recall"] = (
        recall_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        )
    )

    metrics["Macro_F1"] = (
        f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        )
    )
    metrics["Weighted_F1"] = (
        f1_score(
            y_true,
            y_pred,
            average="weighted",
            zero_division=0
        )
    )

    y_true_one_hot = np.zeros(
        (
            len(y_true),
            N_CLASSES
        )
    )

    y_true_one_hot[
        np.arange(len(y_true)),
        y_true
    ] = 1

    metrics["ROC_AUC_OVR_Macro"] = (
        roc_auc_score(
            y_true_one_hot,
            y_probability,
            average="macro",
            multi_class="ovr"
        )
    )


    metrics["Average_Precision_Macro"] = (
        average_precision_score(
            y_true_one_hot,
            y_probability,
            average="macro"
        )
    )

    return metrics



def main():

    start_time = time.time()


    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )


    set_seed(
        RANDOM_STATE
    )

    print()

    print(
        "=" * 80
    )

    print(
        "CLUSTER-AWARE FEATURE-NN MULTICLASS CV"
    )

    print(
        "=" * 80
    )

    print()

    print(
        "Output:"
    )

    print(
        OUTPUT_DIR
    )


    features = load_efs_features()


    (
        X,
        y,
        sequence_ids
    ) = load_dataset(
        features
    )


    folds_df = load_fold_assignments()


    (
        outer_folds,
        clusters
    ) = prepare_data(

        X,

        y,

        sequence_ids,

        folds_df
    )


    if len(X) != EXPECTED_SEQUENCE_COUNT:

        print()

        print(
            "WARNING: dataset size differs "
            "from expected value."
        )

    unique_clusters = np.unique(
        clusters
    )

    print()

    print(
        f"Total sequences : {len(y):,}"
    )

    print(
        f"Total clusters  : {len(unique_clusters):,}"
    )

    print(
        f"Number of features: {X.shape[1]}"
    )

    print(
        f"Number of classes : {N_CLASSES}"
    )

    print()

    print(
        "Outer fold distribution:"
    )

    for fold in range(
        1,
        N_OUTER_FOLDS + 1
    ):

        test_mask = (
            outer_folds == fold
        )

        train_mask = (
            outer_folds != fold
        )

        print(
            f"  Fold {fold}: "
            f"train={train_mask.sum():,}, "
            f"test={test_mask.sum():,}, "
            f"test_clusters="
            f"{len(np.unique(clusters[test_mask])):,}"
        )


    all_fold_metrics = []

    all_oof_predictions = []


    for fold in range(
        1,
        N_OUTER_FOLDS + 1
    ):

        fold_start = time.time()

        print()

        print(
            "-" * 80
        )

        print(
            f"OUTER FOLD {fold}/{N_OUTER_FOLDS}"
        )

        print(
            "-" * 80
        )

        set_seed(
            RANDOM_STATE + fold
        )


        outer_train_mask = (
            outer_folds != fold
        )

        outer_test_mask = (
            outer_folds == fold
        )

        outer_train_indices = np.where(
            outer_train_mask
        )[0]

        outer_test_indices = np.where(
            outer_test_mask
        )[0]


        X_outer_train = X[
            outer_train_indices
        ]

        y_outer_train = y[
            outer_train_indices
        ]

        clusters_outer_train = clusters[
            outer_train_indices
        ]

        X_outer_test = X[
            outer_test_indices
        ]

        y_outer_test = y[
            outer_test_indices
        ]

        sequence_ids_outer_test = (
            sequence_ids[
                outer_test_indices
            ]
        )


        outer_train_clusters = set(
            clusters_outer_train
        )

        outer_test_clusters = set(
            clusters[
                outer_test_indices
            ]
        )

        outer_overlap = (
            outer_train_clusters
            &
            outer_test_clusters
        )

        if outer_overlap:

            raise ValueError(
                f"Outer cluster leakage in fold {fold}: "
                f"{len(outer_overlap)} overlapping clusters."
            )


        (
            inner_train_indices,
            inner_validation_indices
        ) = create_inner_validation_split(

            X_outer_train,

            y_outer_train,

            clusters_outer_train,

            seed=(
                RANDOM_STATE + fold
            )
        )


        verify_inner_cluster_integrity(

            clusters_outer_train,

            inner_train_indices,

            inner_validation_indices,

            fold
        )


        X_inner_train = (
            X_outer_train[
                inner_train_indices
            ]
        )

        y_inner_train = (
            y_outer_train[
                inner_train_indices
            ]
        )

        X_inner_validation = (
            X_outer_train[
                inner_validation_indices
            ]
        )

        y_inner_validation = (
            y_outer_train[
                inner_validation_indices
            ]
        )

        clusters_inner_train = (
            clusters_outer_train[
                inner_train_indices
            ]
        )

        clusters_inner_validation = (
            clusters_outer_train[
                inner_validation_indices
            ]
        )


        scaler = StandardScaler()

        X_inner_train_scaled = (
            scaler.fit_transform(
                X_inner_train
            )
        )

        X_inner_validation_scaled = (
            scaler.transform(
                X_inner_validation
            )
        )

        X_outer_test_scaled = (
            scaler.transform(
                X_outer_test
            )
        )


        class_weights = (
            calculate_class_weights(
                y_inner_train
            )
        )


        model = create_feature_nn(
            input_dimension=X.shape[1]
        )


        callbacks = create_callbacks()


        history = model.fit(

            X_inner_train_scaled,

            y_inner_train,

            validation_data=(

                X_inner_validation_scaled,

                y_inner_validation
            ),

            epochs=MAX_EPOCHS,

            batch_size=BATCH_SIZE,

            class_weight=class_weights,

            callbacks=callbacks,

            verbose=0
        )


        val_loss_history = (
            history.history[
                "val_loss"
            ]
        )

        best_epoch = (
            int(
                np.argmin(
                    val_loss_history
                )
            )
            + 1
        )

        total_epochs = (
            len(
                history.history[
                    "loss"
                ]
            )
        )

        best_val_loss = float(
            np.min(
                val_loss_history
            )
        )


        y_probability = (
            model.predict(

                X_outer_test_scaled,

                batch_size=BATCH_SIZE,

                verbose=0
            )
        )


        if y_probability.shape != (
            len(y_outer_test),
            N_CLASSES
        ):

            raise ValueError(
                f"Unexpected probability matrix "
                f"shape in fold {fold}: "
                f"{y_probability.shape}"
            )


        y_pred = np.argmax(
            y_probability,
            axis=1
        )


        metrics = (
            calculate_multiclass_metrics(

                y_outer_test,

                y_pred,

                y_probability
            )
        )


        metrics["Dataset"] = (
            "multiclass"
        )

        metrics["Fold"] = fold

        metrics["Train_N"] = (
            len(
                outer_train_indices
            )
        )

        metrics["Test_N"] = (
            len(
                outer_test_indices
            )
        )

        metrics["Train_Clusters"] = (
            len(
                outer_train_clusters
            )
        )

        metrics["Test_Clusters"] = (
            len(
                outer_test_clusters
            )
        )

        metrics["Inner_Train_N"] = (
            len(
                inner_train_indices
            )
        )

        metrics["Inner_Validation_N"] = (
            len(
                inner_validation_indices
            )
        )

        metrics["Inner_Train_Clusters"] = (
            len(
                np.unique(
                    clusters_inner_train
                )
            )
        )

        metrics["Inner_Validation_Clusters"] = (
            len(
                np.unique(
                    clusters_inner_validation
                )
            )
        )

        metrics["Best_Epoch"] = (
            best_epoch
        )

        metrics["Total_Epochs_Run"] = (
            total_epochs
        )

        metrics["Best_Val_Loss"] = (
            best_val_loss
        )

        metrics["Runtime_seconds"] = (
            time.time()
            - fold_start
        )

        all_fold_metrics.append(
            metrics
        )


        fold_predictions = pd.DataFrame({

            "Sequence_ID":
                sequence_ids_outer_test,

            "Fold":
                fold,

            "True_Class":
                y_outer_test,

            "Predicted_Class":
                y_pred
        })


        for class_id in range(
            N_CLASSES
        ):

            fold_predictions[
                f"Probability_Class_{class_id}"
            ] = (
                y_probability[
                    :,
                    class_id
                ]
            )

        all_oof_predictions.append(
            fold_predictions
        )


        fold_dir = os.path.join(

            OUTPUT_DIR,

            f"outer_fold_{fold}"
        )

        os.makedirs(
            fold_dir,
            exist_ok=True
        )

        fold_predictions.to_csv(

            os.path.join(

                fold_dir,

                "predictions.csv"
            ),

            index=False
        )


        cm = confusion_matrix(

            y_outer_test,

            y_pred,

            labels=list(
                range(
                    N_CLASSES
                )
            )
        )

        cm_df = pd.DataFrame(

            cm,

            index=[
                f"True_{CLASS_NAMES[i]}"
                for i in range(
                    N_CLASSES
                )
            ],

            columns=[
                f"Pred_{CLASS_NAMES[i]}"
                for i in range(
                    N_CLASSES
                )
            ]
        )

        cm_df.to_csv(

            os.path.join(

                fold_dir,

                "confusion_matrix.csv"
            )
        )


        report = classification_report(

            y_outer_test,

            y_pred,

            labels=list(
                range(
                    N_CLASSES
                )
            ),

            target_names=[
                CLASS_NAMES[i]
                for i in range(
                    N_CLASSES
                )
            ],

            output_dict=True,

            zero_division=0
        )

        report_df = (
            pd.DataFrame(
                report
            )
            .T
        )

        report_df.to_csv(

            os.path.join(

                fold_dir,

                "classification_report.csv"
            )
        )


        history_df = (
            pd.DataFrame(
                history.history
            )
        )

        history_df.to_csv(

            os.path.join(

                fold_dir,

                "training_history.csv"
            ),

            index=False
        )


        with open(

            os.path.join(

                fold_dir,

                "class_weights.json"
            ),

            "w"
        ) as handle:

            json.dump(

                class_weights,

                handle,

                indent=4
            )


        fold_metadata = {

            "outer_fold":
                fold,

            "outer_train_sequences":
                len(
                    outer_train_indices
                ),

            "outer_test_sequences":
                len(
                    outer_test_indices
                ),

            "outer_train_clusters":
                len(
                    outer_train_clusters
                ),

            "outer_test_clusters":
                len(
                    outer_test_clusters
                ),

            "inner_train_sequences":
                len(
                    inner_train_indices
                ),

            "inner_validation_sequences":
                len(
                    inner_validation_indices
                ),

            "inner_train_clusters":
                len(
                    np.unique(
                        clusters_inner_train
                    )
                ),

            "inner_validation_clusters":
                len(
                    np.unique(
                        clusters_inner_validation
                    )
                ),

            "best_epoch":
                best_epoch,

            "total_epochs_run":
                total_epochs,

            "best_validation_loss":
                best_val_loss,

            "batch_size":
                BATCH_SIZE,

            "max_epochs":
                MAX_EPOCHS,

            "learning_rate":
                LEARNING_RATE,

            "early_stopping_patience":
                EARLY_STOP_PATIENCE,

            "early_stopping_min_delta":
                EARLY_STOP_MIN_DELTA,

            "reduce_lr_factor":
                REDUCE_LR_FACTOR,

            "reduce_lr_patience":
                REDUCE_LR_PATIENCE,

            "minimum_learning_rate":
                MIN_LR,

            "n_features":
                len(features),

            "features":
                features,

            "architecture": [
                "Dense(128, activation='relu')",
                "Dropout(0.5)",
                "BatchNormalization",
                "Dense(64, activation='relu')",
                "Dropout(0.3)",
                "Dense(32, activation='relu')",
                "BatchNormalization",
                "Dense(9, activation='softmax')"
            ]
        }

        with open(

            os.path.join(

                fold_dir,

                "fold_metadata.json"
            ),

            "w"
        ) as handle:

            json.dump(

                fold_metadata,

                handle,

                indent=4
            )


        print()

        print(
            f"Fold {fold} completed."
        )

        print(
            f"  Train sequences       : "
            f"{len(outer_train_indices):,}"
        )

        print(
            f"  Test sequences        : "
            f"{len(outer_test_indices):,}"
        )

        print(
            f"  Train clusters        : "
            f"{len(outer_train_clusters):,}"
        )

        print(
            f"  Test clusters         : "
            f"{len(outer_test_clusters):,}"
        )

        print(
            f"  Inner train           : "
            f"{len(inner_train_indices):,}"
        )

        print(
            f"  Inner validation      : "
            f"{len(inner_validation_indices):,}"
        )

        print(
            f"  Best epoch            : "
            f"{best_epoch}"
        )

        print(
            f"  Accuracy              : "
            f"{metrics['Accuracy']:.6f}"
        )

        print(
            f"  Balanced Accuracy     : "
            f"{metrics['Balanced_Accuracy']:.6f}"
        )

        print(
            f"  Macro F1              : "
            f"{metrics['Macro_F1']:.6f}"
        )

        print(
            f"  Weighted F1           : "
            f"{metrics['Weighted_F1']:.6f}"
        )

        print(
            f"  ROC-AUC OVR Macro     : "
            f"{metrics['ROC_AUC_OVR_Macro']:.6f}"
        )

        print(
            f"  Runtime               : "
            f"{metrics['Runtime_seconds']:.2f} s"
        )

        # Clear TensorFlow model

        del model

        tf.keras.backend.clear_session()

        gc.collect()

    # OUTER FOLD RESULTS

    fold_results = pd.DataFrame(
        all_fold_metrics
    )

    fold_results_columns = [

        "Accuracy",

        "Balanced_Accuracy",

        "Macro_Precision",

        "Macro_Recall",

        "Macro_F1",

        "Weighted_F1",

        "ROC_AUC_OVR_Macro",

        "Average_Precision_Macro",

        "Dataset",

        "Fold",

        "Train_N",

        "Test_N",

        "Train_Clusters",

        "Test_Clusters",

        "Inner_Train_N",

        "Inner_Validation_N",

        "Inner_Train_Clusters",

        "Inner_Validation_Clusters",

        "Best_Epoch",

        "Total_Epochs_Run",

        "Best_Val_Loss",

        "Runtime_seconds"
    ]

    fold_results = (
        fold_results[
            [
                column
                for column
                in fold_results_columns
                if column
                in fold_results.columns
            ]
        ]
    )

    fold_results.to_csv(

        os.path.join(

            OUTPUT_DIR,

            "outer_fold_results.csv"
        ),

        index=False
    )

    # POOLED OOF PREDICTIONS

    pooled_oof = pd.concat(

        all_oof_predictions,

        ignore_index=True
    )

    # Verify exactly one OOF prediction per sequence

    if len(pooled_oof) != len(X):

        raise ValueError(

            "OOF prediction count does not equal "
            "dataset sequence count.\n"

            f"OOF: {len(pooled_oof):,}\n"

            f"Dataset: {len(X):,}"
        )

    duplicate_oof_ids = (
        pooled_oof["Sequence_ID"]
        .duplicated()
        .sum()
    )

    if duplicate_oof_ids > 0:

        raise ValueError(

            f"OOF predictions contain "
            f"{duplicate_oof_ids} duplicate sequence IDs."
        )

    pooled_oof.to_csv(

        os.path.join(

            OUTPUT_DIR,

            "pooled_out_of_fold_predictions.csv"
        ),

        index=False
    )

    # POOLED OOF METRICS

    pooled_y_true = (
        pooled_oof[
            "True_Class"
        ]
        .astype(int)
        .to_numpy()
    )

    pooled_y_pred = (
        pooled_oof[
            "Predicted_Class"
        ]
        .astype(int)
        .to_numpy()
    )

    pooled_probability = (
        pooled_oof[
            [
                f"Probability_Class_{i}"
                for i in range(
                    N_CLASSES
                )
            ]
        ]
        .to_numpy()
    )

    pooled_metrics = (
        calculate_multiclass_metrics(

            pooled_y_true,

            pooled_y_pred,

            pooled_probability
        )
    )

    pooled_metrics_df = pd.DataFrame([
        pooled_metrics
    ])

    pooled_metrics_df.to_csv(

        os.path.join(

            OUTPUT_DIR,

            "pooled_OOF_metrics.csv"
        ),

        index=False
    )

    # MEAN ± SD OUTER-FOLD SUMMARY

    summary_metrics = [

        "Accuracy",

        "Balanced_Accuracy",

        "Macro_Precision",

        "Macro_Recall",

        "Macro_F1",

        "Weighted_F1",

        "ROC_AUC_OVR_Macro",

        "Average_Precision_Macro",

        "Best_Epoch",

        "Total_Epochs_Run",

        "Best_Val_Loss"
    ]

    summary_rows = []

    for metric in summary_metrics:

        if metric not in fold_results.columns:

            continue

        summary_rows.append({

            "Metric":
                metric,

            "Mean":
                fold_results[
                    metric
                ].mean(),

            "SD":
                fold_results[
                    metric
                ].std(
                    ddof=1
                )
        })

    summary_df = pd.DataFrame(
        summary_rows
    )

    summary_df.to_csv(

        os.path.join(

            OUTPUT_DIR,

            "CV_mean_SD_summary.csv"
        ),

        index=False
    )

    # SAVE GENERAL SETTINGS
    settings = {

        "base_path":
            BASE_PATH,

        "multiclass_dataset":
            MULTICLASS_DATASET,

        "efs_file":
            EFS_FILE,

        "fold_file":
            FOLD_FILE,

        "output_directory":
            OUTPUT_DIR,

        "random_state":
            RANDOM_STATE,

        "outer_folds":
            N_OUTER_FOLDS,

        "inner_folds":
            N_INNER_FOLDS,

        "number_of_classes":
            N_CLASSES,

        "number_of_features":
            len(features),

        "features":
            features,

        "learning_rate":
            LEARNING_RATE,

        "batch_size":
            BATCH_SIZE,

        "maximum_epochs":
            MAX_EPOCHS,

        "early_stopping_patience":
            EARLY_STOP_PATIENCE,

        "early_stopping_min_delta":
            EARLY_STOP_MIN_DELTA,

        "reduce_lr_factor":
            REDUCE_LR_FACTOR,

        "reduce_lr_patience":
            REDUCE_LR_PATIENCE,

        "minimum_learning_rate":
            MIN_LR,

        "tensorflow_intra_op_threads":
            tf.config.threading.get_intra_op_parallelism_threads(),

        "tensorflow_inter_op_threads":
            tf.config.threading.get_inter_op_parallelism_threads(),

        "architecture": [

            "Dense(128, activation='relu')",

            "Dropout(0.5)",

            "BatchNormalization",

            "Dense(64, activation='relu')",

            "Dropout(0.3)",

            "Dense(32, activation='relu')",

            "BatchNormalization",

            "Dense(9, activation='softmax')"
        ]
    }

    with open(

        os.path.join(

            OUTPUT_DIR,

            "CV_settings.json"
        ),

        "w"
    ) as handle:

        json.dump(

            settings,

            handle,

            indent=4
        )

    # RUNTIME
    runtime_seconds = (
        time.time()
        - start_time
    )

    with open(

        os.path.join(

            OUTPUT_DIR,

            "runtime.txt"
        ),

        "w"
    ) as handle:

        handle.write(
            f"Runtime_seconds: "
            f"{runtime_seconds:.2f}\n"
        )

        handle.write(
            f"Runtime_minutes: "
            f"{runtime_seconds / 60:.2f}\n"
        )

    # FINAL SUMMARY

    print()

    print(
        "=" * 80
    )

    print(
        "CLUSTER-AWARE FEATURE-NN MULTICLASS CV COMPLETED"
    )

    print(
        "=" * 80
    )

    print()

    print(
        f"Outer folds completed: "
        f"{len(fold_results)} / "
        f"{N_OUTER_FOLDS}"
    )

    print(
        f"OOF predictions: "
        f"{len(pooled_oof):,}"
    )

    print(
        f"Total sequences: "
        f"{len(X):,}"
    )

    print()

    print(
        "Mean ± SD outer-fold metrics:"
    )

    print()

    print(
        summary_df.to_string(
            index=False
        )
    )

    print()

    print(
        "Pooled OOF metrics:"
    )

    print()

    print(
        pooled_metrics_df.to_string(
            index=False
        )
    )

    print()

    print(
        f"Total runtime: "
        f"{runtime_seconds / 60:.2f} minutes"
    )

    print()

    print(
        "Results saved to:"
    )

    print(
        OUTPUT_DIR
    )

    print(
        "=" * 80
    )



if __name__ == "__main__":

    main()
