#!/usr/bin/env python3
"""Sliding-window occlusion analysis for a trained character-level Bi-LSTM.

Input CSV must have one protein sequence and its known label per row.
The model's class order MUST be copied from the training label mapping.
"""
from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

MODEL_DIR = Path(
    "/media/ragothaman/yennamalli/Sweety/LPMO_NEW/New_Version/"
    "Cluster_Aware_Spliting_Changed/Training_Validation_Final/Feature_Extraction/"
    "Cluster_Aware_CV/BiLSTM_MULTICLASS_FINAL_V2_O/FINAL_MODEL"
)
MODEL_PATH = MODEL_DIR / "final_model.keras"
TOKENIZER_PATH = MODEL_DIR / "final_tokenizer.pkl"

# Use a CSV made from HELD-OUT validation/test sequences, not training data.
VALIDATION_CSV = Path("/path/to/heldout_validation_sequences.csv")
SEQUENCE_COLUMN = "sequence"
LABEL_COLUMN = "label"
OUTPUT_DIR = MODEL_DIR / "sequence_occlusion_results"

# IMPORTANT: replace this list with the EXACT output-neuron order used in training.
CLASS_NAMES = ["AA9", "AA10", "AA11", "AA13", "AA14", "AA15", "AA16", "AA17", "Non-LPMO"]

MAX_LENGTH = 400      # model input length
WINDOW_SIZE = 20      # mask this many amino acids at a time
STEP_SIZE = 10        # move the window by this many residues
MAX_SEQUENCES_PER_CLASS = 50  # set None to use all sequences
MASK_RESIDUE = "X"    # masked residue; tokenizer must handle X/OOV appropriately
RANDOM_SEED = 42
# --------------------------------------------------------------------


def clean_sequence(value):
    if pd.isna(value):
        return ""
    return "".join(c for c in str(value).upper().strip() if c.isalpha())


def encode(sequences, tokenizer):
    tokens = tokenizer.texts_to_sequences(sequences)
    return pad_sequences(tokens, maxlen=MAX_LENGTH, padding="post", truncating="post")


def predict(model, sequences, tokenizer):
    return np.asarray(model.predict(encode(sequences, tokenizer), batch_size=128, verbose=0))


def main():
    np.random.seed(RANDOM_SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for path in (MODEL_PATH, TOKENIZER_PATH, VALIDATION_CSV):
        if not path.exists():
            raise FileNotFoundError(
                f"Missing file: {path}\nEdit the configuration block at the top of this script."
            )

    print("Loading model and tokenizer...")
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    with open(TOKENIZER_PATH, "rb") as f:
        tokenizer = pickle.load(f)
    n_outputs = int(model.output_shape[-1])
    if len(CLASS_NAMES) != n_outputs:
        raise ValueError(f"CLASS_NAMES has {len(CLASS_NAMES)} labels, but model has {n_outputs} output units.")

    df = pd.read_csv(VALIDATION_CSV)
    if SEQUENCE_COLUMN not in df.columns or LABEL_COLUMN not in df.columns:
        raise ValueError(
            f"CSV needs columns '{SEQUENCE_COLUMN}' and '{LABEL_COLUMN}'. Found: {list(df.columns)}"
        )
    df = df[[SEQUENCE_COLUMN, LABEL_COLUMN]].copy()
    df.columns = ["raw_sequence", "true_label"]
    df["sequence"] = df["raw_sequence"].map(clean_sequence)
    df["true_label"] = df["true_label"].astype(str)
    df = df[df.sequence.str.len() > 0].reset_index(drop=True)
    invalid = sorted(set(df.true_label) - set(CLASS_NAMES))
    if invalid:
        raise ValueError(f"Labels not present in CLASS_NAMES: {invalid}")
    df["model_sequence"] = df.sequence.str[:MAX_LENGTH]

    if MAX_SEQUENCES_PER_CLASS is not None:
        sampled = []
        for label in CLASS_NAMES:
            part = df[df.true_label == label]
            if len(part) > MAX_SEQUENCES_PER_CLASS:
                part = part.sample(MAX_SEQUENCES_PER_CLASS, random_state=RANDOM_SEED)
            sampled.append(part)
        df = pd.concat(sampled, ignore_index=True)
    if df.empty:
        raise ValueError("No sequences available for analysis.")

    sequences = df.model_sequence.tolist()
    print(f"Baseline predictions for {len(sequences)} sequences...")
    base_probs = predict(model, sequences, tokenizer)
    predicted_indices = base_probs.argmax(axis=1)
    window_rows, sequence_rows = [], []

    for row_i, row in df.reset_index(drop=True).iterrows():
        seq = row.model_sequence
        true_label = row.true_label
        true_idx = CLASS_NAMES.index(true_label)
        pred_idx = int(predicted_indices[row_i])
        pred_label = CLASS_NAMES[pred_idx]
        base_pred_prob = float(base_probs[row_i, pred_idx])
        base_true_prob = float(base_probs[row_i, true_idx])
        drops = []

        # Evaluate every window along the sequence actually supplied to the model.
        for start in range(0, len(seq), STEP_SIZE):
            end = min(start + WINDOW_SIZE, len(seq))
            if end <= start:
                continue
            masked_seq = seq[:start] + MASK_RESIDUE * (end - start) + seq[end:]
            changed_probs = predict(model, [masked_seq], tokenizer)[0]
            pred_drop = base_pred_prob - float(changed_probs[pred_idx])
            true_drop = base_true_prob - float(changed_probs[true_idx])
            drops.append(pred_drop)
            window_rows.append({
                "sequence_row_id": row_i,
                "true_label": true_label,
                "predicted_label": pred_label,
                "prediction_correct": pred_label == true_label,
                "original_sequence_length": len(row.sequence),
                "model_input_length": len(seq),
                "baseline_predicted_class_probability": base_pred_prob,
                "baseline_true_class_probability": base_true_prob,
                "window_start_1based": start + 1,
                "window_end_1based": end,
                "window_sequence": seq[start:end],
                "predicted_class_probability_drop": pred_drop,
                "true_class_probability_drop": true_drop,
            })

        sequence_rows.append({
            "sequence_row_id": row_i,
            "true_label": true_label,
            "predicted_label": pred_label,
            "prediction_correct": pred_label == true_label,
            "original_sequence_length": len(row.sequence),
            "model_input_length": len(seq),
            "baseline_predicted_class_probability": base_pred_prob,
            "baseline_true_class_probability": base_true_prob,
            "largest_window_probability_drop": max(drops) if drops else np.nan,
            "mean_window_probability_drop": float(np.mean(drops)) if drops else np.nan,
        })
        if (row_i + 1) % 25 == 0 or row_i + 1 == len(df):
            print(f"Processed {row_i + 1}/{len(df)}")

    windows = pd.DataFrame(window_rows)
    per_sequence = pd.DataFrame(sequence_rows)
    windows.to_csv(OUTPUT_DIR / "occlusion_window_results.csv", index=False)
    per_sequence.to_csv(OUTPUT_DIR / "occlusion_sequence_summary.csv", index=False)

    family_regions = windows.groupby(
        ["predicted_label", "window_start_1based", "window_end_1based"], as_index=False
    ).agg(
        sequences_tested=("sequence_row_id", "nunique"),
        mean_probability_drop=("predicted_class_probability_drop", "mean"),
        median_probability_drop=("predicted_class_probability_drop", "median"),
        fraction_with_positive_drop=("predicted_class_probability_drop", lambda x: float((x > 0).mean())),
    )
    family_regions = family_regions.sort_values(
        ["predicted_label", "mean_probability_drop"], ascending=[True, False]
    )
    family_regions.to_csv(OUTPUT_DIR / "occlusion_family_region_summary.csv", index=False)

    print("\nFinished. Output files:")
    print(OUTPUT_DIR / "occlusion_window_results.csv")
    print(OUTPUT_DIR / "occlusion_sequence_summary.csv")
    print(OUTPUT_DIR / "occlusion_family_region_summary.csv")
    print("Interpretation: a positive probability drop means masking that region reduced confidence")
    print("in the original predicted class. This measures model sensitivity, not biochemical function.")

if __name__ == "__main__":
    main()
