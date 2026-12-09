"""
preDSLpmo_v2-LPMO family prediction from protein sequences.

Usage:
    python predLPMO.py <input.fasta> <output.csv>

The model (final_model.keras) and tokenizer (final_tokenizer.pkl) must be
in the same folder as this script.
"""

import sys
import os

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import pickle
import numpy as np
import pandas as pd

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Model files are looked up next to this script, so the repository works
# wherever it is cloned.
MODEL_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(MODEL_DIR, "final_model.keras")
TOKENIZER_PATH = os.path.join(MODEL_DIR, "final_tokenizer.pkl")

FAMILY_MAPPING = {
    0: "AA9",
    1: "AA10",
    2: "AA11",
    3: "AA13",
    4: "AA14",
    5: "AA15",
    6: "AA16",
    7: "AA17",
    8: "Non LPMO"
}

REQUIRED_TOKENIZER_KEYS = {
    "vocab",
    "pad_index",
    "unk_index",
    "vocab_size",
    "seq_length",
    "padding",
    "truncating"
}


def print_environment():
    print(f"Python version: {sys.version}")
    print(f"Model path: {MODEL_PATH}")
    print(f"Tokenizer path: {TOKENIZER_PATH}")
    print(f"Model exists: {os.path.exists(MODEL_PATH)}")
    print(f"Tokenizer exists: {os.path.exists(TOKENIZER_PATH)}")


def process_fasta(input_path):
    """
    Read a FASTA file and return (headers, sequences).

    Records with an empty sequence are skipped with a warning.
    """

    print(f"\nProcessing FASTA file: {input_path}")

    headers = []
    sequences = []

    current_header = None
    current_seq = []
    record_number = 0

    def save_record():
        if current_header is None:
            return
        sequence = "".join(current_seq)
        if sequence:
            headers.append(current_header)
            sequences.append(sequence)
        else:
            print(f"Warning: '{current_header}' has no sequence; skipped")

    with open(input_path, "r") as f:

        for line_number, line in enumerate(f, start=1):

            # Remove whitespace and Windows carriage returns
            line = line.strip().replace("\r", "")

            # Ignore empty lines
            if not line:
                continue

            # FASTA header
            if line.startswith(">"):

                save_record()
                record_number += 1
                current_seq = []

                # Keep only first part of header; name unnamed records
                parts = line[1:].split()
                current_header = (
                    parts[0] if parts else f"sequence_{record_number}"
                )

            else:

                if current_header is None:
                    raise ValueError(
                        f"Line {line_number}: sequence found before any "
                        "'>' header. Is this a FASTA file?"
                    )

                # Clean sequence
                cleaned = (
                    line
                    .replace("*", "")
                    .replace(" ", "")
                    .upper()
                )

                current_seq.append(cleaned)

        # Save final record
        save_record()

    print(f"Found {len(sequences)} sequences")

    return headers, sequences


def encode_sequences(sequences, tokenizer):
    """
    Encode protein sequences using the custom tokenizer
    stored in final_tokenizer.pkl.

    The tokenizer is a dictionary containing:
        vocab, pad_index, unk_index, vocab_size,
        seq_length, padding, truncating
    """

    # Validate tokenizer configuration before using it
    missing_keys = REQUIRED_TOKENIZER_KEYS - set(tokenizer.keys())

    if missing_keys:
        raise ValueError(
            f"Tokenizer is missing required keys: {missing_keys}"
        )

    vocab = tokenizer["vocab"]
    pad_index = tokenizer["pad_index"]
    unk_index = tokenizer["unk_index"]
    seq_length = tokenizer["seq_length"]
    padding = tokenizer["padding"]
    truncating = tokenizer["truncating"]

    print("\n=== Tokenizer Configuration ===")
    print(f"Vocabulary entries: {len(vocab)}")
    print(f"Vocabulary size: {tokenizer['vocab_size']}")
    print(f"Padding index: {pad_index}")
    print(f"Unknown index: {unk_index}")
    print(f"Sequence length: {seq_length}")
    print(f"Padding: {padding}")
    print(f"Truncating: {truncating}")

    # Convert sequences to integer indices
    # (unknown characters map to unk_index)
    encoded_sequences = [
        [vocab.get(amino_acid, unk_index) for amino_acid in sequence]
        for sequence in sequences
    ]

    # Pad / truncate sequences
    X = pad_sequences(
        encoded_sequences,
        maxlen=seq_length,
        padding=padding,
        truncating=truncating,
        value=pad_index
    )

    return X



def predict(input_file, output_file):

    # Load trained model
    print("\nLoading model...")

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}\n"
            "Place final_model.keras in the same folder as predict.py."
        )

    model = load_model(MODEL_PATH)

    print("Model loaded successfully")
    print(f"Model input shape: {model.input_shape}")
    print(f"Model output shape: {model.output_shape}")

    # Load custom tokenizer
    print("\nLoading tokenizer...")

    if not os.path.exists(TOKENIZER_PATH):
        raise FileNotFoundError(
            f"Tokenizer file not found: {TOKENIZER_PATH}\n"
            "Place final_tokenizer.pkl in the same folder as predict.py."
        )

    with open(TOKENIZER_PATH, "rb") as f:
        tokenizer = pickle.load(f)

    if not isinstance(tokenizer, dict):
        raise TypeError("final_tokenizer.pkl does not contain a dictionary.")

    print("Tokenizer loaded successfully")

    # Process FASTA
    if not os.path.exists(input_file):
        raise FileNotFoundError(f"Input file not found: {input_file}")

    headers, sequences = process_fasta(input_file)

    if not sequences:
        raise ValueError("No valid sequences found in input FASTA file.")

    # Encode sequences
    print("\nEncoding sequences...")

    X = encode_sequences(sequences, tokenizer)

    print(f"Encoded input shape: {X.shape}")
    print(f"Encoded input dtype: {X.dtype}")

    # Validate input against model
    expected_length = model.input_shape[1]
    actual_length = X.shape[1]

    if actual_length != expected_length:
        raise ValueError(
            f"Input length mismatch: model expects {expected_length}, "
            f"but encoded input has length {actual_length}."
        )

    # Run prediction
    print("\nRunning prediction...")

    probs = model.predict(X, verbose=0)

    print(f"Prediction output shape: {probs.shape}")

    classes = np.argmax(probs, axis=1)
    confidence = np.max(probs, axis=1)

    predicted_families = [
        FAMILY_MAPPING.get(int(class_id), "Unknown")
        for class_id in classes
    ]

    # Create and save output
    results = pd.DataFrame({
        "Header": headers,
        "Predicted_Class": classes,
        "Predicted_Family": predicted_families,
        "Confidence": confidence
    })

    results.to_csv(output_file, index=False, float_format="%.4f")

    print(f"\nResults saved to: {output_file}")
    print(f"Number of predictions: {len(results)}")
    print("\nPrediction results:")
    print(results.to_string(index=False))

    return results


if __name__ == "__main__":

    if len(sys.argv) != 3:
        print("Usage: python predict.py <input.fasta> <output.csv>")
        sys.exit(1)

    input_file = sys.argv[1]
    output_file = sys.argv[2]

    print_environment()

    try:
        predict(input_file, output_file)

    except Exception as e:
        print(f"\n!!! Error: {e}")
        sys.exit(1)
