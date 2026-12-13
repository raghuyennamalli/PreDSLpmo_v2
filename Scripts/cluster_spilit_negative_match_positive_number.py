#!/usr/bin/env python3

import os
import random
from collections import defaultdict

import openpyxl
from openpyxl.styles import Font, Alignment, PatternFill
from openpyxl.utils import get_column_letter


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = (
    "/home/ragothaman/Documents/Sweety/"
    "PredLPMO/New_Version/Cluster_Aware_Spliting"
)

NEGATIVE_DIR = os.path.join(BASE_DIR, "Negative")

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "Negative_Cluster_Split_Output"
)

TRAIN_DIR = os.path.join(OUTPUT_DIR, "Training")
VAL_DIR = os.path.join(OUTPUT_DIR, "Validation")

EXCEL_OUTPUT = os.path.join(
    OUTPUT_DIR,
    "negative_cluster_split_report.xlsx"
)

# ------------------------------------------------------------
# REQUESTED TARGETS
# These are now treated as UPPER BOUNDS / goals, not hard
# requirements. If overlap-removal causes the final counts to
# fall short, the script will report the shortfall instead of
# crashing.
# ------------------------------------------------------------

TARGET_TRAINING = 20205
TARGET_VALIDATION = 13476
TARGET_TOTAL = TARGET_TRAINING + TARGET_VALIDATION

RANDOM_SEED = 42


# ============================================================
# NEGATIVE FAMILIES
# ============================================================

NEGATIVE_FAMILIES = [
    "AA1", "AA2", "AA3", "AA4", "AA5", "AA6", "AA7", "AA8", "AA12"
]


# ============================================================
# CREATE DIRECTORIES
# ============================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(TRAIN_DIR, exist_ok=True)
os.makedirs(VAL_DIR, exist_ok=True)


# ============================================================
# FASTA READER
# ============================================================

def read_fasta(path):
    sequences = {}
    current_id = None
    current_header = None
    current_sequence = []

    with open(path, "r") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            if line.startswith(">"):
                if current_id is not None:
                    sequences[current_id] = {
                        "header": current_header,
                        "sequence": "".join(current_sequence)
                    }
                current_header = line[1:].strip()
                current_id = current_header.split()[0]
                current_sequence = []
            else:
                current_sequence.append(line.strip())

        if current_id is not None:
            sequences[current_id] = {
                "header": current_header,
                "sequence": "".join(current_sequence)
            }

    return sequences


# ============================================================
# NORMALIZE ID
# ============================================================

def normalize_id(identifier):
    identifier = identifier.strip()
    if identifier.startswith(">"):
        identifier = identifier[1:]
    identifier = identifier.split()[0]
    identifier = identifier.replace("...", "")
    return identifier


# ============================================================
# PARSE CD-HIT CLUSTER FILE
# ============================================================

def parse_cd_hit_clusters(clstr_path, fasta_sequences, family):
    fasta_ids = set(fasta_sequences.keys())
    clusters = {}
    current_cluster = None
    missing_ids = []

    with open(clstr_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            if line.startswith(">Cluster"):
                current_cluster = int(line.split()[1])
                clusters[current_cluster] = []
                continue

            if current_cluster is None:
                continue

            if ">" not in line:
                continue

            raw = line.split(">", 1)[1]
            raw = raw.split("...", 1)[0]
            raw = raw.split(" at ")[0]
            raw = raw.strip().rstrip("*").strip()
            raw_id = normalize_id(raw)

            if raw_id in fasta_ids:
                fasta_id = raw_id
            else:
                candidates = [x for x in fasta_ids if x.startswith(raw_id)]

                if len(candidates) == 1:
                    fasta_id = candidates[0]
                elif len(candidates) == 0:
                    missing_ids.append(raw_id)
                    continue
                else:
                    candidates = sorted(candidates, key=len, reverse=True)
                    longest = candidates[0]

                    if (
                        len(candidates) == 1
                        or not candidates[1].startswith(longest)
                    ):
                        fasta_id = longest
                    else:
                        raise RuntimeError(
                            f"Ambiguous ID in {family}:\n"
                            f"{raw_id}\n"
                            f"Candidates:\n" + "\n".join(candidates[:10])
                        )

            clusters[current_cluster].append(fasta_id)

    for cluster_id in clusters:
        clusters[cluster_id] = list(dict.fromkeys(clusters[cluster_id]))

    clusters = {
        cid: members for cid, members in clusters.items() if members
    }

    return clusters, missing_ids


# ============================================================
# LOAD ALL NEGATIVE FAMILIES
# ============================================================

def load_negative_data():
    family_data = {}
    global_sequences = {}
    duplicate_across_families = defaultdict(list)

    print("\n" + "=" * 75)
    print("READING NEGATIVE FAMILIES")
    print("=" * 75)

    for family in NEGATIVE_FAMILIES:
        print(f"\nProcessing {family}")

        fasta_path = os.path.join(
            NEGATIVE_DIR, f"{family}_combined_cleaned.fasta"
        )
        clstr_path = os.path.join(
            NEGATIVE_DIR, f"{family}_combined_cd_hit.fasta.clstr"
        )

        if not os.path.exists(fasta_path):
            raise FileNotFoundError(f"FASTA not found:\n{fasta_path}")
        if not os.path.exists(clstr_path):
            raise FileNotFoundError(f"Cluster file not found:\n{clstr_path}")

        sequences = read_fasta(fasta_path)
        clusters, missing = parse_cd_hit_clusters(clstr_path, sequences, family)

        print(f"  FASTA sequences      : {len(sequences)}")
        print(f"  CD-HIT clusters      : {len(clusters)}")

        clustered_ids = set()
        for members in clusters.values():
            clustered_ids.update(members)

        print(f"  Clustered sequences  : {len(clustered_ids)}")
        print(f"  Missing from .clstr  : {len(missing)}")

        for seq_id in sequences:
            if seq_id in global_sequences:
                duplicate_across_families[seq_id].append(family)
            else:
                global_sequences[seq_id] = {
                    "header": sequences[seq_id]["header"],
                    "sequence": sequences[seq_id]["sequence"],
                    "family": family
                }

        family_data[family] = {
            "sequences": sequences,
            "clusters": clusters,
            "missing": missing
        }

    print("\n" + "=" * 75)
    print("NEGATIVE DATASET SUMMARY")
    print("=" * 75)

    total_raw = 0
    for family in NEGATIVE_FAMILIES:
        n = len(family_data[family]["sequences"])
        total_raw += n
        print(f"{family:<8} {n:>8} sequences")

    print(f"\nTotal available negative sequences: {total_raw}")
    print(f"Unique sequence IDs across families: {len(global_sequences)}")
    print(f"Cross-family duplicate IDs: {len(duplicate_across_families)}")

    return family_data, global_sequences, duplicate_across_families


# ============================================================
# BUILD GLOBAL CLUSTERS
# ============================================================

def build_global_clusters(family_data, global_sequences):
    """
    Each sequence ID is only allowed to belong to ONE global
    cluster. If the same sequence ID shows up again later
    (e.g. in another family's cluster file), that LATER
    occurrence is ignored -- the first one wins.
    """
    global_clusters = {}
    used_ids = set()
    skipped_cross_family = []

    for family in NEGATIVE_FAMILIES:
        clusters = family_data[family]["clusters"]

        for cluster_id, members in clusters.items():
            clean_members = []

            for seq_id in members:
                if seq_id not in global_sequences:
                    continue

                if seq_id in used_ids:
                    # Already claimed earlier -> ignore (keep the first)
                    skipped_cross_family.append({
                        "sequence_id": seq_id,
                        "family": family,
                        "reason": "Cross-family duplicate (ignored, first kept)"
                    })
                    continue

                clean_members.append(seq_id)
                used_ids.add(seq_id)

            if clean_members:
                global_cluster_id = f"{family}_Cluster_{cluster_id}"
                global_clusters[global_cluster_id] = {
                    "family": family,
                    "original_cluster": cluster_id,
                    "members": clean_members
                }

    return global_clusters, skipped_cross_family


# ============================================================
# SELECT WHOLE CLUSTERS FOR TRAINING
# ============================================================

def select_training_clusters(global_clusters, target, seed):
    rng = random.Random(seed)
    cluster_ids = list(global_clusters.keys())
    rng.shuffle(cluster_ids)
    cluster_ids.sort(
        key=lambda x: len(global_clusters[x]["members"]), reverse=True
    )

    selected = []
    selected_sequences = set()

    for cluster_id in cluster_ids:
        members = global_clusters[cluster_id]["members"]
        size = len(members)

        if len(selected_sequences) + size <= target:
            selected.append(cluster_id)
            selected_sequences.update(members)

        if len(selected_sequences) == target:
            break

    return selected, selected_sequences


# ============================================================
# SELECT VALIDATION CLUSTERS
# (only from clusters NOT used in training, and skipping any
#  individual sequence ID that's already in training -- first
#  occurrence, i.e. training, always wins)
# ============================================================

def select_validation_clusters(
    global_clusters, training_cluster_ids, training_sequence_ids, target, seed
):
    rng = random.Random(seed + 1000)

    available = [
        cid for cid in global_clusters if cid not in training_cluster_ids
    ]
    rng.shuffle(available)
    available.sort(
        key=lambda x: len(global_clusters[x]["members"]), reverse=True
    )

    selected = []
    selected_sequences = set()

    for cluster_id in available:
        members = global_clusters[cluster_id]["members"]

        # Ignore any member sequence already used in training or
        # already picked for validation (first occurrence wins).
        clean_members = [
            x for x in members
            if x not in training_sequence_ids and x not in selected_sequences
        ]

        if not clean_members:
            continue

        size = len(clean_members)

        if len(selected_sequences) + size <= target:
            selected.append(cluster_id)
            selected_sequences.update(clean_members)

        if len(selected_sequences) == target:
            break

    return selected, selected_sequences


# ============================================================
# FILL TOWARD TARGET (best-effort, never raises)
# ============================================================

def fill_toward_target(
    global_clusters, selected_cluster_ids, selected_sequences,
    target, excluded_sequences, seed
):
    """
    Best-effort top-up toward the target count. Skips any
    sequence ID already used elsewhere (already in
    selected_sequences or in excluded_sequences). Never raises
    if the target can't be fully reached -- it just fills as
    much as it can.
    """
    rng = random.Random(seed)

    if len(selected_sequences) >= target:
        return selected_sequences, []

    remaining_needed = target - len(selected_sequences)
    selected_cluster_set = set(selected_cluster_ids)

    candidates = []
    for cluster_id, cluster_info in global_clusters.items():
        if cluster_id in selected_cluster_set:
            continue
        for seq_id in cluster_info["members"]:
            if seq_id in selected_sequences:
                continue
            if seq_id in excluded_sequences:
                continue
            candidates.append((cluster_id, seq_id))

    rng.shuffle(candidates)

    added = []
    for cluster_id, seq_id in candidates:
        if len(added) >= remaining_needed:
            break
        if seq_id in selected_sequences:
            continue

        selected_sequences.add(seq_id)
        added.append({
            "cluster_id": cluster_id,
            "sequence_id": seq_id,
            "reason": "Target top-up"
        })

    return selected_sequences, added


# ============================================================
# WRITE FASTA
# ============================================================

def write_fasta(sequence_ids, global_sequences, output_path):
    with open(output_path, "w") as f:
        for seq_id in sequence_ids:
            record = global_sequences[seq_id]
            f.write(">" + record["header"] + "\n")
            sequence = record["sequence"]
            for i in range(0, len(sequence), 80):
                f.write(sequence[i:i + 80] + "\n")


def write_family_fastas(sequence_ids, global_sequences, split_dir, split_name):
    family_sequences = defaultdict(list)
    for seq_id in sequence_ids:
        family = global_sequences[seq_id]["family"]
        family_sequences[family].append(seq_id)

    paths = {}
    for family in NEGATIVE_FAMILIES:
        ids = family_sequences.get(family, [])
        output_path = os.path.join(
            split_dir, f"NON-LPMO_{family}_{split_name}.fasta"
        )
        write_fasta(ids, global_sequences, output_path)
        paths[family] = output_path

    return paths


def write_combined_fastas(training_ids, validation_ids, global_sequences):
    train_path = os.path.join(TRAIN_DIR, "NON-LPMO_training_combined.fasta")
    val_path = os.path.join(VAL_DIR, "NON-LPMO_validation_combined.fasta")

    write_fasta(training_ids, global_sequences, train_path)
    write_fasta(validation_ids, global_sequences, val_path)

    return train_path, val_path


# ============================================================
# EXCEL REPORT
# ============================================================

def write_excel_report(
    family_data, global_clusters, training_ids, validation_ids,
    skipped_duplicates, adjustment_records, removed_overlap, output_path
):
    wb = openpyxl.Workbook()

    header_font = Font(bold=True, color="FFFFFF")
    header_fill = PatternFill(
        start_color="4472C4", end_color="4472C4", fill_type="solid"
    )
    center = Alignment(horizontal="center")

    # ---------------- SHEET 1: SUMMARY ----------------
    ws = wb.active
    ws.title = "Summary"

    headers = [
        "Class", "Family", "Total_sequences", "CDHIT_clusters",
        "Training_sequences", "Validation_sequences",
        "Training_clusters", "Validation_clusters",
        "Training_percent", "Validation_percent",
        "Cluster_overlap", "Sequence_overlap"
    ]
    ws.append(headers)
    for col in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=col)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = center

    training_set = set(training_ids)
    validation_set = set(validation_ids)

    grand_total = 0
    grand_cdhit_clusters = 0
    grand_train_clusters = 0
    grand_val_clusters = 0
    grand_cluster_overlap = 0
    grand_seq_overlap = 0

    for family in NEGATIVE_FAMILIES:
        sequences = family_data[family]["sequences"]
        total = len(sequences)
        cdhit_clusters = len(family_data[family]["clusters"])

        fam_train = [x for x in training_ids if x in sequences]
        fam_val = [x for x in validation_ids if x in sequences]

        # Per-family cluster classification: Training / Validation /
        # Unused / ADJUSTED (cluster split between both -> counted as
        # a cluster overlap, since ideally a whole CD-HIT cluster
        # should stay in exactly one partition).
        fam_clusters = {
            cid: info for cid, info in global_clusters.items()
            if info["family"] == family
        }

        train_cluster_count = 0
        val_cluster_count = 0
        cluster_overlap_count = 0

        for cid, info in fam_clusters.items():
            members = info["members"]
            in_train = sum(x in training_set for x in members)
            in_val = sum(x in validation_set for x in members)

            if in_train == len(members) and in_train > 0:
                train_cluster_count += 1
            elif in_val == len(members) and in_val > 0:
                val_cluster_count += 1
            elif in_train > 0 and in_val > 0:
                # Same CD-HIT cluster contributed sequences to both
                # partitions (can happen via target top-up).
                cluster_overlap_count += 1

        # Direct sequence-level overlap check for this family
        # (should always be 0 -- duplicates are dropped from
        # validation, keeping the first/training occurrence).
        seq_overlap_count = len(
            (training_set & validation_set) & set(sequences.keys())
        )

        ws.append([
            "Negative", family, total, cdhit_clusters,
            len(fam_train), len(fam_val),
            train_cluster_count, val_cluster_count,
            round(len(fam_train) / total * 100, 2) if total else 0,
            round(len(fam_val) / total * 100, 2) if total else 0,
            cluster_overlap_count, seq_overlap_count
        ])

        grand_total += total
        grand_cdhit_clusters += cdhit_clusters
        grand_train_clusters += train_cluster_count
        grand_val_clusters += val_cluster_count
        grand_cluster_overlap += cluster_overlap_count
        grand_seq_overlap += seq_overlap_count

    ws.append([])
    ws.append([
        "Negative", "TOTAL", grand_total, grand_cdhit_clusters,
        len(training_ids), len(validation_ids),
        grand_train_clusters, grand_val_clusters,
        round(len(training_ids) / grand_total * 100, 2) if grand_total else 0,
        round(len(validation_ids) / grand_total * 100, 2) if grand_total else 0,
        grand_cluster_overlap, grand_seq_overlap
    ])
    ws.append([])
    ws.append(["Requested training target", TARGET_TRAINING])
    ws.append(["Actual training count", len(training_ids)])
    ws.append(["Requested validation target", TARGET_VALIDATION])
    ws.append(["Actual validation count", len(validation_ids)])
    ws.append(["Overlapping sequences removed (kept in training)", removed_overlap])

    for column in range(1, len(headers) + 1):
        ws.column_dimensions[get_column_letter(column)].width = 20
    ws.freeze_panes = "A2"

    # ---------------- SHEET 2: CLUSTER ASSIGNMENTS ----------------
    ws2 = wb.create_sheet("Cluster Assignments")
    headers2 = [
        "Family", "Original_Cluster_ID", "Global_Cluster_ID",
        "Split", "Cluster_Size", "Sequence_IDs"
    ]
    ws2.append(headers2)
    for col in range(1, len(headers2) + 1):
        cell = ws2.cell(row=1, column=col)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = center

    training_set = set(training_ids)
    validation_set = set(validation_ids)

    for global_id, info in sorted(global_clusters.items()):
        members = info["members"]
        in_train = sum(x in training_set for x in members)
        in_val = sum(x in validation_set for x in members)

        if in_train == len(members):
            split = "Training"
        elif in_val == len(members):
            split = "Validation"
        elif in_train == 0 and in_val == 0:
            split = "Unused"
        else:
            split = "ADJUSTED"

        ws2.append([
            info["family"], info["original_cluster"], global_id,
            split, len(members), ", ".join(members)
        ])

    ws2.column_dimensions["A"].width = 12
    ws2.column_dimensions["B"].width = 20
    ws2.column_dimensions["C"].width = 30
    ws2.column_dimensions["D"].width = 15
    ws2.column_dimensions["E"].width = 15
    ws2.column_dimensions["F"].width = 80
    ws2.freeze_panes = "A2"

    # ---------------- SHEET 3: CROSS-FAMILY DUPLICATES ----------------
    ws3 = wb.create_sheet("CrossFamilyDuplicates")
    ws3.append(["Sequence_ID", "Family", "Reason"])
    for col in range(1, 4):
        cell = ws3.cell(row=1, column=col)
        cell.font = header_font
        cell.fill = header_fill

    for item in skipped_duplicates:
        ws3.append([item["sequence_id"], item["family"], item["reason"]])

    ws3.column_dimensions["A"].width = 50
    ws3.column_dimensions["B"].width = 15
    ws3.column_dimensions["C"].width = 30

    # ---------------- SHEET 4: TARGET TOP-UP RECORDS ----------------
    ws4 = wb.create_sheet("TargetAdjustments")
    ws4.append(["Cluster_ID", "Sequence_ID", "Reason"])
    for col in range(1, 4):
        cell = ws4.cell(row=1, column=col)
        cell.font = header_font
        cell.fill = header_fill

    for item in adjustment_records:
        ws4.append([item["cluster_id"], item["sequence_id"], item["reason"]])

    ws4.column_dimensions["A"].width = 30
    ws4.column_dimensions["B"].width = 50
    ws4.column_dimensions["C"].width = 30

    wb.save(output_path)


# ============================================================
# FINAL REPORT (never raises -- just reports)
# ============================================================

def final_report(training_ids, validation_ids):
    training_set = set(training_ids)
    validation_set = set(validation_ids)
    overlap = training_set & validation_set

    print("\n" + "=" * 75)
    print("FINAL DATASET CHECK")
    print("=" * 75)
    print(f"Training sequences   : {len(training_set)}")
    print(f"Validation sequences : {len(validation_set)}")
    print(f"Training target      : {TARGET_TRAINING}")
    print(f"Validation target    : {TARGET_VALIDATION}")
    print(f"Sequence overlap     : {len(overlap)}")

    if overlap:
        print(f"NOTE: {len(overlap)} overlapping IDs remained "
              f"(should be 0 -- unexpected, please check).")
    else:
        print("✓ ZERO SEQUENCE OVERLAP")

    if len(training_set) != TARGET_TRAINING:
        print(f"NOTE: training count ({len(training_set)}) does not "
              f"exactly match target ({TARGET_TRAINING}) -- not enough "
              f"unique sequences were available after removing overlap.")
    else:
        print("✓ Training target reached")

    if len(validation_set) != TARGET_VALIDATION:
        print(f"NOTE: validation count ({len(validation_set)}) does not "
              f"exactly match target ({TARGET_VALIDATION}) -- not enough "
              f"unique sequences were available after removing overlap.")
    else:
        print("✓ Validation target reached")


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 75)
    print("NEGATIVE-SET CLUSTER-AWARE TRAINING / VALIDATION SPLIT")
    print("(overlap-safe: duplicates are ignored, first occurrence kept)")
    print("=" * 75)

    print(f"\nTarget training sequences   : {TARGET_TRAINING}")
    print(f"Target validation sequences : {TARGET_VALIDATION}")
    print(f"Target total                : {TARGET_TOTAL}")
    print(f"Random seed                 : {RANDOM_SEED}")

    # -------------------- LOAD DATA --------------------
    family_data, global_sequences, duplicate_across_families = load_negative_data()

    # -------------------- BUILD GLOBAL CLUSTERS --------------------
    global_clusters, skipped_duplicates = build_global_clusters(
        family_data, global_sequences
    )

    print("\n" + "=" * 75)
    print("GLOBAL CLUSTER SUMMARY")
    print("=" * 75)
    print(f"Global clusters : {len(global_clusters)}")
    print(f"Unique sequences: {len(global_sequences)}")

    # -------------------- SELECT TRAINING (first) --------------------
    print("\n" + "=" * 75)
    print("SELECTING TRAINING CLUSTERS")
    print("=" * 75)

    training_cluster_ids, training_ids = select_training_clusters(
        global_clusters, TARGET_TRAINING, RANDOM_SEED
    )
    print(f"Training clusters selected: {len(training_cluster_ids)}")
    print(f"Training sequences: {len(training_ids)}")

    # -------------------- SELECT VALIDATION (second, ignores anything already in training) --------------------
    print("\n" + "=" * 75)
    print("SELECTING VALIDATION CLUSTERS")
    print("=" * 75)

    validation_cluster_ids, validation_ids = select_validation_clusters(
        global_clusters, set(training_cluster_ids), set(training_ids),
        TARGET_VALIDATION, RANDOM_SEED
    )
    print(f"Validation clusters selected: {len(validation_cluster_ids)}")
    print(f"Validation sequences: {len(validation_ids)}")

    # -------------------- BEST-EFFORT TOP-UP --------------------
    adjustment_records = []

    if len(training_ids) < TARGET_TRAINING:
        training_ids, added = fill_toward_target(
            global_clusters, training_cluster_ids, training_ids,
            TARGET_TRAINING, set(validation_ids), RANDOM_SEED + 10
        )
        adjustment_records.extend(added)

    if len(validation_ids) < TARGET_VALIDATION:
        validation_ids, added = fill_toward_target(
            global_clusters, validation_cluster_ids, validation_ids,
            TARGET_VALIDATION, set(training_ids), RANDOM_SEED + 20
        )
        adjustment_records.extend(added)

    # -------------------- OVERLAP CLEANUP (ignore duplicates, keep first = training) --------------------
    training_set = set(training_ids)
    validation_set = set(validation_ids)
    overlap = training_set & validation_set

    removed_overlap_count = 0

    if overlap:
        removed_overlap_count = len(overlap)
        print(f"\n{removed_overlap_count} overlapping sequence IDs found.")
        print("Ignoring the duplicate copy, keeping the first (training) occurrence.")
        validation_ids = [x for x in validation_ids if x not in training_set]

    # Best-effort re-top-up of validation after dropping overlap
    # (still avoids anything already in training; never raises if it
    # can't fully reach the target)
    if len(validation_ids) < TARGET_VALIDATION:
        validation_ids, added = fill_toward_target(
            global_clusters, validation_cluster_ids, validation_ids,
            TARGET_VALIDATION, set(training_ids), RANDOM_SEED + 30
        )
        adjustment_records.extend(added)

    # -------------------- FINAL REPORT (does not raise) --------------------
    final_report(training_ids, validation_ids)

    # -------------------- WRITE FASTA --------------------
    print("\n" + "=" * 75)
    print("WRITING FAMILY-LEVEL FASTA FILES")
    print("=" * 75)

    write_family_fastas(training_ids, global_sequences, TRAIN_DIR, "training")
    write_family_fastas(validation_ids, global_sequences, VAL_DIR, "validation")

    print("\n" + "=" * 75)
    print("WRITING COMBINED FASTA FILES")
    print("=" * 75)

    train_combined, val_combined = write_combined_fastas(
        training_ids, validation_ids, global_sequences
    )
    print(f"Training combined:\n{train_combined}")
    print(f"Validation combined:\n{val_combined}")

    # -------------------- EXCEL REPORT --------------------
    print("\n" + "=" * 75)
    print("WRITING EXCEL REPORT")
    print("=" * 75)

    write_excel_report(
        family_data, global_clusters, training_ids, validation_ids,
        skipped_duplicates, adjustment_records, removed_overlap_count,
        EXCEL_OUTPUT
    )

    # -------------------- FINAL SUMMARY --------------------
    print("\n" + "=" * 75)
    print("FINAL NEGATIVE DATASET")
    print("=" * 75)
    print(f"Training   : {len(training_ids)}")
    print(f"Validation : {len(validation_ids)}")
    print(f"Total      : {len(training_ids) + len(validation_ids)}")
    print(f"\nRequested total: {TARGET_TOTAL}")
    print("\nOutput directory:")
    print(OUTPUT_DIR)
    print("\nDONE.")


if __name__ == "__main__":
    main()
