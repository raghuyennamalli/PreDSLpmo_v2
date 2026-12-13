
import os
import glob

# Main directory
base_dir = "/media/ragothaman/yennamalli/Sweety/LPMO_NEW/New_Version/Cluster_Aware_Spliting_Changed"

# Folders to analyse
folders = ["Positive", "Negative"]


def count_clusters(clstr_file):
    """Count clusters in CD-HIT .clstr file."""
    clusters = 0

    with open(clstr_file, "r") as f:
        for line in f:
            if line.startswith(">Cluster"):
                clusters += 1

    return clusters


def count_fasta_sequences(fasta_file):
    """Count sequences in FASTA file."""
    count = 0

    with open(fasta_file, "r") as f:
        for line in f:
            if line.startswith(">"):
                count += 1

    return count


# Analyse folders
print("=" * 75)
print("CLUSTER AND FASTA SEQUENCE SUMMARY")
print("=" * 75)

total_clusters = 0
total_sequences = 0

for folder in folders:

    folder_path = os.path.join(base_dir, folder)

    print(f"\n{folder.upper()} FOLDER")
    print("-" * 75)

    if not os.path.exists(folder_path):
        print("Folder not found!")
        continue

    # Find all .clstr files
    clstr_files = glob.glob(
        os.path.join(folder_path, "**", "*.clstr"),
        recursive=True
    )

    # Find FASTA files
    fasta_extensions = ["*.fasta", "*.fa", "*.faa", "*.fna"]

    fasta_files = []

    for ext in fasta_extensions:
        fasta_files.extend(
            glob.glob(
                os.path.join(folder_path, "**", ext),
                recursive=True
            )
        )

    folder_clusters = 0
    folder_sequences = 0

    print("\nCLUSTER FILES:")

    for file in clstr_files:
        count = count_clusters(file)
        folder_clusters += count

        print(f"{os.path.relpath(file, folder_path)}: {count} clusters")

    print("\nFASTA FILES:")

    for file in fasta_files:
        count = count_fasta_sequences(file)
        folder_sequences += count

        print(f"{os.path.relpath(file, folder_path)}: {count} sequences")

    print("\nFOLDER SUMMARY:")
    print(f"Total cluster files    : {len(clstr_files)}")
    print(f"Total clusters         : {folder_clusters}")
    print(f"Total FASTA files      : {len(fasta_files)}")
    print(f"Total FASTA sequences  : {folder_sequences}")

    total_clusters += folder_clusters
    total_sequences += folder_sequences


print("\n" + "=" * 75)
print("OVERALL SUMMARY")
print("=" * 75)

print(f"Total clusters         : {total_clusters}")
print(f"Total FASTA sequences  : {total_sequences}")

print("=" * 75)

