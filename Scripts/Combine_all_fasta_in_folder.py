#!/usr/bin/env python3

import os
import glob


def combine_files(file_list, output_path):
    """
    Concatenate a list of FASTA files into one output file.
    """

    total_sequences = 0

    with open(output_path, "w") as out:

        for fasta_file in file_list:

            with open(fasta_file, "r") as f:

                content = f.read()

                # Count sequences in this file
                total_sequences += content.count(">")

                out.write(content)

                # Ensure a newline between files, in case
                # a file doesn't end with one.
                if not content.endswith("\n"):
                    out.write("\n")

    return total_sequences


def main():

    folder_path = input(
        "Enter the folder path containing the .fasta files: "
    ).strip()

    # Allow user to paste path with surrounding quotes
    folder_path = folder_path.strip('"').strip("'")

    if not os.path.isdir(folder_path):
        print(f"ERROR: Folder not found:\n{folder_path}")
        return

    output_name = input(
        "Enter the output file name (e.g. combined_all.fasta): "
    ).strip()

    if not output_name:
        output_name = "combined_all.fasta"

    if not output_name.endswith(".fasta"):
        output_name += ".fasta"


    all_fasta_files = sorted(
        glob.glob(os.path.join(folder_path, "*.fasta"))
    )

    output_path = os.path.join(folder_path, output_name)

    all_fasta_files = [
        f for f in all_fasta_files
        if os.path.abspath(f) != os.path.abspath(output_path)
    ]

    print(f"\nFound {len(all_fasta_files)} .fasta files:")
    for f in all_fasta_files:
        print("   ", os.path.basename(f))

    if not all_fasta_files:
        print("\nNo .fasta files found. Nothing to combine.")
        return


    total_count = combine_files(all_fasta_files, output_path)

    print(f"\nCombined file written:\n{output_path}")
    print(f"Total sequences: {total_count}")

    print("\nDONE.")


if __name__ == "__main__":
    main()
