# A Curated Dataset of Lytic Polysaccharide Monooxygenase and non-LPMO Sequences for Classification
Lytic Polysaccharide Monooxygenases (LPMOs) are copper-dependent enzymes that catalyze the oxidative cleavage of crystalline polysaccharides such as cellulose and chitin. We present a rigorously curated dataset of LPMO and non-LPMO protein sequences to support the development and benchmarking of computational enzyme classification tools. The dataset encompasses eight LPMO families (AA9, AA10, AA11, AA13, AA14, AA15, AA16, AA17) and nine non-LPMO families (AA1, AA2, AA3, AA4, AA5, AA6, AA7, AA8, AA12), each annotated with Enzyme Commission numbers to facilitate downstream functional analysis. Sequence identifiers were sourced from the CAZy database, and corresponding sequences were extracted from GenBank and the Joint Genome Institute using automated batch accession retrieval and organism-specific downloads. Comprehensive preprocessing included the removal of redundant entries, exclusion of sequences with ambiguous residues, and filtering of partial sequences. Redundancy was further minimized using CD-HIT at a 70% sequence identity threshold, resulting in a balanced, high-quality dataset suitable for machine learning model training, functional annotation, and high-throughput enzyme classification.

The dataset is organized into the following folders:

- **Model_Dataset:** Contains the following subfolders:
  - **Training_Set:** Contains LPMO and non-LPMO sequences used to train the PreDSLpmo v2.0 model.
  - **Validation_Set:** Contains LPMO and non-LPMO sequences used for model validation and performance assessment.
  - **Independent_Set:** Contains an independent collection of LPMO and non-LPMO sequences, separate from the training and validation datasets, used to evaluate the generalization performance of PreDSLpmo v2.0

- **Positive_Dataset:** Contains curated LPMO sequences belonging to the eight target LPMO families. 
- **Negative_Dataset:** Contains curated non-LPMO sequences representing the nine selected non-LPMO auxiliary activity families.

In Positive_Dataset and Negative_Dataset, there are four fasta file sets for each family: (i) cleaned, which contain the cleaned FASTA files (e.g., AA9_combined_cleaned.fasta), (ii) cleaned_AA_multidomain_filtered, containing sequences where proteins with multiple AA family domains were removed (e.g., AA9_combined_cleaned_filtered.fasta), (iii) CD-HIT, containing redundancy-reduced sequences generated using CD-HIT (e.g., AA9_combined_cdhit.fasta), and (iv) CD-HIT_AA_multidomain_filtered, containing CD-HIT sequences after removal of proteins with multiple AA family domains (e.g., AA9_combined_cdhit_filtered.fasta).
  
