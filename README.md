# PreDSLpmo_v2
Lytic polysaccharide monooxygenases (LPMOs) are redox enzymes in the oxidative cleavage of recalcitrant polysaccharides, facilitating efficient biomass deconstruction for biofuel production. While computational annotation tools have accelerated LPMO discovery, the existing model is limited to the AA9 and AA10 families, leaving the broader diversity of LPMOs underexplored. In this study, we present an improved machine learning framework designed for classifying and annotating LPMOs across the eight families (AA9, AA10, AA11, AA13, AA14, AA15, AA16, and AA17). We curated a high-quality dataset by integrating sequences from GenBank, Joint Genome Institute, and the CAZy database, followed by data cleaning and redundancy reduction using CD-HIT, consisting of 33691 LPMO sequences. Feature extraction was performed using both Python (iFeature) and R-based pipelines, generating over 13,526 descriptors per sequence to capture compositional, physicochemical, and structural properties. Ensemble feature selection was used to identify the significant features for both binary and multiclass classification. An independent dataset was used to estimate the trained models’ performance. To address data imbalance, we maintained a 1:1 ratio for all positive and negative sets during both training and validation. A range of machine learning models were systematically trained and evaluated. The multiclass Bi-LSTM model demonstrated higher accuracy, robustness, and generalizability, outperforming traditional approaches. We compared the performance with dbCAN3, a CAZyme predictor. The final model was deployed as a user-friendly web server (https://predlpmo.in), enabling high-throughput, sequence-based functional annotation of LPMOs for the research community. This work bridges a	 critical gap in LPMO annotation, providing a scalable and reliable solution for enzyme discovery in bioenergy and industrial biotechnology.

## Web server

https://predlpmo.in

## Run predictions locally

```bash
git clone https://github.com/raghuyennamalli/PreDSLpmo_v2.git
```

After cloning, you will find the standalone prediction tool in the `PreDSLpmo_v2_Setup` folder. 

### Option 1: conda (recommended)

```bash
conda env create -f PreDSLpmo_env.yml
conda activate preDSLpmo
```

### Option 2: pip

Requires Python 3.11.

```bash
pip install -r requirements.txt
```

## Usage

From inside the `PreDSLpmo_v2_Setup` folder:

```bash
python PreDSLpmo_v2.py <input.fasta> <output.csv>
```

Example:

```bash
python PreDSLpmo_v2.py sample.fasta results.csv
```

### Input

A protein FASTA file with one or more sequences. The first word of each header line is used as the sequence ID. 

```
>WP_180221276.1 phosphotransferase, partial [Streptomyces sp. UH6]
EFARWARRTAARRLDALPEVAALLEQLPPELTAQVVHGDLASPNLLMRGREVAAVVDFRPPGHRSAAWELGRIVLDPRTV
LARPDAWITGLATALSAYRAANPALPLDDLLAVPRVAVGNQACSVYPLSEPLDRPGAVTPALEAYGRARHRSVAVLRERL
DEAEEVLRSLLTPGDDAGRRPTGPPPPSGLAAPPSHRH
>WP_180221277.1 lytic polysaccharide monooxygenase [Streptomyces sp. UH6]
MRKRTKLYAASVGLATAGAMVLSTGGASGHGYTDLPVSRQKLCQNGSVTNCGSIQWEPQSVEGLKGFPAAGPADGDICSA
GHSTFNQLDQPKTPSGAAWPATKVTSGQSYTFRWQFTARHSTTDFRYYITKPGWNQNHALARSDLNLTPFLTVPYNNQQP
PQTLSHSGTLPGGLSGRHVIVAVWTVADTANAFYACSDVTF
```

### Output

A CSV file with one row per sequence:

| Column             | Description                                        |
|--------------------|----------------------------------------------------|
| `Header`           | Sequence ID from the FASTA header                  |
| `Predicted_Class`  | Predicted class number (0 to 8)                    |
| `Predicted_Family` | Predicted LPMO family, or `Non LPMO`               |
| `Confidence`       | Model probability for the predicted class (0 to 1) |
