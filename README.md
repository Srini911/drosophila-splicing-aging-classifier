# Predicting Late-Life Sex-Associated Alternative Splicing

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25206611.svg)](https://doi.org/10.5281/zenodo.25206611)


Gene-level classification of late-life sex-associated alternative
splicing from early-life splicing characteristics in Drosophila
melanogaster.

## Research Question

Can early-life alternative splicing measurements predict whether
a gene exhibits detectable sex-associated alternative splicing
during late life?

## Dataset

- Source: NCBI GEO GSE303472
- Organism: Drosophila melanogaster
- Tissue: Whole head
- RNA-seq runs: 51
- Original age groups: 11
- Early ages: 5, 7, 14, 21 and 28 days
- Late ages: 49, 56, 63 and 70 days
- Final dataset: 1,411 genes
- Input features: 11
- Classification: Binary

## Methodology

RNA sequencing data were processed using SRA Toolkit, fastp,
STAR, SAMtools and rMATS.

Technical sequencing replicates were consolidated before
alternative splicing analysis. The machine learning dataset
was constructed from rMATS JCEC event tables using
replicate-level quality filtering, coordinate-based event
identification and gene-level feature aggregation.

Only early-life measurements were used as predictors.
Late-life measurements defined the classification labels
and gene eligibility.

### Feature Engineering

| Feature | Description |
|---|---|
| Male_Mean_PSI | Mean male inclusion level |
| Female_Mean_PSI | Mean female inclusion level |
| Mean_Absolute_Delta_PSI | Mean absolute sex-associated PSI difference |
| Male_PSI_SD | Standard deviation of male PSI |
| Female_PSI_SD | Standard deviation of female PSI |
| Delta_PSI_SD | Standard deviation of signed delta PSI |
| SE_Count | Skipped exon count |
| A3SS_Count | Alternative 3-prime splice site count |
| A5SS_Count | Alternative 5-prime splice site count |
| MXE_Count | Mutually exclusive exon count |
| RI_Count | Retained intron count |

### Classification Labels

Positive genes contain at least one quality-supported late-life
splicing event satisfying FDR < 0.05 and absolute delta PSI >= 0.10.

Negative genes have no detected late-life event satisfying both
significance criteria.

Genes with ambiguous outcomes were excluded.

### Dataset Partitioning

| Partition | Genes | Negative | Positive |
|---|---:|---:|---:|
| Training | 846 | 667 | 179 |
| Validation | 282 | 222 | 60 |
| Test | 283 | 223 | 60 |
| Total | 1411 | 1112 | 299 |

Stratified random sampling was performed using random state 42.
Gene identifiers are disjoint across all three partitions.

### Machine Learning

- Logistic Regression
- Linear Support Vector Machine
- L2 regularization
- Feature standardization
- Balanced class weighting
- Validation-based hyperparameter selection
- PSI-only and event-count-only feature comparisons
- Principal Component Analysis
- Learning curve analysis
- Post-classification error analysis

## Final Test Results

| Metric | Logistic Regression | Linear SVM |
|---|---:|---:|
| Accuracy | 0.7491 | 0.7491 |
| Balanced Accuracy | 0.6885 | 0.7068 |
| Precision | 0.4321 | 0.4368 |
| Recall | 0.5833 | 0.6333 |
| F1-score | 0.4965 | 0.5170 |
| ROC-AUC | 0.7667 | 0.7795 |
| Average Precision | 0.5130 | 0.5205 |

### Selected Hyperparameters

| Model | Penalty | C | Class Weight |
|---|---|---:|---|
| Logistic Regression | L2 | 1.0 | Balanced |
| Linear SVM | L2 | 0.01 | Balanced |

## Results

### Feature Correlation

![Feature correlation](figures/feature_correlation.png)

### Regularization

![Logistic regression](figures/lr_regularization.png)

![Linear SVM](figures/svm_regularization.png)

### Learning Curves

![Learning curves](figures/combined_learning_curves.png)

### ROC Curves

![ROC curves](figures/roc_curve.png)

### Confusion Matrices

![Confusion matrices](figures/confusion_matrices.png)

### Misclassification Analysis

![Shared and distinct errors](figures/misclassified_venn.png)

Both classifiers misclassified 71 test genes, including 68
shared errors and three model-specific errors per classifier.

## Repository Structure

    data/          rMATS inputs and gene-level datasets
    scripts/       Data preparation, training and evaluation
    results/       Experimental results and predictions
    figures/       Scientific visualizations
    models/        Serialized trained classifiers

## Installation

The original machine learning environment used Python 3.12.16.

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

## Reproducing the Machine Learning Experiments

Run the following commands from the repository root,
preferably in a separate working copy to preserve the
archived experimental results.

    python scripts/01_prepare_data.py
    python scripts/02_split_data.py
    python scripts/03_data_analysis.py
    python scripts/04_train_models.py
    python scripts/05_learning_curves.py
    python scripts/06_evaluate_models.py
    python scripts/07_error_analysis.py

The repository retains the processed rMATS inputs, generated
datasets, experimental results and trained models.

The upstream RNA-seq processing workflow and raw sequencing
files are not included in this repository.

## Limitations

The classification labels represent detectable differential
splicing rather than definitive biological ground truth.

Gene eligibility depends on measurement availability across
early and late ages. Consequently, the study represents
retrospective gene-level classification.

Event abundance, sequencing coverage and gene characteristics
may influence detectability. Independent biological validation
and complete fresh-environment reproduction have not been
performed.

## References

1. NCBI GEO GSE303472:
   https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE303472

2. Systems genetics of lifespan and senescence in Drosophila
   melanogaster. BMC Biology (2025).
   https://doi.org/10.1186/s12915-025-02485-4

3. Shen et al. rMATS: Robust and flexible detection of
   differential alternative splicing from replicate RNA-Seq data.
   PNAS (2014).
   https://doi.org/10.1073/pnas.1419161111

## Author

Srinivas Amla
University of Massachusetts Boston
December 2026
