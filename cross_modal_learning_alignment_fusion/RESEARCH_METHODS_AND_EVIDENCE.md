# Cross-modal Learning, Alignment & Fusion: Research Methods and Evidence

MMAI03 | **Status:** Planned; the study scaffold and initial documentation are present. No scientific implementation or experiment has been executed.

This document records the planned scientific design and will be developed alongside the evidence. See the [study README](README.md) for the approved notebook sequence.

## 1. Research Objective and Scope

The study develops the methods represented by 6 planned stages in the approved research programme. Learning prerequisites: MMAI01/02; MMAI06 specialised spatial tasks. Independent tasks retain their own scientific objectives and evaluation boundaries.

## 2. Data Sources, Cohort and Target Definitions

Candidate sources: Matched image/report (MIMIC-CXR with access), genuine ECG/clinical cohort, HEST-1k matched spots; synthetic pair controls.

Planned inputs/reference: Genuinely paired modalities and matched/shuffled controls No cohort has been assembled; eligibility, target semantics, units and access conditions remain to be established. See [data access and storage](../data/README.md).

## 3. Data Preparation and Representations

Preparation will be defined for each actual task, retaining explicit identifiers, relevant time and physical units, pairing, missingness and quality information. Any data-dependent preprocessing is fitted on permitted training data. Ensure no same-patient leakage in retrieval; missing modalities and graph construction are evaluated explicitly.

## 4. Experimental Design and Evaluation

Planned comparisons: CCA/simple projection vs contrastive learning; unimodal vs early/intermediate/late/gated fusion on same cohort; modality ablations.

Planned evaluation: Recall@K, matching accuracy, fusion incremental performance, calibration, wrong-pair and modality ablation. Independent units, splits, metrics and selection rules will be specified before fitting; independent tasks do not share a protocol merely because their learning stages are adjacent.

## 5. Methods, Models and Configurations

Planned method stages:

- MMAI03.01: Cross-modal Learning Foundations and Paired Data Representation
- MMAI03.02: Contrastive Learning, Joint Embeddings and Cross-modal Alignment
- MMAI03.03: Multimodal Retrieval and Cross-modal Matching
- MMAI03.04: Early, Intermediate and Late Fusion Architectures
- MMAI03.05: Attention, Gated Fusion, Graph Networks and Multiple Kernel Learning
- MMAI03.06: Missing-modalities, Adaptive Fusion and Comparative Evaluation

All trainable deep learning will use PyTorch. Classical and statistical methods will use suitable native libraries. Model settings, exact dependencies and resource requirements are not yet selected or tested.

## 6. Results and Comparative Analysis

No scientific results or comparisons have been produced.

## 7. Robustness, Uncertainty and Additional Analyses

No robustness or uncertainty analyses have been executed. Relevant analyses will be specified for the task and evaluated on appropriate independent data; no claim of reliability is made.

## 8. Current Outputs and Reproducibility

The [notebook](code/notebooks/), [source](code/src/), [figure](images/) and [output](output/) directories currently contain only directory markers. Future stage outputs will have explicit producer-prefixed filenames and compatible downstream consumers. Restricted artefacts remain in permitted local storage. Code revision, data version and configuration will be recorded for actual runs.

## 9. Discussion, Limitations and Future Work

Ensure no same-patient leakage in retrieval; missing modalities and graph construction are evaluated explicitly. Dataset feasibility, resource limits, evaluation evidence and supported claims remain open until the relevant experiments are implemented and assessed. No clinical deployment or generalisation is established.
