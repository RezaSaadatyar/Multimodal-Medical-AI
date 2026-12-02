# Spatial Intelligence & Multimodal Omics: Research Methods and Evidence

MMAI06 | **Status:** Planned; the study scaffold and initial documentation are present. No scientific implementation or experiment has been executed.

This document records the planned scientific design and will be developed alongside the evidence. See the [study README](README.md) for the approved notebook sequence.

## 1. Research Objective and Scope

The study develops the methods represented by 7 planned stages in the approved research programme. Learning prerequisites: MMAI01–03; MIP10 image/region export. Independent tasks retain their own scientific objectives and evaluation boundaries.

## 2. Data Sources, Cohort and Target Definitions

Candidate sources: HEST-1k/Visium, suitable TCGA/GDC, single-cell/paired assay data in V8; validate donor and spatial pairing.

Planned inputs/reference: Matched image regions and measured molecular assays or authorised molecular samples No cohort has been assembled; eligibility, target semantics, units and access conditions remain to be established. See [data access and storage](../data/README.md).

## 3. Data Preparation and Representations

Preparation will be defined for each actual task, retaining explicit identifiers, relevant time and physical units, pairing, missingness and quality information. Any data-dependent preprocessing is fitted on permitted training data. Donor-level split, batch shift, measured-versus-predicted provenance and conditional uncertainty.

## 4. Experimental Design and Evaluation

Planned comparisons: Simple expression baseline vs foundation encoder; image-only, molecular-only and fusion; spatial permutation/wrong-pair controls.

Planned evaluation: Donor-held-out gene prediction, correlation/RMSE, spatial accuracy, cell type, pathway stability and calibration. Independent units, splits, metrics and selection rules will be specified before fitting; independent tasks do not share a protocol merely because their learning stages are adjacent.

## 5. Methods, Models and Configurations

Planned method stages:

- MMAI06.01: Molecular Biology, Genomics and Multi-omics Foundations
- MMAI06.02: Single-cell and Transcriptomic Data Processing
- MMAI06.03: Molecular Embeddings and Biological Foundation Models
- MMAI06.04: Spatial Transcriptomics and Image–Omics Alignment
- MMAI06.05: Cellular Graphs, Tissue Ecosystems and Multimodal Omics Fusion
- MMAI06.06: Virtual Omics and Cross-modal Molecular Prediction
- MMAI06.07: Donor-level Evaluation, Molecular Reliability and Biological Interpretation

All trainable deep learning will use PyTorch. Classical and statistical methods will use suitable native libraries. Model settings, exact dependencies and resource requirements are not yet selected or tested.

## 6. Results and Comparative Analysis

No scientific results or comparisons have been produced.

## 7. Robustness, Uncertainty and Additional Analyses

No robustness or uncertainty analyses have been executed. Relevant analyses will be specified for the task and evaluated on appropriate independent data; no claim of reliability is made.

## 8. Current Outputs and Reproducibility

The [notebook](code/notebooks/), [source](code/src/), [figure](images/) and [output](output/) directories currently contain only directory markers. Future stage outputs will have explicit producer-prefixed filenames and compatible downstream consumers. Restricted artefacts remain in permitted local storage. Code revision, data version and configuration will be recorded for actual runs.

## 9. Discussion, Limitations and Future Work

Donor-level split, batch shift, measured-versus-predicted provenance and conditional uncertainty. Dataset feasibility, resource limits, evaluation evidence and supported claims remain open until the relevant experiments are implemented and assessed. No clinical deployment or generalisation is established.
