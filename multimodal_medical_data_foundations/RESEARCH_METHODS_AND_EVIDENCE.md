# Multimodal Medical Data Foundations: Research Methods and Evidence

MMAI01 | **Status:** Planned; the study scaffold and initial documentation are present. No scientific implementation or experiment has been executed.

This document records the planned scientific design and will be developed alongside the evidence. See the [study README](README.md) for the approved notebook sequence.

## 1. Research Objective and Scope

The study develops the methods represented by 6 planned stages in the approved research programme. Learning prerequisites: None; teach Python, data and probability from zero. Independent tasks retain their own scientific objectives and evaluation boundaries.

## 2. Data Sources, Cohort and Target Definitions

Candidate sources: Synthetic relational tables; MIMIC-IV/ED/CXR/ECG only with approved access and verified linkage; HEST-1k for specimen/spot schemas.

Planned inputs/reference: Synthetic tables or authorised genuinely linked patient, visit and specimen records No cohort has been assembled; eligibility, target semantics, units and access conditions remain to be established. See [data access and storage](../data/README.md).

## 3. Data Preparation and Representations

Preparation will be defined for each actual task, retaining explicit identifiers, relevant time and physical units, pairing, missingness and quality information. Any data-dependent preprocessing is fitted on permitted training data. Never manufacture cross-dataset patient pairs or reuse restricted identifiers in public artefacts.

## 4. Experimental Design and Evaluation

Planned comparisons: Known joins and time-boundary tests; missingness, duplicates, inconsistent IDs, grouped splits and post-index exclusions.

Planned evaluation: Integrity, missingness, time eligibility, duplicate/overlap audits and QC. Independent units, splits, metrics and selection rules will be specified before fitting; independent tasks do not share a protocol merely because their learning stages are adjacent.

## 5. Methods, Models and Configurations

Planned method stages:

- MMAI01.01: Mathematical, Statistical and Computational Foundations of Multimodal AI
- MMAI01.02: Biomedical Modalities, Measurement Principles and Data Representation
- MMAI01.03: Clinical Data Engineering, SQL, Electronic Health Records and Medical Text
- MMAI01.04: Imaging, Physiological Signals and Molecular Data Preparation
- MMAI01.05: Patient-level Linkage, Temporal Alignment and Missing Data
- MMAI01.06: Multimodal Cohort Construction, Data Governance and Reproducibility

All trainable deep learning will use PyTorch. Classical and statistical methods will use suitable native libraries. Model settings, exact dependencies and resource requirements are not yet selected or tested.

## 6. Results and Comparative Analysis

No scientific results or comparisons have been produced.

## 7. Robustness, Uncertainty and Additional Analyses

No robustness or uncertainty analyses have been executed. Relevant analyses will be specified for the task and evaluated on appropriate independent data; no claim of reliability is made.

## 8. Current Outputs and Reproducibility

The [notebook](code/notebooks/), [source](code/src/), [figure](images/) and [output](output/) directories currently contain only directory markers. Future stage outputs will have explicit producer-prefixed filenames and compatible downstream consumers. Restricted artefacts remain in permitted local storage. Code revision, data version and configuration will be recorded for actual runs.

## 9. Discussion, Limitations and Future Work

Never manufacture cross-dataset patient pairs or reuse restricted identifiers in public artefacts. Dataset feasibility, resource limits, evaluation evidence and supported claims remain open until the relevant experiments are implemented and assessed. No clinical deployment or generalisation is established.
