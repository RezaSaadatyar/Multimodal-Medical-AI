# Multimodal Clinical Prediction & Decision Modelling: Research Methods and Evidence

MMAI04 | **Status:** Planned; the study scaffold and initial documentation are present. No scientific implementation or experiment has been executed.

This document records the planned scientific design and will be developed alongside the evidence. See the [study README](README.md) for the approved notebook sequence.

## 1. Research Objective and Scope

The study develops the methods represented by 7 planned stages in the approved research programme. Learning prerequisites: MMAI01–03; MMAI12 for causal/UQ methods. Independent tasks retain their own scientific objectives and evaluation boundaries.

## 2. Data Sources, Cohort and Target Definitions

Candidate sources: MIMIC-IV/ED/ECG/CXR authorised time-bounded cohort; TCGA/GDC or trial/RT data only with compatible endpoints; synthetic cost scenarios.

Planned inputs/reference: Governed pre-index predictors with clear endpoint and censoring No cohort has been assembled; eligibility, target semantics, units and access conditions remain to be established. See [data access and storage](../data/README.md).

## 3. Data Preparation and Representations

Preparation will be defined for each actual task, retaining explicit identifiers, relevant time and physical units, pairing, missingness and quality information. Any data-dependent preprocessing is fitted on permitted training data. Use a frozen outcome-specific test, class-aware metrics and calibrated deferral; treatment effect is a separate estimand.

## 4. Experimental Design and Evaluation

Planned comparisons: Clinical-only/image-only/other unimodal vs fusion; single vs multi-outcome; fixed vs adaptive acquisition.

Planned evaluation: AUROC/AUPRC, minority recall, C-index, horizon calibration, risk-cost, negative transfer and external evaluation. Independent units, splits, metrics and selection rules will be specified before fitting; independent tasks do not share a protocol merely because their learning stages are adjacent.

## 5. Methods, Models and Configurations

Planned method stages:

- MMAI04.01: Clinical Prediction Foundations, Targets and Experimental Protocols
- MMAI04.02: Classical Clinical Risk Models and Statistical Baselines
- MMAI04.03: Multimodal Diagnosis and Deep Clinical Prediction
- MMAI04.04: Survival Analysis, Prognosis and Time-to-event Modelling
- MMAI04.05: Multi-task Learning and Multi-outcome Clinical Transformers
- MMAI04.06: Active Feature Acquisition and Cost-aware Decision Modelling
- MMAI04.07: Clinical Prediction Benchmarking, Calibration and Outcome Evaluation

All trainable deep learning will use PyTorch. Classical and statistical methods will use suitable native libraries. Model settings, exact dependencies and resource requirements are not yet selected or tested.

## 6. Results and Comparative Analysis

No scientific results or comparisons have been produced.

## 7. Robustness, Uncertainty and Additional Analyses

No robustness or uncertainty analyses have been executed. Relevant analyses will be specified for the task and evaluated on appropriate independent data; no claim of reliability is made.

## 8. Current Outputs and Reproducibility

The [notebook](code/notebooks/), [source](code/src/), [figure](images/) and [output](output/) directories currently contain only directory markers. Future stage outputs will have explicit producer-prefixed filenames and compatible downstream consumers. Restricted artefacts remain in permitted local storage. Code revision, data version and configuration will be recorded for actual runs.

## 9. Discussion, Limitations and Future Work

Use a frozen outcome-specific test, class-aware metrics and calibrated deferral; treatment effect is a separate estimand. Dataset feasibility, resource limits, evaluation evidence and supported claims remain open until the relevant experiments are implemented and assessed. No clinical deployment or generalisation is established.
