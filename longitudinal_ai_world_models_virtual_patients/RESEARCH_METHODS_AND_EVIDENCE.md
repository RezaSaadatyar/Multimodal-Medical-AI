# Longitudinal AI, World Models & Virtual Patients: Research Methods and Evidence

MMAI05 | **Status:** Planned; the study scaffold and initial documentation are present. No scientific implementation or experiment has been executed.

This document records the planned scientific design and will be developed alongside the evidence. See the [study README](README.md) for the approved notebook sequence.

## 1. Research Objective and Scope

The study develops the methods represented by 7 planned stages in the approved research programme. Learning prerequisites: MMAI01–04; MIP06/08/09 for image-derived states; MMAI12 UQ. Independent tasks retain their own scientific objectives and evaluation boundaries.

## 2. Data Sources, Cohort and Target Definitions

Candidate sources: OASIS-3/ADNI/OAI or MIMIC longitudinal records subject to access and valid time labels; synthetic known dynamics.

Planned inputs/reference: Repeated patient observations or known synthetic dynamics No cohort has been assembled; eligibility, target semantics, units and access conditions remain to be established. See [data access and storage](../data/README.md).

## 3. Data Preparation and Representations

Preparation will be defined for each actual task, retaining explicit identifiers, relevant time and physical units, pairing, missingness and quality information. Any data-dependent preprocessing is fitted on permitted training data. Temporal leakage, latent collapse, cohort fidelity/privacy and causal extrapolation limits are independent checks.

## 4. Experimental Design and Evaluation

Planned comparisons: Persistence/mixed model/GRU/transformer vs latent world model; empirical resampling vs conditional generation; separate forecast and simulation.

Planned evaluation: Horizon MAE/AUC, C-index, coverage/width, fidelity/diversity, privacy and downstream utility; no causal simulation claim. Independent units, splits, metrics and selection rules will be specified before fitting; independent tasks do not share a protocol merely because their learning stages are adjacent.

## 5. Methods, Models and Configurations

Planned method stages:

- MMAI05.01: Longitudinal Data, Irregular Time Series and Patient-state Representation
- MMAI05.02: Statistical, Recurrent and Transformer-based Temporal Models
- MMAI05.03: Continuous-time Dynamics, State-space Models and Neural ODEs
- MMAI05.04: Normative Modelling, Disease Trajectories and Patient Phenotypes
- MMAI05.05: Prognostic World Models and JEPA-inspired Learning
- MMAI05.06: Virtual Patients, Generative Cohorts and Digital Twins
- MMAI05.07: In-silico Simulation, Prognostic Uncertainty and Longitudinal Evaluation

All trainable deep learning will use PyTorch. Classical and statistical methods will use suitable native libraries. Model settings, exact dependencies and resource requirements are not yet selected or tested.

## 6. Results and Comparative Analysis

No scientific results or comparisons have been produced.

## 7. Robustness, Uncertainty and Additional Analyses

No robustness or uncertainty analyses have been executed. Relevant analyses will be specified for the task and evaluated on appropriate independent data; no claim of reliability is made.

## 8. Current Outputs and Reproducibility

The [notebook](code/notebooks/), [source](code/src/), [figure](images/) and [output](output/) directories currently contain only directory markers. Future stage outputs will have explicit producer-prefixed filenames and compatible downstream consumers. Restricted artefacts remain in permitted local storage. Code revision, data version and configuration will be recorded for actual runs.

## 9. Discussion, Limitations and Future Work

Temporal leakage, latent collapse, cohort fidelity/privacy and causal extrapolation limits are independent checks. Dataset feasibility, resource limits, evaluation evidence and supported claims remain open until the relevant experiments are implemented and assessed. No clinical deployment or generalisation is established.
