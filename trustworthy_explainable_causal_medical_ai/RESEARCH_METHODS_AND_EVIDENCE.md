# Trustworthy, Explainable & Causal Medical AI: Research Methods and Evidence

MMAI12 | **Status:** Planned; the study scaffold and initial documentation are present. No scientific implementation or experiment has been executed.

This document records the planned scientific design and will be developed alongside the evidence. See the [study README](README.md) for the approved notebook sequence.

## 1. Research Objective and Scope

The study develops the methods represented by 8 planned stages in the approved research programme. Learning prerequisites: Cross-cutting from MMAI01; use earlier task predictions and agents selectively. Independent tasks retain their own scientific objectives and evaluation boundaries.

## 2. Data Sources, Cohort and Target Definitions

Candidate sources: Synthetic known effects/shortcuts/faults; held-out clinical predictions, calibration sets, small open-weight models and mock tools.

Planned inputs/reference: Held-out predictions, known causal synthetic cohort, small-model activations and mock agent workflows No cohort has been assembled; eligibility, target semantics, units and access conditions remain to be established. See [data access and storage](../data/README.md).

## 3. Data Preparation and Representations

Preparation will be defined for each actual task, retaining explicit identifiers, relevant time and physical units, pairing, missingness and quality information. Any data-dependent preprocessing is fitted on permitted training data. Causal identification, model-internal intervention, factual grounding and formal guarantees are separate evidence categories.

## 4. Experimental Design and Evaluation

Planned comparisons: Calibration/conformal comparison, attribution interventions, known-effect estimator, formal property check and fault-injection tests.

Planned evaluation: Coverage/width, Brier/NLL, subgroup errors, intervention effects, causal recovery/balance, invariant violations and fault detection. Independent units, splits, metrics and selection rules will be specified before fitting; independent tasks do not share a protocol merely because their learning stages are adjacent.

## 5. Methods, Models and Configurations

Planned method stages:

- MMAI12.01: Scientific Evaluation, Statistical Inference and Responsible Medical AI
- MMAI12.02: Calibration, Bayesian Uncertainty and Deep Ensembles
- MMAI12.03: Conformal Prediction, Distribution Shift and Selective Prediction
- MMAI12.04: Explainable AI, Feature Attribution and Counterfactual Evaluation
- MMAI12.05: Mechanistic Interpretability and LLM Explanation Faithfulness
- MMAI12.06: Causal Inference, Confounding and Treatment-effect Estimation
- MMAI12.07: Formal Verification, Temporal Logic and Accountable Agent Safety
- MMAI12.08: Automated Testing, Fault Injection and Integrated Trustworthiness Evaluation

All trainable deep learning will use PyTorch. Classical and statistical methods will use suitable native libraries. Model settings, exact dependencies and resource requirements are not yet selected or tested.

## 6. Results and Comparative Analysis

No scientific results or comparisons have been produced.

## 7. Robustness, Uncertainty and Additional Analyses

No robustness or uncertainty analyses have been executed. Relevant analyses will be specified for the task and evaluated on appropriate independent data; no claim of reliability is made.

## 8. Current Outputs and Reproducibility

The [notebook](code/notebooks/), [source](code/src/), [figure](images/) and [output](output/) directories currently contain only directory markers. Future stage outputs will have explicit producer-prefixed filenames and compatible downstream consumers. Restricted artefacts remain in permitted local storage. Code revision, data version and configuration will be recorded for actual runs.

## 9. Discussion, Limitations and Future Work

Causal identification, model-internal intervention, factual grounding and formal guarantees are separate evidence categories. Dataset feasibility, resource limits, evaluation evidence and supported claims remain open until the relevant experiments are implemented and assessed. No clinical deployment or generalisation is established.
