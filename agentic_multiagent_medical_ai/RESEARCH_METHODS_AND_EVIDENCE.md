# Agentic & Multiagent Medical AI: Research Methods and Evidence

MMAI10 | **Status:** Planned; the study scaffold and initial documentation are present. No scientific implementation or experiment has been executed.

This document records the planned scientific design and will be developed alongside the evidence. See the [study README](README.md) for the approved notebook sequence.

## 1. Research Objective and Scope

The study develops the methods represented by 6 planned stages in the approved research programme. Learning prerequisites: MMAI01/04/07/09; MIP tools; MMAI12 safety checks. Independent tasks retain their own scientific objectives and evaluation boundaries.

## 2. Data Sources, Cohort and Target Definitions

Candidate sources: Synthetic patient cases, mock validated tools, authorised research features, offline surgical context; no patient-facing use.

Planned inputs/reference: Offline research cases and validated mock/specialist tools No cohort has been assembled; eligibility, target semantics, units and access conditions remain to be established. See [data access and storage](../data/README.md).

## 3. Data Preparation and Representations

Preparation will be defined for each actual task, retaining explicit identifiers, relevant time and physical units, pairing, missingness and quality information. Any data-dependent preprocessing is fitted on permitted training data. Check permissions, identity, stop/abstain, tool validity and independent evidence; no patient-facing execution.

## 4. Experimental Design and Evaluation

Planned comparisons: Deterministic, single agent, fixed multiagent and adaptive router on same task/tool budget.

Planned evaluation: Task success, valid calls, wrong-patient/permission violations, latency, evidence completeness, recovery and budget. Independent units, splits, metrics and selection rules will be specified before fitting; independent tasks do not share a protocol merely because their learning stages are adjacent.

## 5. Methods, Models and Configurations

Planned method stages:

- MMAI10.01: Agent Foundations, Planning and Structured Tool Calling
- MMAI10.02: Deterministic Workflows and Single-agent Architectures
- MMAI10.03: Multiagent Systems, Communication and Specialist Agents
- MMAI10.04: Multimodal Medical Tool Integration and Context-aware Agents
- MMAI10.05: Adaptive Orchestration, Dynamic Routing and Secure Delegation
- MMAI10.06: Integrated Medical Agent Evaluation and Failure Recovery

All trainable deep learning will use PyTorch. Classical and statistical methods will use suitable native libraries. Model settings, exact dependencies and resource requirements are not yet selected or tested.

## 6. Results and Comparative Analysis

No scientific results or comparisons have been produced.

## 7. Robustness, Uncertainty and Additional Analyses

No robustness or uncertainty analyses have been executed. Relevant analyses will be specified for the task and evaluated on appropriate independent data; no claim of reliability is made.

## 8. Current Outputs and Reproducibility

The [notebook](code/notebooks/), [source](code/src/), [figure](images/) and [output](output/) directories currently contain only directory markers. Future stage outputs will have explicit producer-prefixed filenames and compatible downstream consumers. Restricted artefacts remain in permitted local storage. Code revision, data version and configuration will be recorded for actual runs.

## 9. Discussion, Limitations and Future Work

Check permissions, identity, stop/abstain, tool validity and independent evidence; no patient-facing execution. Dataset feasibility, resource limits, evaluation evidence and supported claims remain open until the relevant experiments are implemented and assessed. No clinical deployment or generalisation is established.
