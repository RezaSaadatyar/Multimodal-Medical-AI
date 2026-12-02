# Medical Vision-Language Models & Multimodal Generative AI: Research Methods and Evidence

MMAI08 | **Status:** Planned; the study scaffold and initial documentation are present. No scientific implementation or experiment has been executed.

This document records the planned scientific design and will be developed alongside the evidence. See the [study README](README.md) for the approved notebook sequence.

## 1. Research Objective and Scope

The study develops the methods represented by 6 planned stages in the approved research programme. Learning prerequisites: MMAI03/07; MIP11 visual tokens; MMAI09 evidence optional. Independent tasks retain their own scientific objectives and evaluation boundaries.

## 2. Data Sources, Cohort and Target Definitions

Candidate sources: MIMIC-CXR image/report, VQA-RAD/SLAKE, CT-RATE where available/licensed; genuine paired labels only.

Planned inputs/reference: Matched image/text or volumetric reference and labelled question/report tasks No cohort has been assembled; eligibility, target semantics, units and access conditions remain to be established. See [data access and storage](../data/README.md).

## 3. Data Preparation and Representations

Preparation will be defined for each actual task, retaining explicit identifiers, relevant time and physical units, pairing, missingness and quality information. Any data-dependent preprocessing is fitted on permitted training data. Spatial grounding and report factuality require independent reference; do not invent patient observations.

## 4. Experimental Design and Evaluation

Planned comparisons: Image-only/text-only controls; 2D slice pooling vs 3D tokens; frozen vs adapted; wrong-image/phrase tests.

Planned evaluation: Retrieval/VQA accuracy, finding F1, spatial localisation, unsupported claims, fidelity, resource use. Independent units, splits, metrics and selection rules will be specified before fitting; independent tasks do not share a protocol merely because their learning stages are adjacent.

## 5. Methods, Models and Configurations

Planned method stages:

- MMAI08.01: Vision-Language Foundations and Multimodal Tokenisation
- MMAI08.02: Visual Projectors, Cross-attention and Multimodal LLM Architectures
- MMAI08.03: Medical VLM Adaptation and Multimodal Instruction Tuning
- MMAI08.04: Three-dimensional VLMs, Anatomical Grounding and Spatial Intelligence
- MMAI08.05: Medical VQA, Report Generation and Multimodal Generative Models
- MMAI08.06: Groundedness, Hallucination, Generative Fidelity and VLM Benchmarking

All trainable deep learning will use PyTorch. Classical and statistical methods will use suitable native libraries. Model settings, exact dependencies and resource requirements are not yet selected or tested.

## 6. Results and Comparative Analysis

No scientific results or comparisons have been produced.

## 7. Robustness, Uncertainty and Additional Analyses

No robustness or uncertainty analyses have been executed. Relevant analyses will be specified for the task and evaluated on appropriate independent data; no claim of reliability is made.

## 8. Current Outputs and Reproducibility

The [notebook](code/notebooks/), [source](code/src/), [figure](images/) and [output](output/) directories currently contain only directory markers. Future stage outputs will have explicit producer-prefixed filenames and compatible downstream consumers. Restricted artefacts remain in permitted local storage. Code revision, data version and configuration will be recorded for actual runs.

## 9. Discussion, Limitations and Future Work

Spatial grounding and report factuality require independent reference; do not invent patient observations. Dataset feasibility, resource limits, evaluation evidence and supported claims remain open until the relevant experiments are implemented and assessed. No clinical deployment or generalisation is established.
