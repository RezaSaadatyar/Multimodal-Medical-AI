# Medical Natural Language Processing & Large Language Models: Research Methods and Evidence

MMAI07 | **Status:** Planned; the study scaffold and initial documentation are present. No scientific implementation or experiment has been executed.

This document records the planned scientific design and will be developed alongside the evidence. See the [study README](README.md) for the approved notebook sequence.

## 1. Research Objective and Scope

The study develops the methods represented by 6 planned stages in the approved research programme. Learning prerequisites: MMAI01/02; MMAI09 uses language outputs. Independent tasks retain their own scientific objectives and evaluation boundaries.

## 2. Data Sources, Cohort and Target Definitions

Candidate sources: Publicly licensed biomedical corpora, suitable medical QA/instructions, authorised notes; synthetic cases for negation and time.

Planned inputs/reference: Licensed biomedical texts and task-specific instruction/annotation sets No cohort has been assembled; eligibility, target semantics, units and access conditions remain to be established. See [data access and storage](../data/README.md).

## 3. Data Preparation and Representations

Preparation will be defined for each actual task, retaining explicit identifiers, relevant time and physical units, pairing, missingness and quality information. Any data-dependent preprocessing is fitted on permitted training data. Evaluate facts, negation and time context; generated explanations do not prove model reasoning.

## 4. Experimental Design and Evaluation

Planned comparisons: Classical text baseline vs biomedical encoder/LLM; prompt-only vs SFT/PEFT/QLoRA with matched evaluation.

Planned evaluation: Task F1/accuracy, perplexity where meaningful, factual support, calibration, memory/latency; no faithful reasoning claims. Independent units, splits, metrics and selection rules will be specified before fitting; independent tasks do not share a protocol merely because their learning stages are adjacent.

## 5. Methods, Models and Configurations

Planned method stages:

- MMAI07.01: Natural Language Processing, Tokenisation and Text Representations
- MMAI07.02: Attention, Transformer Architecture and Language Modelling
- MMAI07.03: Large Language Models and Biomedical Language Intelligence
- MMAI07.04: Medical Instruction Data, Prompt Design and Supervised Fine-tuning
- MMAI07.05: PEFT, LoRA, QLoRA, Quantisation and Model Adaptation
- MMAI07.06: Medical LLM Evaluation, Clinical NLP and Generative Reliability

All trainable deep learning will use PyTorch. Classical and statistical methods will use suitable native libraries. Model settings, exact dependencies and resource requirements are not yet selected or tested.

## 6. Results and Comparative Analysis

No scientific results or comparisons have been produced.

## 7. Robustness, Uncertainty and Additional Analyses

No robustness or uncertainty analyses have been executed. Relevant analyses will be specified for the task and evaluated on appropriate independent data; no claim of reliability is made.

## 8. Current Outputs and Reproducibility

The [notebook](code/notebooks/), [source](code/src/), [figure](images/) and [output](output/) directories currently contain only directory markers. Future stage outputs will have explicit producer-prefixed filenames and compatible downstream consumers. Restricted artefacts remain in permitted local storage. Code revision, data version and configuration will be recorded for actual runs.

## 9. Discussion, Limitations and Future Work

Evaluate facts, negation and time context; generated explanations do not prove model reasoning. Dataset feasibility, resource limits, evaluation evidence and supported claims remain open until the relevant experiments are implemented and assessed. No clinical deployment or generalisation is established.
