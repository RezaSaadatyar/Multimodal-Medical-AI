# Medical RAG, Knowledge Graphs & Evidence-grounded AI: Research Methods and Evidence

MMAI09 | **Status:** Planned; the study scaffold and initial documentation are present. No scientific implementation or experiment has been executed.

This document records the planned scientific design and will be developed alongside the evidence. See the [study README](README.md) for the approved notebook sequence.

## 1. Research Objective and Scope

The study develops the methods represented by 7 planned stages in the approved research programme. Learning prerequisites: MMAI01/07; MMAI03 retrieval optional. Independent tasks retain their own scientific objectives and evaluation boundaries.

## 2. Data Sources, Cohort and Target Definitions

Candidate sources: PubMed/PMC permitted corpus, UMLS/licensed vocabularies, BioRED/BC5CDR, controlled patient documents, PrimeKG as reference.

Planned inputs/reference: Versioned medical evidence corpus, gold retrieval queries and graph facts No cohort has been assembled; eligibility, target semantics, units and access conditions remain to be established. See [data access and storage](../data/README.md).

## 3. Data Preparation and Representations

Preparation will be defined for each actual task, retaining explicit identifiers, relevant time and physical units, pairing, missingness and quality information. Any data-dependent preprocessing is fitted on permitted training data. Score retrieval separately from claim support and link prediction; preserve evidence spans and timestamps.

## 4. Experimental Design and Evaluation

Planned comparisons: BM25 vs dense/hybrid; no retrieval vs RAG; text graph vs GraphRAG; schema-based extraction and human/reference annotations.

Planned evaluation: Recall@K/MRR/nDCG, entity/relation F1, source support, unsupported-claim rate, provenance completeness. Independent units, splits, metrics and selection rules will be specified before fitting; independent tasks do not share a protocol merely because their learning stages are adjacent.

## 5. Methods, Models and Configurations

Planned method stages:

- MMAI09.01: Information Retrieval and Biomedical Knowledge Foundations
- MMAI09.02: Sparse, Dense and Hybrid Medical Retrieval
- MMAI09.03: Medical RAG Architectures, Reranking and Context Management
- MMAI09.04: Biomedical Named Entity Recognition, Linking and Relation Extraction
- MMAI09.05: Biomedical and Patient-level Knowledge Graphs
- MMAI09.06: GraphRAG, Knowledge Graph Embeddings and Evidence Integration
- MMAI09.07: Retrieval, Groundedness, Provenance and Evidence Verification

All trainable deep learning will use PyTorch. Classical and statistical methods will use suitable native libraries. Model settings, exact dependencies and resource requirements are not yet selected or tested.

## 6. Results and Comparative Analysis

No scientific results or comparisons have been produced.

## 7. Robustness, Uncertainty and Additional Analyses

No robustness or uncertainty analyses have been executed. Relevant analyses will be specified for the task and evaluated on appropriate independent data; no claim of reliability is made.

## 8. Current Outputs and Reproducibility

The [notebook](code/notebooks/), [source](code/src/), [figure](images/) and [output](output/) directories currently contain only directory markers. Future stage outputs will have explicit producer-prefixed filenames and compatible downstream consumers. Restricted artefacts remain in permitted local storage. Code revision, data version and configuration will be recorded for actual runs.

## 9. Discussion, Limitations and Future Work

Score retrieval separately from claim support and link prediction; preserve evidence spans and timestamps. Dataset feasibility, resource limits, evaluation evidence and supported claims remain open until the relevant experiments are implemented and assessed. No clinical deployment or generalisation is established.
