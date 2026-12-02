# Medical RAG, Knowledge Graphs & Evidence-grounded AI

MMAI09 | Presented by Reza Saadatyar (2026).

**Status:** Planned; the study scaffold and initial documentation are present. No scientific implementation or experiment has been executed.

[Research Methods and Evidence](RESEARCH_METHODS_AND_EVIDENCE.md) · [Programme overview](../README.md)

## 1. Dataset and Experimental Protocol

Candidate data: PubMed/PMC permitted corpus, UMLS/licensed vocabularies, BioRED/BC5CDR, controlled patient documents, PrimeKG as reference.

Planned evaluation: Recall@K/MRR/nDCG, entity/relation F1, source support, unsupported-claim rate, provenance completeness. Source releases, access, eligibility, analytical units and split design will be confirmed before the relevant experiments.

## 2. Experimental Programme

The approved learning sequence comprises 7 planned notebooks. These are planned filenames, not existing notebook links.

| ID | Scientific title | Planned filename (under `code/notebooks/`) |
| --- | --- | --- |
| MMAI09.01 | Information Retrieval and Biomedical Knowledge Foundations | `01_information_retrieval_biomedical_knowledge.ipynb` |
| MMAI09.02 | Sparse, Dense and Hybrid Medical Retrieval | `02_sparse_dense_hybrid_medical_retrieval.ipynb` |
| MMAI09.03 | Medical RAG Architectures, Reranking and Context Management | `03_medical_rag_reranking_context_management.ipynb` |
| MMAI09.04 | Biomedical Named Entity Recognition, Linking and Relation Extraction | `04_biomedical_ner_linking_relation_extraction.ipynb` |
| MMAI09.05 | Biomedical and Patient-level Knowledge Graphs | `05_biomedical_patient_knowledge_graphs.ipynb` |
| MMAI09.06 | GraphRAG, Knowledge Graph Embeddings and Evidence Integration | `06_graphrag_kg_embeddings_evidence_integration.ipynb` |
| MMAI09.07 | Retrieval, Groundedness, Provenance and Evidence Verification | `07_retrieval_groundedness_provenance_verification.ipynb` |

## 3. Main Results

No results have been generated. No performance or clinical claims are supported by the scaffold.

## 4. Running and Reviewing the Study

Begin with the [companion scientific document](RESEARCH_METHODS_AND_EVIDENCE.md) and [data guidance](../data/README.md). Learning prerequisites: MMAI01/07; MMAI03 retrieval optional.

Development will use Google Colab or VS Code connected to Colab, the shared setup and PyTorch for trainable deep learning. The sequence is a learning roadmap; only compatible required artefacts become computational dependencies. There are no runnable notebooks yet.

## 5. Files and Saved Outputs

| Location | Purpose and current availability |
| --- | --- |
| [code/notebooks/](code/notebooks/) | Reserved for planned notebooks |
| [code/src/](code/src/) | Reserved for reusable study code |
| [images/](images/) | Reserved for explanatory figures |
| [output/](output/) | Reserved for current stage outputs |
| [RESEARCH_METHODS_AND_EVIDENCE.md](RESEARCH_METHODS_AND_EVIDENCE.md) | Planned scientific scope and future evidence |

No scientific outputs or datasets are distributed.

## 6. Interpretation and Scope

Score retrieval separately from claim support and link prediction; preserve evidence spans and timestamps. The study is intended for education and research; feasibility and claims depend on actual data, methods and evaluation.
