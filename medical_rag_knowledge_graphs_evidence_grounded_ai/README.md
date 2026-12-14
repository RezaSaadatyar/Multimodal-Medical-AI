# Medical RAG, Knowledge Graphs & Evidence-grounded AI

MMAI09 | Presented by Reza Saadatyar (2026).

**Status:** Seven notebooks with revised experiment structure, teaching figures and evidence checks. Full execution, optional biomedical-source and pretrained-model integration, and scientific validation are pending. No experimental results are reported.

[Research Methods and Evidence](RESEARCH_METHODS_AND_EVIDENCE.md) · [Programme overview](../README.md)

![MMAI09 programme overview](images/00_mmai09_overview.svg)

## 1. Dataset and Experimental Protocol

The default route uses explicitly fictional evidence, independent topic-grouped queries and labelled annotation cases. No real patient is represented. Retrieval uses a fixed public index with corpus statistics fitted on the earliest query-time snapshot and query-specific availability filtering; query labels are not used for fitting. The synthetic graph-link task is a separate transductive benchmark. The synthetic patient-event demonstration is independent of both.

Optional paths accept authorised biomedical documents and passage judgements, local BioRED/BC5CDR-format annotations and a local PrimeKG reference sample. They require actual release, permission and schema verification. No third-party dataset is distributed or automatically downloaded. See the [scientific document](RESEARCH_METHODS_AND_EVIDENCE.md) and [data guide](../data/README.md).

## 2. Experimental Programme

| Notebook | Scientific title | Required upstream stages | Implementation |
| --- | --- | --- | --- |
| 01 | [Information Retrieval and Biomedical Knowledge Foundations](code/notebooks/01_information_retrieval_biomedical_knowledge.ipynb) | None | Versioned passages, qrels, eligibility, inverted index, TF-IDF |
| 02 | [Sparse, Dense and Hybrid Medical Retrieval](code/notebooks/02_sparse_dense_hybrid_medical_retrieval.ipynb) | 01 | BM25, LSA, approximate search, RRF; optional MedCPT |
| 03 | [Medical RAG Architectures, Reranking and Context Management](code/notebooks/03_medical_rag_reranking_context_management.ipynb) | 01, 02 | Matched context variants, reranking, query expansion, optional Qwen |
| 04 | [Biomedical Named Entity Recognition, Linking and Relation Extraction](code/notebooks/04_biomedical_ner_linking_relation_extraction.ipynb) | 01 | Dictionary, BIO classifier, qualified relations; optional pretrained/real annotation routes |
| 05 | [Biomedical and Patient-level Knowledge Graphs](code/notebooks/05_biomedical_patient_knowledge_graphs.ipynb) | 01, 04 | Typed assertions, RDF, provenance, scoped fictional patient events |
| 06 | [GraphRAG, Knowledge Graph Embeddings and Evidence Integration](code/notebooks/06_graphrag_kg_embeddings_evidence_integration.ipynb) | 01, 02, 05 | Text–graph fusion, two-hop paths, independent TransE/RotatE/GCN task |
| 07 | [Retrieval, Groundedness, Provenance and Evidence Verification](code/notebooks/07_retrieval_groundedness_provenance_verification.ipynb) | 01, 02, 03, 06 | Retrieval, claim support, citations, abstention, calibration and paired uncertainty |

The learning prerequisites are MMAI01 and MMAI07; MMAI03 retrieval is optional. No outputs from those studies are required. Each notebook includes a schematic workflow, theory, calculations, executable research code and interpretation prompts.

## 3. Main Results

Pending actual execution. There are no measured retrieval scores, entity/relation F1 scores, graph-link metrics, claim-support findings or clinical results in this revision.

## 4. Running and Reviewing the Study

Open Notebook 01 in Google Colab (or VS Code attached to Colab). Use the existing shared repository setup and common dependencies. Install only missing compatible packages from [requirements-rag.txt](requirements-rag.txt); retain the runtime's compatible PyTorch/CUDA installation. The default route uses classical CPU methods and a small PyTorch graph benchmark; optional pretrained encoders and generation may benefit from a GPU.

Run 01–07 in order for the fictional workflow. In a fresh runtime restore the named upstream stage ZIP(s) before running consumers; the shared stage utilities use flat stage-prefixed files. Each rerun replaces its own output files. Do not reuse incompatible outputs from a different source/configuration. Check the printed source, configuration, available resources and actual outputs at each stage. Notebook 07 checks the declared answer branches and validates the cited source, eligibility and document-relative quote offsets.

The default is `MMAI09_SOURCE=synthetic`. Optional pretrained paths are off by default: `MMAI09_MEDCPT=1`, `MMAI09_CROSS_ENCODER=1`, `MMAI09_QWEN=1`, `MMAI09_BIOMEDBERT=1` and `MMAI09_NER_LLM=1`. These are optional experiments, not prerequisites. Model revisions are resolved and recorded by the relevant stage; pin compatible revisions for final experiments.

For an authorised public biomedical retrieval route, set `MMAI09_SOURCE=permitted` and `MMAI09_RELEASE` to a simple release identifier. Supply `documents.jsonl`, `queries.jsonl` and `qrels.csv` in `data/raw/mmai09/<release>/` with the schema described in Notebook 01 and the companion document. Run 01, 02, 03 and 07; 04–06 remain the separate fictional workflow. Without optional generation, stage 03 records retrieval-only status for real evidence. Permitted outputs remain under `data/processed/mmai09/<release>/output/` and must be restored using authorised storage, not the public study ZIP helper. Never upload restricted data to unauthorised cloud services.

Notebook 04 optionally accepts `MMAI09_REAL_ANNOTATIONS=1` and `MMAI09_PUBTATOR_FILES` (JSON mapping train, validation and test to authorised local files). Notebook 05 accepts `MMAI09_PRIMEKG_CSV` for bounded reference inspection. Neither optional path establishes a validated real clinical graph.

## 5. Files and Saved Outputs

| Location | Purpose |
| --- | --- |
| [code/notebooks/](code/notebooks/) | Seven research notebooks with model-specific cells |
| [code/src/](code/src/) | Eight study-local scientific modules |
| [images/](images/) | Overview, seven notebook-opening SVGs, link-predictor architecture and three protocol diagrams |
| `output/` | Current synthetic stage outputs, generated by execution |
| [requirements-rag.txt](requirements-rag.txt) | Study-specific dependencies |
| [Focused tests](../tests/test_mmai09_rag_evidence.py) | Small scientific contract and calculation tests |
| [RESEARCH_METHODS_AND_EVIDENCE.md](RESEARCH_METHODS_AND_EVIDENCE.md) | Protocols, methods, artefact contracts and limitations |

No generated results, raw biomedical data, credentials or model weights are distributed.

## 6. Interpretation and Scope

Retrieval relevance, extracted relations, graph prediction, exact evidence support and correctness are distinct. A citation, graph path, prediction score or quoted passage does not establish entailment, causality, faithful reasoning or clinical validity. Fictional results cannot support biomedical or patient-level generalisation. Optional real-source experiments require independent validation, licensing and provenance review. The programme is educational and research-oriented, not clinical advice or deployment.
