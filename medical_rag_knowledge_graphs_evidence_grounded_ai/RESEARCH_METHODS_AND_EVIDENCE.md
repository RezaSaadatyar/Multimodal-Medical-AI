# Medical RAG, Knowledge Graphs & Evidence-grounded AI: Research Methods and Evidence

MMAI09 | Presented by Reza Saadatyar (2026).

**Status:** Initial implementation; full notebook execution and scientific validation pending. See the [study README](README.md).

## 1. Research Objective and Scope

Develop reproducible evidence retrieval, grounded language generation, biomedical information extraction, qualified knowledge graphs and independent evidence verification. Separate search quality, relation extraction, link prediction and answer correctness. The seven-stage programme is educational and does not establish clinical validity. MMAI01/07 provide learning prerequisites; MMAI03 is optional. No earlier study artefact is required.

## 2. Data Sources, Cohort and Target Definitions

The default corpus is generated from 18 fictional topic families. Each family contains a marker association, assay measurement, irrelevant treatment statement and a deliberately future contradictory marker. These are invented statements, not clinical facts. Three questions per family represent direct, multi-hop and unanswerable requests. The predeclared 10/4/4 topic split separates query families. Positive passage judgements and exact reference claims are generated independently of model predictions. The search corpus is shared across query splits, so this is not unseen-document generalisation.

Each document has doc_id, text, source_url, revision, licence, source_kind, available_at, patient_id and encounter_id. Public documents use empty scope IDs. Queries have query_id, group_id, split, question, query_type, index_time, patient_id, encounter_id and answerable. Qrels contain query_id, chunk_id, relevance (positive ordinal 1–3) and reference_claim. For the optional permitted route the source_kind is permitted_biomedical. Stable string identifiers, the exact passage revision and independently authored judgements are required. The public retrieval implementation rejects patient-scoped corpora rather than building a mixed-tenant index.

The extraction benchmark has separate fictional annotations and independent document groups; labels include typed spans, concepts, relation qualifiers and experiencer. The fictional patient-event graph uses its own IDs, timestamps and observed/estimated distinctions. The graph-link task uses a separate typed synthetic entity universe and relation edges; it is not evaluated against extracted patient assertions.

Candidate external sources and permissions:

| Resource | Intended use | Boundary |
| --- | --- | --- |
| [PMC Open Access Subset](https://pmc.ncbi.nlm.nih.gov/tools/openftlist/) | Authorised article passages | Article-level licences and permitted reuse must be checked |
| [UMLS](https://www.nlm.nih.gov/research/umls/index.html), [MeSH](https://www.nlm.nih.gov/mesh/meshhome.html) | Terminology and concept normalisation | No licensed vocabulary redistributed; local illustrative concepts only by default |
| [BioRED](https://github.com/ncbi/BioRED), [BC5CDR](https://pubmed.ncbi.nlm.nih.gov/27161011/) | Optional annotation benchmark | Local authorised PubTator-format files; schema and actual release pending |
| [PrimeKG](https://github.com/mims-harvard/PrimeKG), [dataset](https://doi.org/10.7910/DVN/IXA7BM) | Optional reference inspection | Not patient ground truth; confirm dataset licence independently of code |

No original resource or patient cohort has been acquired in this initial development.

## 3. Data Preparation and Representations

Stage 01 creates lossless character-offset chunks of at most 100 whitespace words. No overlapping chunks are generated. Source URL, revision, licence, timestamp and scope remain attached. Contract validation checks IDs, offsets, query groups, positive references and time/scope eligibility. Fit TF-IDF, BM25 corpus statistics and LSA on the public snapshot available at the earliest query cutoff. Frozen transforms can score later eligible documents without refitting; this does not simulate continuous index maintenance. Exclude ineligible candidates before ranking; scope and exact source identity are rechecked during context construction.

The extraction route preserves text offsets and BIO labels. Learned token features are fitted on training annotations; the controlled dictionary is an illustrative baseline, not a clinical terminology system. The optional real annotation route validates document format and offsets and reports exclusions rather than silently reinterpreting incompatible nested or multi-label annotations.

Graphs retain typed concept IDs, relation direction, evidence spans, source revision, timestamps and qualifiers. Observed extraction assertions and inferred links are distinct. Graph construction does not consume gold evaluation relations. The public SPARQL example uses the earliest query cutoff and timezone-aware RDF timestamps. The exported schema records that cutoff. Patient-event filtering checks patient, encounter and time; no cross-source patient matches are manufactured.

## 4. Experimental Design and Evaluation

- Retrieval: compare TF-IDF, BM25, LSA dense, approximate LSA and reciprocal-rank fusion at K=5 on matched queries; optional MedCPT changes the dense branch. Precision divides hits by K; recall divides by positive judgements. MRR uses first relevant rank and nDCG uses graded relevance. No-answer recall/MRR/nDCG are undefined, not zero. Approximate exact-neighbour recall is separate from relevance. Approximate LSA scores only short-listed candidates. Reported query latency measures scoring and ranking within a method. Fusion latency measures the fusion stage over existing rankings.
- Generation: compare no retrieval, retrieved, reranked, decomposed, evidence-removed, heuristic distractor and future-attempt contexts. Keep the same backend within comparisons. Distinguish attempted, invalid, abstained and retrieval-only cases. The fictional extractive baseline cannot represent LLM parametric memory.
- Extraction: exact span and concept/relation precision, recall and F1; evaluate qualified assertions separately. Optional real relation classification is conditional on supplied concepts and is not end-to-end entity-plus-relation extraction.
- Link prediction: independent transductive typed task with training edges used for fitting and graph message passing, validation-selected epoch and filtered test tail ranking. MRR/Hits@K assess ranking within typed candidates; ties use average rank. Unseen-entity and biomedical graph generalisation are not established.
- Evidence: exact reference coverage, citation validity, literal source support, provenance, controlled contradiction, answer coverage, selective error and exploratory calibration. Quote support checks complete words in the eligible cited passage, allowing whitespace and case differences while recording the start and end offsets in the source document. Semantic entailment requires a separate reference. Paired group bootstrap resamples topic groups, not individual claims. Calibration requires at least ten answered validation examples and three examples per class, a conservative teaching rule; otherwise report insufficient support. The small default split may not permit calibration.

## 5. Methods, Models and Configurations

### 5.1 Information Retrieval and Biomedical Knowledge Foundations

Versioned passages, qrels, eligibility, inverted index, TF-IDF. See [Notebook 01](code/notebooks/01_information_retrieval_biomedical_knowledge.ipynb) and [workflow](images/01_workflow.svg).

### 5.2 Sparse, Dense and Hybrid Medical Retrieval

BM25, LSA, approximate search, RRF; optional MedCPT. See [Notebook 02](code/notebooks/02_sparse_dense_hybrid_medical_retrieval.ipynb) and [workflow](images/02_workflow.svg).

### 5.3 Medical RAG Architectures, Reranking and Context Management

Matched context variants, reranking, query expansion, optional Qwen. See [Notebook 03](code/notebooks/03_medical_rag_reranking_context_management.ipynb) and [workflow](images/03_workflow.svg).

### 5.4 Biomedical Named Entity Recognition, Linking and Relation Extraction

Dictionary, BIO classifier, qualified relations; optional pretrained/real annotation routes. See [Notebook 04](code/notebooks/04_biomedical_ner_linking_relation_extraction.ipynb) and [workflow](images/04_workflow.svg).

### 5.5 Biomedical and Patient-level Knowledge Graphs

Typed assertions, RDF, provenance, scoped fictional patient events. See [Notebook 05](code/notebooks/05_biomedical_patient_knowledge_graphs.ipynb) and [workflow](images/05_workflow.svg).

### 5.6 GraphRAG, Knowledge Graph Embeddings and Evidence Integration

Text–graph fusion, two-hop paths, independent TransE/RotatE/GCN task. See [Notebook 06](code/notebooks/06_graphrag_kg_embeddings_evidence_integration.ipynb) and [workflow](images/06_workflow.svg).

### 5.7 Retrieval, Groundedness, Provenance and Evidence Verification

Retrieval, claim support, citations, abstention, calibration and paired uncertainty. See [Notebook 07](code/notebooks/07_retrieval_groundedness_provenance_verification.ipynb) and [workflow](images/07_workflow.svg).

BM25 uses positive Robertson-style IDF, k1=1.2 and b=0.75. Dense LSA uses up to 32 components and L2 normalisation; the random-hyperplane example uses 12 bits and bounded Hamming candidate search with exact reranking. RRF uses constant 60. Optional [MedCPT](https://huggingface.co/ncbi/MedCPT-Query-Encoder) uses asymmetric [article](https://huggingface.co/ncbi/MedCPT-Article-Encoder) and query encoders, raw dot product and optional [cross-encoder](https://huggingface.co/ncbi/MedCPT-Cross-Encoder). Passage text without an actual title uses an empty title. The context budget defaults to 180 tokens; whole verified passages are selected, not silently truncated spans.

Optional [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) generation is local and validates a strict JSON claim/citation schema. Optional [BiomedBERT](https://huggingface.co/microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext) supplies frozen token representations for the supervised annotation route. Verify each model licence, weight format, revision and runtime compatibility before loading. These optional integrations have not been validated by model execution.

The graph representation includes a directed property graph, qualified RDF reification and scoped SPARQL examples; the Cypher file is a parameterised read-only template, not a deployed database connection. GraphRAG uses bounded two-hop traversal and rank fusion. TransE, RotatE and a train-adjacency GCN/DistMult decoder use PyTorch on the independent typed synthetic link benchmark. Predicted edges do not enter the evidence graph. Surgical-phase and molecular-lookup examples are fictional read-only tools, not clinical agents.

## 6. Results and Comparative Analysis

Notebook structure, source syntax, saved file names and figure links passed static review. Notebook execution and the focused tests remain pending. No performance values, plots of measured results or claims of model superiority are supplied. The SVGs are explanatory scientific diagrams, not empirical figures.

## 7. Robustness, Uncertainty and Additional Analyses

Controls include future evidence, incorrect citation, context removal, qualifier changes, wrong scope, approximate candidate recall and separate prediction/grounding assessment. Distractor selection is heuristic and is not guaranteed to be a labelled negative. The group-bootstrap interval is exploratory and conditional on fixed pipelines and a tiny number of groups. No clinical risk estimate, calibration guarantee, external validation or causal interpretation follows from these demonstrations.

## 8. Current Outputs and Reproducibility

| Stage | Main output contracts | Consumers |
| --- | --- | --- |
| 01 | 01_chunks.csv, 01_queries.csv, 01_qrels.csv; lexical ranks and source config | 02–07 as required |
| 02 | 02_rankings.csv, 02_metrics.csv, 02_summary.csv, 02_ann_neighbour_recall.csv, 02_config.json | 03, 06, 07 |
| 03 | 03_answers.csv, 03_contexts.csv, 03_answer_summary.csv, 03_config.json (expected branch and intervention roster) | 07 |
| 04 | Annotation documents, entity/relation references and predictions; 04_corpus_entities.csv, 04_corpus_relations.csv, extraction metrics/config | 05 |
| 05 | 05_nodes.csv, 05_edges.csv, graph QC, RDF, queries, fictional patient-event outputs and schema | 06 |
| 06 | 06_rankings.csv, 06_paths.csv, 06_answers.csv, 06_contexts.csv; retrieval metrics, separate link triples/predictions/history/config and tool examples | 07 |
| 07 | Retrieval and answer metrics, claim/provenance checks, controls, calibration/risk–coverage and paired bootstrap | Final study review |

Actual stage filenames are defined by the producers and consumers. Figures generated during execution are stage-prefixed PNGs; the eight curated SVGs are source assets. Outputs are absent before execution. The shared stage ZIP utilities are used only for fictional outputs. Permitted biomedical artefacts remain in authorised local caches and must not be published automatically. Pin final code and model revisions; retain source release, configuration and actual runtime information. Use compatible package versions and the [focused tests](../tests/test_mmai09_rag_evidence.py) before claiming reproducibility.

## 9. Discussion, Limitations and Future Work

The default corpus is small, template-driven and uses fictional associations. Its split does not measure unseen-document generalisation. Retrieval and claim evidence can be evaluated without asserting clinical correctness. Model memorisation, clinical terminology ambiguity, temporal document revision, graph completeness, adversarial evidence and external retrieval require larger independent evaluation. The optional real biomedical and pretrained routes require actual permissions, format compatibility, resource checks and execution. ANN code scanning is not a production vector database. Literal support is not semantic entailment or faithful internal reasoning. Graph paths are not causality and predicted links are not verified facts. No clinical deployment or patient outcome benefit is established.
