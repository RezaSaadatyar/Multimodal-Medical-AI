# Cross-modal Learning, Alignment & Fusion

MMAI03 | Presented by Reza Saadatyar (2026).

**Status:** Planned; the study scaffold and initial documentation are present. No scientific implementation or experiment has been executed.

[Research Methods and Evidence](RESEARCH_METHODS_AND_EVIDENCE.md) · [Programme overview](../README.md)

## 1. Dataset and Experimental Protocol

Candidate data: Matched image/report (MIMIC-CXR with access), genuine ECG/clinical cohort, HEST-1k matched spots; synthetic pair controls.

Planned evaluation: Recall@K, matching accuracy, fusion incremental performance, calibration, wrong-pair and modality ablation. Source releases, access, eligibility, analytical units and split design will be confirmed before the relevant experiments.

## 2. Experimental Programme

The approved learning sequence comprises 6 planned notebooks. These are planned filenames, not existing notebook links.

| ID | Scientific title | Planned filename (under `code/notebooks/`) |
| --- | --- | --- |
| MMAI03.01 | Cross-modal Learning Foundations and Paired Data Representation | `01_cross_modal_foundations_paired_data.ipynb` |
| MMAI03.02 | Contrastive Learning, Joint Embeddings and Cross-modal Alignment | `02_contrastive_learning_joint_embeddings.ipynb` |
| MMAI03.03 | Multimodal Retrieval and Cross-modal Matching | `03_multimodal_retrieval_matching.ipynb` |
| MMAI03.04 | Early, Intermediate and Late Fusion Architectures | `04_early_intermediate_late_fusion.ipynb` |
| MMAI03.05 | Attention, Gated Fusion, Graph Networks and Multiple Kernel Learning | `05_attention_gated_graph_kernel_fusion.ipynb` |
| MMAI03.06 | Missing-modalities, Adaptive Fusion and Comparative Evaluation | `06_missing_modalities_adaptive_fusion.ipynb` |

## 3. Main Results

No results have been generated. No performance or clinical claims are supported by the scaffold.

## 4. Running and Reviewing the Study

Begin with the [companion scientific document](RESEARCH_METHODS_AND_EVIDENCE.md) and [data guidance](../data/README.md). Learning prerequisites: MMAI01/02; MMAI06 specialised spatial tasks.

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

Ensure no same-patient leakage in retrieval; missing modalities and graph construction are evaluated explicitly. The study is intended for education and research; feasibility and claims depend on actual data, methods and evaluation.
