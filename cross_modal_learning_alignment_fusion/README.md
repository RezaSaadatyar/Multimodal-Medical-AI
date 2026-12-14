# Cross-modal Learning, Alignment & Fusion

MMAI03 | Presented by Reza Saadatyar (2026).

This study introduces governed cross-modal correspondence, common embedding spaces, retrieval and supervised fusion, followed by availability-aware robustness assessment. The revised notebooks use simulated paired representations. Execution, real-data compatibility and scientific validation are pending.

![Six-stage conceptual cross-modal learning and fusion programme](images/study_overview.svg)

*Conceptual workflow. The alignment/retrieval and supervised prediction branches use distinct objectives.*

[Research methods and evidence](RESEARCH_METHODS_AND_EVIDENCE.md) · [Programme overview](../README.md)

## 1. Dataset and Experimental Protocol

The default source is `synthetic.mmai03.latent` release `1.0`, task `complementary_binary_reference`. It simulates shared latent factors, private modality information, repeated observations per group, a binary reference outcome and baseline availability. There are no patient records. Train/Validation/Test groups are disjoint; learned scaling and model fitting use Train only. Validation selects configurations and calibrates scores; Test is a fixed held-out comparison. All primary fusion models use the same complete-case cohort. Stage 06 separately evaluates available-input populations and controlled perturbations.

Candidate medical sources are MIMIC-CXR 2.1.0, MIMIC-IV-ECG 1.0 linked to an eligible clinical cohort, and HEST-1k. None has been downloaded or used. Optional read-only adapters inspect authorised existing MMAI01/02, MIP or prepared pair exchanges, but do not manufacture pairs or automatically substitute these for the default synthetic task. See the companion document for access requirements.

## 2. Experimental Programme

| Stage | Notebook | Required upstream stage |
| --- | --- | --- |
| 01 | [Cross-modal Learning Foundations and Paired Data Representation](code/notebooks/01_cross_modal_foundations_paired_data.ipynb) | Independent synthetic data |
| 02 | [Contrastive Learning, Joint Embeddings and Cross-modal Alignment](code/notebooks/02_contrastive_learning_joint_embeddings.ipynb) | 01 |
| 03 | [Multimodal Retrieval and Cross-modal Matching](code/notebooks/03_multimodal_retrieval_matching.ipynb) | 01 pair manifest and split, plus 02 embeddings |
| 04 | [Early, Intermediate and Late Fusion Architectures](code/notebooks/04_early_intermediate_late_fusion.ipynb) | 01 |
| 05 | [Attention, Gated Fusion, Graph Networks and Multiple Kernel Learning](code/notebooks/05_attention_gated_graph_kernel_fusion.ipynb) | 01 and 04 predictions |
| 06 | [Missing-modalities, Adaptive Fusion and Comparative Evaluation](code/notebooks/06_missing_modalities_adaptive_fusion.ipynb) | 01, 04 and 05 states/predictions |

Stages 02–03 examine alignment and retrieval. Stages 04–06 examine supervised fusion and robustness. Independent model cells share their stage’s input and split definitions. Editable supplementary diagrams sit beside the methods they explain. Stage 04 does not require stages 02 or 03. All deep-learning components use PyTorch. Classical projections, retrieval and kernels use NumPy, SciPy and scikit-learn.

## 3. Main Results

No complete notebook run, final experiment or medical-data evaluation has been performed. Earlier local component checks covered selected mathematics and interfaces. The revised source has been checked statically. The numerical results, plots and interpretation must be obtained from the actual Colab runs; no placeholder performance values are supplied.

## 4. Running and Reviewing the Study

Open the notebooks in Google Colab (or VS Code connected to Colab) in the learning order 01–06. Each notebook clones the repository if needed and uses the existing shared `setup_colab` helper. Use a compatible environment with the [common dependencies](../requirements.txt), particularly `pyarrow` for Parquet and PyTorch for the small neural models. Install missing compatible packages only (for example `%pip install pyarrow` if it is absent); restart the runtime if an imported dependency changes. The default small synthetic experiment uses CPU; a GPU is not required. Do not update the repository or change model settings mid-run; record the actual commit and configuration. In a separate runtime, upload the required stage ZIPs into `/content` before running the consumer. The ZIP filename is `cross_modal_learning_alignment_fusion_Notebook_XX_Outputs.zip`. The helper does not recover incomplete output sets by overwriting files; inspect partial sets first.

[Colab starting notebook](https://colab.research.google.com/github/RezaSaadatyar/Multimodal-Medical-AI/blob/main/cross_modal_learning_alignment_fusion/code/notebooks/01_cross_modal_foundations_paired_data.ipynb). Full execution remains unverified. Run focused tests from the repository root using `python -m pytest tests/test_mmai03_alignment_fusion.py`. No medical downloads or expensive notebook runs occur in these tests.

## 5. Files and Saved Outputs

- [Notebooks](code/notebooks/), [scientific modules](code/src/), [editable SVGs](images/), [current outputs](output/).
- [Focused tests](../tests/test_mmai03_alignment_fusion.py).

| Producer | Expected current files under `output/` |
| --- | --- |
| 01 | `01_pair_manifest.parquet`, `01_pair_split.parquet`, `01_paired_features.npz`, `01_alignment_baselines.csv`, `01_data_config.json` |
| 02 | `02_joint_embeddings.npz`, `02_embedding_keys.parquet`, `02_matching_metrics.csv`, `02_alignment_config.json` |
| 03 | `03_retrieval_rankings.parquet`, `03_retrieval_metrics.csv`, `03_retrieval_errors.parquet` |
| 04 | `04_fusion_predictions.parquet`, `04_fusion_metrics.csv`, `04_fusion_config.json`, `04_model_state.pt` |
| 05 | `05_advanced_predictions.parquet`, `05_graph_kernel_metrics.csv`, `05_advanced_config.json`, `05_model_state.pt` |
| 06 | `06_missingness_predictions.parquet`, `06_fusion_comparison.csv`, `06_missingness_ablation.csv`, `06_adaptive_config.json`, `06_model_state.pt`, `06_paired_differences.csv` |

Additional stage-prefixed plots are generated by notebook execution. The `.pt` files are Git-ignored, trusted synthetic checkpoints; retain them in the stage ZIP or authorised local storage. Do not commit them or restricted data. Reruns replace owned current files. See [data guidance](../data/README.md) for storage and permission restrictions.

## 6. Interpretation and Scope

Retrieval relevance is not clinical accuracy. Same-cohort fusion differences do not establish clinical utility, causality or modality importance. Graph and attention weights do not establish faithful explanations. The synthetic missingness and budget scenarios illustrate mechanisms rather than clinical acquisition policies. Validation reuse, small configured models, and simulated labels limit generalisation. Real paired studies require an independent, eligible, licensed cohort and a validated interface; spatial analysis belongs to MMAI06 and image processing to MIP.
