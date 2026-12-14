# Cross-modal Learning, Alignment & Fusion: Research Methods and Evidence

MMAI03 | Presented by Reza Saadatyar (2026).

This document describes the implemented teaching protocol and its boundaries. The revised notebooks have been checked statically. Execution and final experimental evidence remain pending. See the [study README](README.md) for notebook links and execution instructions.

## 1. Research Objective and Scope

Examine how correspondence, representation alignment and fusion differ: alignment learns correspondence between known paired representations; retrieval ranks relevant items; supervised fusion predicts a defined endpoint. Use a common synthetic reference to demonstrate complements, redundancy, wrong pairings and availability. These are separate scientific tasks. The study does not reproduce CLIP at foundation-model scale, clinical mortality prediction, spatial tissue modelling or prospective clinical validation.

## 2. Data Sources, Cohort and Target Definitions

### Default reference

`synthetic.mmai03.latent`, release `1.0`, task `complementary_binary_reference`. The generator defaults to 160 simulated independent groups with two records each, seed 42. These are configuration values, not observed cohort counts. Four shared latent factors combine independent per-record and correlated group variation. X has eight shared projections, a private factor and a redundant shared factor (10 features); Y has ten shared projections, a private factor and a redundant factor (12 features). Independent observation noise has SD 0.20. The synthetic binary reference is `1[0.9 z0 + u + v + 0.3 epsilon > 0.5]`. Each modality is independently available with probability 0.88 in the baseline simulation. The full synthetic reference arrays are retained for counterfactual controls; the mask governs use. Synthetic availability is not natural clinical missingness. Units are arbitrary simulated units.

### Candidate original data and permission boundaries

| Source and release | Genuine reference | Requirements and status |
| --- | --- | --- |
| [MIMIC-CXR 2.1.0](https://physionet.org/content/mimic-cxr/2.1.0/) | Source-native patient, study, image/report; one report can refer to multiple images | Individual credentialing, training and signed credentialed DUA; study-level relevance and patient-disjoint splits. No access or dataset run verified. Report availability must be appropriate to a prediction index; retrieval itself has its own reference. |
| [MIMIC-IV-ECG 1.0](https://physionet.org/content/mimic-iv-ecg/1.0/) | ECG study with source-native subject linkage to MIMIC-IV | Confirm compatible clinical release, encounter linkage and acquisition/available-at time; define endpoint and horizon before supervised work. Credentialed access; never infer encounter identity from a patient ID alone. |
| [HEST-1k](https://huggingface.co/datasets/MahmoodLab/hest) | Histology patch and spatial transcriptomics spot in a registered specimen | Provider repository describes CC BY-NC-SA 4.0 dataset terms; check current release-specific terms and sample licence, donor/specimen/spot IDs and coordinate frame. Exact revision not selected. Only a candidate limited alignment example; specialist spatial analysis is MMAI06. |

Use official acquisition instructions only after obtaining permission. Read [PhysioNet FAQs](https://physionet.org/about/faqs/) and [online-service guidance](https://www.physionet.org/news/post/llm-responsible-use/); individual access does not automatically permit Colab, redistribution or external services. Use a permitted environment and keep restricted data and derivative features outside Git and the default synthetic output path. No data were downloaded. Do not match MedMNIST, PTB-XL, MIMIC or unrelated synthetic data by row or coincidental IDs.

## 3. Data Preparation and Representations

The stage 01 manifest carries `pair_id`, `x_id`, `y_id`, `group_id`, `relevance_id`, `source_namespace`, `release`, `task_id`, `data_status`, binary `target`, `split`, availability and time fields. This benchmark requires one-to-one feature records; relevance may be many-to-many in the retrieval utility when explicit candidate and query keys are supplied. Validate group membership, record uniqueness, required keys, finite observed values and feature availability before the index. Data/time/semantic/spatial alignment are distinct. Spatial registration requires a known physical frame and is not inferred from vector similarity. Persist feature arrays with pair and modality keys and refuse incompatible ordering.

MMAI01 currently produces `05_pairs.csv` and `06_split.csv` (not the provisional Parquet paths). `read_mmai01_linkage` joins governed eligible rows by namespace, patient and encounter, and checks independent groups. MMAI02's NPZ/manifest reader checks source, release, task, fit role and keys. Neither creates medical pairs. A separate prepared one-to-one exchange may be inspected using `validate_prepared_exchange`: `manifest.json` with schema 1.0, source/release/task, train-fit provenance, encoder revisions, pairing rule, target, access terms, ordered feature names/units; `pairs.parquet` with the stage 01 schema; `features.npz` with `x_id`, `y_id`, `x`, `y`. The MIP adapter delegates to MMAI02's versioned consumer and requires independently supplied expected identities, geometry, timing, units, versions and quality. Optional readers are not acquisition or a verified real-cohort execution pipeline.

## 4. Experimental Design and Evaluation

Split groups approximately 60/20/20 using `GroupShuffleSplit` (Train, Validation, Test). Record actual group and sample counts during execution. All learned scaling uses complete Train pairs for comparability. The alignment variants use only eligible complete Train records; the retrieval candidate pool is defined within each held-out partition. For supervised models, all stage 04/05 fits, selection and primary evaluation use the identical complete-case partitions. The adaptive model uses available Train cases and dropout. Its training cohort therefore differs. Validation is used for epoch selection, late/MKL weight choice and calibration, not an independent calibration study; Test is not used to choose the model. Later analysis compares prespecified variants rather than a Test-selected champion. The fixed probability decision threshold is 0.5. Same-row comparisons are joined using explicit keys and target definitions.

For retrieval, macro Recall@K is the fraction of relevant candidates recovered per eligible query, averaged across queries. Hit@K is the fraction of queries retrieving at least one positive. Report no-positive and eligible counts, same-group non-relevant exclusions, deterministic tie sorting, both directions, and random and wrong-pair controls. Matching accuracy is top-1 reference relevance. For classification, record AUROC, average precision (not trapezoidal PR AUC), F1, recall, specificity, Brier score, log loss, support and coverage. Undefined class-dependent metrics remain missing. Compare probability error on the common scored subset and coverage against all eligible rows.

## 5. Methods, Models and Configurations

### Alignment and retrieval (01–03)

Regularised CCA whitens Train covariance blocks with ridge 0.01 and uses SVD of whitened cross-covariance (four components). See Hotelling's [Relations Between Two Sets of Variates](https://doi.org/10.1093/biomet/28.3-4.321). Ridge X-to-Y (alpha 1) predicts Y and is not a measured observation. Dual encoders use Linear–GELU width 24 and linear heads of dimension 8. L2 normalisation and temperature 0.1 define cosine logits; masked symmetric multi-positive InfoNCE averages the two directional negative log-sum-exp ratios. Keep valid positives; exclude same-group non-relevant candidates. Compare frozen initialised encoders, joint training and hard-negative top-eight sampling. AdamW learning rate 0.003, 20 epochs, seed 42. See [Radford et al., 2021](https://proceedings.mlr.press/v139/radford21a.html) for the CLIP-style objective and [Baltrušaitis et al., 2019](https://pubmed.ncbi.nlm.nih.gov/29994351/) for multimodal terminology. Exact cosine nearest-neighbour search uses an explicit eligible pool. The wrong-pair control samples another group's vector within the same partition (with replacement), not an alternate clinical correspondence. The benchmark compares configured dimensions, not a matched dimension budget.

### Supervised fusion (04)

Compare a Train class prior, X-only and Y-only MLPs, early concatenation, intermediate latent concatenation, bilinear interaction, tensor outer product with appended ones, and late calibrated probability fusion. Hidden width 16. BCEWithLogitsLoss is applied to logits, not probabilities. AdamW 0.003, cap 20 epochs, select lowest Validation BCE checkpoint. Logistic calibration maps validation logits to probabilities. Late fusion uses a convex weight selected by validation log loss from eleven evenly spaced candidates. Compare fixed model family alternatives; model counts and compute may differ.

### Attention, typed graphs and kernels (05)

Cross-attention projects each scalar feature to a token of width 16, adds learned positional parameters, performs two-head attention in both directions and pools for classification. Gated fusion uses a softmax gate over two learned expert logits. See [Attention Is All You Need](https://arxiv.org/abs/1706.03762). The graph has two modality hubs and typed feature nodes, fixed hub–feature edges plus hub–hub edge, and self-loops; each sample is processed separately. GCN uses symmetrically normalised adjacency and GAT uses additive masked attention with a neighbour softmax. Both perform two layers then hub pooling; shared weights make this a simplified typed graph rather than a relation-specific heterograph model. See [Kipf and Welling](https://arxiv.org/abs/1609.02907) and [Veličković et al.](https://arxiv.org/abs/1710.10903). WL two-step subtree counts and typed shortest-path counts form normalised explicit feature kernels, with vocabulary fitted on Train. See [Shervashidze et al.](https://jmlr.org/papers/v12/shervashidze11a.html) and [Borgwardt and Kriegel](https://doi.org/10.1109/ICDM.2005.132). Combine these two PSD matrices with two modality RBF kernels via a nonnegative simplex weighting. Kernel ridge uses regularisation 0.5, validation weight selection across seven fixed candidates and logistic calibration. Gram symmetry and numerical PSD are checked; this is a finite-grid MKL example, not a general optimiser. See [Gönen and Alpaydın](https://jmlr.org/papers/v12/gonen11a.html). No label- or future-derived graph edges; no transductive exposure.

### Adaptive missing-modality fusion (06)

Apply explicit Boolean masks; missing input is not a zero measurement. Train a mask-aware gate with modality dropout 0.25, retaining at least one available modality. Inference abstains on all-absent input; the class-prior baseline remains defined. MCAR uses independent random masking, MAR uses observed-X-dependent masking of Y, and MNAR uses the hidden synthetic Y reference. Fixed-rate scenarios are illustrative. Apply wrong pair, Y corruption, remove X/Y, and predefined budget scenarios. The X-first policy costs X=1 and Y=2 arbitrary units; budgets 0–3 are not clinical costs. Complete-input models abstain when required inputs are unavailable; compare on both the same complete-case reference and full available-input population. Reuse saved stage 04/05 models; do not silently refit them.

## 6. Results and Comparative Analysis

Pending complete execution. No observed retrieval scores, trained-model metrics, confidence intervals, clinical findings or model rankings are supplied. Use stage-owned output tables for interpretation; do not copy figures from other studies. The final comparison is exploratory on the synthetic reference.

## 7. Robustness, Uncertainty and Additional Analyses

Wrong-pair controls, modality removal, noise, availability patterns, budget and complete-case versus available-input evaluation distinguish information, coverage and model response. Report paired Brier differences with 300 group-bootstrap draws (conditional on fitted models; at least five independent groups required for intervals), preserve negative transfer, and examine reliability plots and failure cases. Single seed and small models do not quantify training variability or imply statistically independent repeat observations. A similar score on different subsets is not a matched comparison. Attention and gating values are not causal modality importance.

## 8. Current Outputs and Reproducibility

| Stage | Expected numerical and model artefacts |
| --- | --- |
| 01 | `01_pair_manifest.parquet`, `01_pair_split.parquet`, `01_paired_features.npz`, `01_alignment_baselines.csv`, `01_data_config.json` |
| 02 | `02_joint_embeddings.npz`, `02_embedding_keys.parquet`, `02_matching_metrics.csv`, `02_alignment_config.json` |
| 03 | `03_retrieval_rankings.parquet`, `03_retrieval_metrics.csv`, `03_retrieval_errors.parquet` |
| 04 | `04_fusion_predictions.parquet`, `04_fusion_metrics.csv`, `04_fusion_config.json`, `04_model_state.pt` |
| 05 | `05_advanced_predictions.parquet`, `05_graph_kernel_metrics.csv`, `05_advanced_config.json`, `05_model_state.pt` |
| 06 | `06_missingness_predictions.parquet`, `06_fusion_comparison.csv`, `06_missingness_ablation.csv`, `06_adaptive_config.json`, `06_model_state.pt`, `06_paired_differences.csv` |

All output files are flat and producer-prefixed. Stage 03 checks embedded identity, relevance and availability against the current Stage 01 pair manifest and independently checks its split table. See [README](README.md) for recovery order. State dictionaries and the synthetic kernel reference basis are saved in Git-ignored `.pt` files and can be transferred with the trusted stage ZIP. Load weights only from the compatible run. The checkpoint loader verifies task, source, release, feature dimensions, model names and fit/validation keys for the declared complete-case or adaptive cohort. Prediction tables carry explicit pair/group/split/target keys, model, condition, availability and calibrated probability. Stage 06 checks regenerated matched-case predictions against stored stage 04/05 values. Configurations preserve code revision, fitted scaling, selected epochs or weights, calibration and seed. Optional real-data exchanges remain in authorised local storage. No dataset, checkpoint or clinical result is distributed.

## 9. Discussion, Limitations and Future Work

The synthetic track demonstrates the algorithms and their dependencies, not real biomedical pairing performance. Optional read-only medical and upstream adapters require actual compatible source records, versions and verified permission. The one-to-one benchmark does not implement a full one-to-many MIMIC-CXR acquisition pipeline; the general retrieval utility accepts explicit relevance/candidate sets. Calibration and model selection share a small validation partition. Equal epoch caps do not equalise parameter counts or computation. Graph kernels use discretised scalar feature labels and fixed topology. No clinical, causal, prospective or external-generalisation claim is supported. Future empirical work must verify the original source cohort, modality benefit, robust calibration, independent evaluation and licence conditions. Keep medical image processing in MIP and specialist spatial modelling in MMAI06.
