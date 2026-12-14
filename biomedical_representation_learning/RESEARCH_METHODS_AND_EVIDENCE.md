# Biomedical Representation Learning: Research Methods and Evidence

MMAI02 | **Status:** Source and teaching materials revised. Execution is pending.

The [README](README.md) links the six approved notebooks. This document describes the authored methods and scientific boundaries, not experimental findings.

## 1. Research Objective and Scope

Develop reproducible unimodal representations from first principles, comparing classical transformations, compact PyTorch encoders and self-supervised objectives. Maintain modality-specific measurement, timing, identity and independent evaluation units. The programme is a learning sequence, not a single patient cohort. See the [conceptual overview](images/study_overview.svg). MIP owns image-only processing and reusable imaging encoders; MMAI03 owns paired alignment and fusion; MMAI06 owns specialised omics and MMAI07 owns language-model training.

## 2. Data Sources, Cohort and Target Definitions

| Task | Default source and teaching target | Independent unit |
| --- | --- | --- |
| Classical | Mixed latent factors; binary latent class | Simulated latent group |
| Visual | Noisy calibrated phantoms; shape class | Phantom |
| Text | Fictional phrase families; current affirmation versus negated, historical/resolved or uncertain context | Phrase family |
| Temporal | Artificial oscillators; frequency class | Oscillator group |
| Physiological | Separate ECG-like, EEG-like, VEP, pupil and IMU simulations; task-specific controlled contrasts | Simulated group within each source |
| Motion | Abstract articulated chain; motion class | Simulated chain sequence |
| Structured | Independent numeric/categorical clinical-like table; simulated binary target | Simulated record |
| Molecular | Independent simulated assay counts; count-rate class | Simulated assay |
| SSL | Latent factors, separate shifted domain and next-sample simulation | Latent group or simulated sequence |

No genuine patient pairing or clinical cohort is constructed. Every default target and measurement is simulated. Optional branches are separate tasks:

- [PneumoniaMNIST](https://zenodo.org/records/6496656): official MedMNIST NPZ, release `zenodo:6496656`, checksum verified by the loader. Use `data/raw/medmnist/6496656/pneumoniamnist.npz`. The official train/validation/test splits and image-level labels are retained. Patient identifiers and physical pixel spacing are not available in this file; no patient-independent or calibrated geometry claim is made. Exact duplicate auditing is not a substitute for patient grouping. See [MedMNIST paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC9852451/). Confirm dataset-specific licence and source terms before acquisition.
- [PTB-XL 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/), CC BY 4.0: acquire the release in `data/raw/ptb-xl/1.0.3/`, including `ptbxl_database.csv`, `scp_statements.csv` and `records100/`. Twelve leads, 100 Hz, 1,000 samples per record in mV; use patient-grouped folds 1–8 for training, 9 for validation, 10 for test. The teaching target contrasts NORM-only with other diagnostic superclasses, not a validated disease diagnosis; records with no eligible diagnostic superclass are excluded. An optional cap per fold/class is explicitly recorded and is not the full dataset protocol.
- [BiomedBERT](https://huggingface.co/microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext/tree/1b3e7b435092c6f65dac0650f3d06df4866d6fd4): MIT-licensed frozen biomedical encoder, revision `1b3e7b435092c6f65dac0650f3d06df4866d6fd4`, local safetensors inference on fictional phrases. Biomedical pretraining is not clinical validation; pretraining exposure is unknown. No real clinical notes are sent to an external API.
- Optional MMAI01 synthetic cohort and MIP v1 image feature exchange use their own source identities, release, sample keys, partition and timing; neither is a prerequisite for the default experiments.

All optional original-data paths are disabled by default. Check source access, licence, storage and cloud processing permissions before use; restricted data must not be transferred to an unauthorised hosted runtime. Follow the [repository data guide](../data/README.md). No original datasets or weights were downloaded during development.

## 3. Data Preparation and Representations

Use group-disjoint partitions (approximately 60/20/20 at group level for the generated tasks). Fit imputation, scaling, vocabularies, IDF, decomposition, neural encoders and learned probes on training data only; validation controls selection. Apply frozen transforms to validation/test. Record source/release as strings, task and modality, ordered sample and group identifiers, split, ordered features and units, valid mask, representation/encoder and configuration. Save numeric arrays as NPZ without pickle and metadata as JSON. Invalid features are masked, not represented as genuinely observed measurements. Public stage writers accept only synthetic examples; optional original or proxy features remain in ignored processed caches.

The MIP exchange expects `manifest.json`, `features.npz` and a separately defined downstream reference in a permitted local `data/processed/mip_interfaces/` directory. The adapter calls the actual MMAI01 v1 geometry validator and checks exact source/release, patient/study identity, feature order, units, affine frame, model/processing versions, acquisition/availability and index time, split, fit partition, pooled representation and mask validity. Missing physical geometry is rejected, not invented. The MMAI01 optional input reads the existing stage 06 cohort, split, feature and data manifest through `cohort.load_manifest`; a validated one-to-one encounter join preserves original patient groups and feature order. No upstream producer is automatically executed.

## 4. Experimental Design and Evaluation

Within each task compare only compatible records, labels and splits. The classical benchmark selects configured logistic regression, SVM and random forest candidates by validation macro F1. Neural checkpoints are selected on validation loss; pooled embeddings then feed matched probes. Report accuracy, balanced accuracy, macro F1, class support and confusion counts; conditional cluster bootstrap intervals quantify test group sampling uncertainty where groups are available. The intervals are conditional on fitted models and do not capture all sources of uncertainty. Reconstruction, projection, physical measurement and temporal forecasting have separate metrics. Mask-based visual descriptors and mask-free neural encoders have different information budgets. Architecture comparisons are configured teaching comparisons, not compute-matched superiority trials. Report actual fit time and parameter counts where implemented. Do not select a model by test score.

## 5. Methods, Models and Configurations

### MMAI02.01 — Classical representations

[Notebook 01](code/notebooks/01_classical_features_dimensionality_reduction.ipynb) | [Figure](images/01_classical_features_dimensionality_reduction.svg). Median imputation, standard/robust/min–max scaling, PCA, FastICA, sparse dictionary coding and supervised classical baselines. PCA uses eigenvectors of the training covariance; reconstruction uses the frozen inverse projection. ICA component sign and order are ambiguous: match components to known latent factors using absolute correlations and assignment. Inspect held-out projection/reconstruction, distance and perturbation diagnostics. ICA convergence is a check, not guaranteed.

### MMAI02.02 — Visual encoders and imaging interfaces

[Notebook 02](code/notebooks/02_medical_visual_encoders_imaging_interfaces.ipynb) | [Figure](images/02_medical_visual_encoders_imaging_interfaces.svg). Controlled phantoms, intensity and co-occurrence texture descriptors, known masks, area `N × dy × dx`, volume `N × dz × dy × dx`, compact CNN and patch-based ViT with 32-dimensional pooled vectors. Distinguish mask-based calibrated measurements from pixel-only texture and learned embeddings. Optional PneumoniaMNIST benchmark and MIP exchange retain their distinct protocols.

### MMAI02.03 — Clinical text representations

[Notebook 03](code/notebooks/03_clinical_text_embeddings_language_encoders.ipynb) | [Figure](images/03_clinical_text_embeddings_language_encoders.svg). Train-only count and TF-IDF vocabulary, truncated SVD static token vectors, masked mean pooling, compact contextual transformer with positional embeddings. Keep padding and unknown tokens distinct. Held-out phrase-family tests separate affirmation, negation, temporality and uncertainty; padding invariance is checked. Optional frozen BiomedBERT compares content-token mean and CLS pooling. These narrow tasks do not demonstrate clinical reasoning.

### MMAI02.04 — Physiological, temporal and motion representations

[Notebook 04](code/notebooks/04_physiological_signals_temporal_motion_representations.ipynb) | [Figure](images/04_physiological_signals_temporal_motion_representations.svg). Domain-specific simulation with sampling rates, units, time/lead validity, causal filtering checks, Welch spectra and time-frequency plots. Compare CNN, dilated TCN, GRU and temporal transformer encoders; distinguish offline interpolation from causal operations. ECG-like interval/peak, EEG-like band power, VEP latency/amplitude, pupil blink masks and IMU magnitude descriptors have separate targets and provenance. Abstract graph convolution uses fixed adjacency and temporal pooling on `N × C × T × V`. Perturbation tests keep fitted probes fixed. PTB-XL provides an optional separate waveform branch.

### MMAI02.05 — Structured clinical, tabular and molecular representations

[Notebook 05](code/notebooks/05_structured_clinical_tabular_molecular_representations.ipynb) | [Figure](images/05_structured_clinical_tabular_molecular_representations.svg). Train-only imputation, scaling and one-hot vocabulary, explicit missingness, tabular MLP/transformer, categorical embedding with separate unknown/missing states. Independent count simulation uses library-size normalisation and log1p, a defined zero-library mask, train-only gene vocabulary and weighted token pooling. These are representations, not molecular mechanisms, biological pathway analysis or paired specimen data.

### MMAI02.06 — Self-supervised representation benchmarking

[Notebook 06](code/notebooks/06_self_supervised_representation_benchmarking.ipynb) | [Figure](images/06_self_supervised_representation_benchmarking.svg). Compare a Training-standardised input probe with PCA, a frozen random encoder, autoencoding, denoising, masked reconstruction and same-modality contrastive representations. The independent next-sample demonstration includes a persistence reference. For InfoNCE, paired augmentations are positive examples; same-group alternatives are excluded from the negative pool. Fit all local pretraining on training groups only. Freeze encoders for logistic probes across nested labelled-group budgets; compare a separately fitted supervised-small-data encoder. Validation labels are counted separately. Apply source-trained probes to an independent simulated shifted target without adaptation. Record effective rank, variance, cosine similarity, group-aware retrieval and duplicate audits. The registry describes source, representation, objective, exposure and configuration; it is not a clinical validation certificate.

## 6. Results and Comparative Analysis

**Pending execution.** No empirical training history, classification score, reconstruction result, clinical conclusion or external validation is claimed. On the previous revision, 37 isolated lightweight tests passed in a local CPU environment. The revised notebooks and modules were checked statically for Python syntax and figure references. FastICA emitted convergence warnings in a small test and PyTorch emitted a nested-tensor prototype warning. Review actual convergence and model diagnostics during Colab execution.

## 7. Robustness, Uncertainty and Additional Analyses

Perturbation examples cover feature distortion, lead/time/frame missingness, vocabulary OOV and text context, missing values and zero-library assays, limited labels, duplicate exposure, representation collapse and synthetic domain shift. Report task-specific robustness with unchanged fitted probes where appropriate. Do not interpret artificial perturbations as measured prevalence of clinical failures. Group bootstrap intervals and repeated label draws do not prove external generalisability. Original EEG, VEP, pupil, motion and molecular datasets require separate verified protocols.

## 8. Current Outputs and Reproducibility

Each stage writes flat numbered outputs under `output/`; the shared download helper packages only that stage. No empirical output is committed at initial development. Runtime examples:

| Stage | Current output contract |
| --- | --- |
| 01 | `01_features.npz`, `01_feature_manifest.json`, split, baseline/projection/robustness tables and plots |
| 02 | `02_visual_features.npz`, `02_visual_manifest.json`, imaging interface, QC, metrics and compute |
| 03 | `03_text_features.npz`, `03_text_manifest.json`, context/tokenisation checks, metrics and compute |
| 04 | Separate `04_<task>_features.npz` and manifests for signal, motion and five physiological branches; metrics, robustness, compute and figures |
| 05 | Separate tabular and molecular feature arrays/manifests, vocabulary/missingness, metrics and compute |
| 06 | `06_encoder_registry.json`, pretext histories, diagnostics, duplicate audit, source probes/label efficiency, shifted-domain and temporal metrics, compute and plots |

Stages 01–05 use `write_features`; stage 06 can import current compatible manifests via `load_features` and `ensure_stage_inputs`. Default stages remain independent, with optional inputs documented in the relevant notebooks. Optional original-data or checkpoint-derived feature caches are written under `data/processed/` (ignored), never to public stage ZIPs. A source cache is not permission to publish. Preserve seeds, exact runtime configuration, source and code revision when executing. See [optional dependencies](requirements-optional.txt); use PyTorch for new deep learning. The local tests used synthetic fixtures and a stub WFDB decoder, not actual PTB-XL or pretrained Transformers inference. Actual Colab, upstream artefact and original-source integration remain untested.

## 9. Discussion, Limitations and Future Work

The initial curriculum is a reproducible implementation design with independent tests, not a completed empirical study. Synthetic label generation can favour particular descriptors and does not establish clinical validity. The optional image split lacks patient identities; pretrained corpus exposure is unknown; MIP requires actual compatible producer artefacts; real EHR and physiological/molecular data require authorised source-specific validation. No fake patient pairs, cross-modal complementarity, clinical deployment, causal effect or generalisation claims are supported. Execute the notebooks in order, inspect convergence and provenance, and revise interpretation only from verified outputs. Subsequent subprojects retain their distinct scientific responsibilities.
