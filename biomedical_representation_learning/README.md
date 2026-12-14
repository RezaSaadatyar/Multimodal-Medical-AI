# Biomedical Representation Learning

MMAI02 | Presented by Reza Saadatyar (2026).

**Status:** Initial implementation. Six notebooks, reusable code, conceptual figures and optional source interfaces have been authored. Full notebook execution and scientific validation are pending. No clinical findings are claimed.

![Conceptual learning sequence](images/study_overview.svg)

[Research Methods and Evidence](RESEARCH_METHODS_AND_EVIDENCE.md) · Programme: [Multimodal Medical AI](https://github.com/RezaSaadatyar/Multimodal-Medical-AI)

## 1. Dataset and Experimental Protocol

Each task has an independent deterministic synthetic source, reference target and group-disjoint train/validation/test split. No sources are paired across modalities. Training fits transformations and models; validation selects configurations or checkpoints; test is reserved for reporting. The image path uses calibrated synthetic masks, the text path uses fictional phrases, and signal/motion use artificial oscillators and articulated chains. The tabular and molecular examples are independent simulations. These are teaching experiments, not clinical benchmarks.

Candidate real sources include [MedMNIST](https://medmnist.com/), [PTB-XL 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/), [BiomedBERT](https://huggingface.co/microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext), authorised MMAI01 clinical features and compatible MIP feature artefacts. Access, licence and cloud-processing permissions must be confirmed before use. Optional loaders and benchmark paths are implemented but have not been run with original datasets or model weights. No clinical dataset or checkpoint has been downloaded.

## 2. Experimental Programme

| ID | Scientific title | Notebook |
| --- | --- | --- |
| MMAI02.01 | Feature Engineering, Dimensionality Reduction and Classical Representations | [01](code/notebooks/01_classical_features_dimensionality_reduction.ipynb) |
| MMAI02.02 | Medical Visual Encoders and Quantitative Imaging Interfaces | [02](code/notebooks/02_medical_visual_encoders_imaging_interfaces.ipynb) |
| MMAI02.03 | Clinical Text Embeddings and Biomedical Language Encoders | [03](code/notebooks/03_clinical_text_embeddings_language_encoders.ipynb) |
| MMAI02.04 | Physiological Signals, Temporal and Motion Representations | [04](code/notebooks/04_physiological_signals_temporal_motion_representations.ipynb) |
| MMAI02.05 | Structured Clinical, Tabular and Molecular Representations | [05](code/notebooks/05_structured_clinical_tabular_molecular_representations.ipynb) |
| MMAI02.06 | Self-supervised Learning and Unimodal Representation Benchmarking | [06](code/notebooks/06_self_supervised_representation_benchmarking.ipynb) |

The default notebooks use controlled synthetic references; independent optional branches provide source-specific interfaces. See the detailed methods document for methods and limitations.

## 3. Main Results

Pending full execution. No empirical performance, training history, clinical comparison or independent validation is available. Thirty-seven small independent tests passed in the local CPU environment; these establish only the behaviours exercised by the tests.

## 4. Running and Reviewing the Study

Use the existing repository checkout and shared Colab setup. Open notebooks 01–06 in sequence; the default synthetic experiments do not require MIP or previous notebook outputs. Notebook 05 optionally consumes MMAI01 stage 06; notebook 06 optionally imports current representation manifests from stages 01–05. Use the shared stage-output helpers to download or restore permitted current outputs. Do not rerun upstream experiments implicitly.

The base environment uses the repository requirements, NumPy, pandas, SciPy, scikit-learn, Matplotlib and PyTorch. For optional PTB-XL and BiomedBERT paths, install only the required compatible packages from [requirements-optional.txt](requirements-optional.txt) in a permitted runtime; do not routinely upgrade the Colab PyTorch/CUDA stack. The synthetic paths need no pretrained weights or original datasets. Enable real-source branches explicitly after verifying access, licences and cloud-processing permissions. See the methods document for paths and source versions.

Run `python -m pytest tests/test_mmai02_representations.py` from the repository root for independent lightweight tests. This does not run the notebooks. Full Colab integration has not been tested.
## 5. Files and Saved Outputs

| Location | Responsibility |
| --- | --- |
| [code/notebooks/](code/notebooks/) | Six authored teaching notebooks |
| [code/src/](code/src/) | Six reusable study modules |
| [images/](images/) | Overview, six notebook-opening SVGs and seven supplementary model diagrams |
| [output/](output/) | Stage-prefixed runtime files; no results included |
| [Research Methods and Evidence](RESEARCH_METHODS_AND_EVIDENCE.md) | Scientific design, implemented methods and limitations |

Each stage is designed to generate current flat-prefixed files. Numeric arrays use NPZ without pickle; JSON manifests record synthetic provenance. Shared Core packages the stage outputs for permitted storage. No clinical records, real embeddings, pretrained weights or synthetic test artefacts are included.

## 6. Interpretation and Scope

Unimodal evidence is not evidence that modalities add complementary information. Synthetic measurements and targets do not establish clinical validity. The authored curriculum is an initial implementation, not evidence of successful training or clinical validity. Real EEG, VEP, pupil, IMU, EHR and omics experiments require separate compatible and authorised sources; their default references are simulated. MMAI03 owns genuine cross-modal alignment, MMAI06 specialised omics, and MMAI07 language-model training. MIP retains image-only processing ownership.
