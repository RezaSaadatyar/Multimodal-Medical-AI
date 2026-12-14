# Multimodal Medical Data Foundations

MMAI01 | Presented by Reza Saadatyar (2026).

This study develops the mathematical, biomedical, computational and data-governance foundations required for multimodal medical AI, from Python and numerical reasoning to time-eligible encounter linkage and reproducibly loadable cohorts.

**Status:** Source and teaching materials revised. Execution of the revised notebooks and tests is pending. The study uses synthetic examples.

![MMAI01 conceptual learning programme and actual data dependencies](images/study_overview.svg)

[Research Methods and Evidence](RESEARCH_METHODS_AND_EVIDENCE.md) · [Programme overview](../README.md) · [Data access and storage](../data/README.md)

## 1. Dataset and Experimental Protocol

The study uses deterministic or seeded numerical examples, independent simulated biomedical representations and a fictional relational EHR source (synthetic release 1.0). The latter contains patient, encounter, event, diagnosis, laboratory and note relations; it provides deliberately constructed identity/time defects and repeated encounters for reference testing. The fictional binary outcome is not a medical disease model. No clinical records or actual MIP features are included.

In the linked teaching example, encounter is the observation unit and patient is the independent group. Eligible acquisitions must occur within the declared six-hour lookback and be available by the index; unknown/censored outcomes are not negative labels. The 24-hour fictional outcome horizon and source keys are retained. Grouped Train/Validation/Test assignment and Train-only preprocessing apply to the cohort demonstration. Independent array examples are not paired with the relational cohort.

Potential sources for later authorised work include MIMIC-IV/ED/CXR/ECG and HEST-1k. Actual release, permissions, patient/specimen correspondence and cloud/storage eligibility must be checked before acquisition. See the [PhysioNet access guide](https://physionet.org/about/faqs/), [responsible use guidance](https://www.physionet.org/news/post/llm-responsible-use/) and [HEST documentation](https://hest.readthedocs.io/en/latest/tutorials/2-Interacting-with-HEST-1k.html).

## 2. Experimental Programme

| ID | Notebook | Runtime |
| --- | --- | --- |
| MMAI01.01 | [Mathematical, Statistical and Computational Foundations of Multimodal AI](code/notebooks/01_mathematical_statistical_computational_foundations.ipynb) | [Colab](https://colab.research.google.com/github/RezaSaadatyar/Multimodal-Medical-AI/blob/main/multimodal_medical_data_foundations/code/notebooks/01_mathematical_statistical_computational_foundations.ipynb) |
| MMAI01.02 | [Biomedical Modalities, Measurement Principles and Data Representation](code/notebooks/02_biomedical_modalities_and_representation.ipynb) | [Colab](https://colab.research.google.com/github/RezaSaadatyar/Multimodal-Medical-AI/blob/main/multimodal_medical_data_foundations/code/notebooks/02_biomedical_modalities_and_representation.ipynb) |
| MMAI01.03 | [Clinical Data Engineering, SQL, Electronic Health Records and Medical Text](code/notebooks/03_clinical_data_engineering_sql_ehr_text.ipynb) | [Colab](https://colab.research.google.com/github/RezaSaadatyar/Multimodal-Medical-AI/blob/main/multimodal_medical_data_foundations/code/notebooks/03_clinical_data_engineering_sql_ehr_text.ipynb) |
| MMAI01.04 | [Imaging, Physiological Signals and Molecular Data Preparation](code/notebooks/04_imaging_signals_molecular_preparation.ipynb) | [Colab](https://colab.research.google.com/github/RezaSaadatyar/Multimodal-Medical-AI/blob/main/multimodal_medical_data_foundations/code/notebooks/04_imaging_signals_molecular_preparation.ipynb) |
| MMAI01.05 | [Patient-level Linkage, Temporal Alignment and Missing Data](code/notebooks/05_patient_linkage_temporal_alignment_missing_data.ipynb) | [Colab](https://colab.research.google.com/github/RezaSaadatyar/Multimodal-Medical-AI/blob/main/multimodal_medical_data_foundations/code/notebooks/05_patient_linkage_temporal_alignment_missing_data.ipynb) |
| MMAI01.06 | [Multimodal Cohort Construction, Data Governance and Reproducibility](code/notebooks/06_multimodal_cohort_governance_reproducibility.ipynb) | [Colab](https://colab.research.google.com/github/RezaSaadatyar/Multimodal-Medical-AI/blob/main/multimodal_medical_data_foundations/code/notebooks/06_multimodal_cohort_governance_reproducibility.ipynb) |

The learning order is 01–06. Notebooks 01, 02, 03 and 04 are computationally independent. Notebook 05 consumes the current stage 03 cohort and candidate events. Notebook 06 consumes the stage 03 cohort plus stage 05 selected event metadata and availability masks.

Each notebook pairs the numbered workflow with expandable methods and a supplementary teaching diagram. Notebook 01 gives each fitted model and baseline a separate cell. The scientific modules under [code/src/](code/src/) separate numerical foundations, representation validation, relational SQL, individual modality preparation, time-aware linkage and cohort construction. All new trainable deep-learning examples use PyTorch; the remaining tasks use appropriate scientific and data-engineering libraries.

## 3. Main Results

On the previous source revision, nine lightweight synthetic tests and a small CSV handoff through stages 03, 05 and 06 passed. Those checks covered numerical agreement, array and schema validation, SQL joins, time-aware selection, grouped splitting, training-only fitting and manifest recovery. The revised source has been checked statically. Full Colab execution and results for this revision are pending.

## 4. Running and Reviewing the Study

Use Google Colab or VS Code attached to Colab. Start with [Notebook 01 in Colab](https://colab.research.google.com/github/RezaSaadatyar/Multimodal-Medical-AI/blob/main/multimodal_medical_data_foundations/code/notebooks/01_mathematical_statistical_computational_foundations.ipynb). Each notebook starts with repository checkout and shared environment setup. A CPU is sufficient for the teaching-scale examples; the existing compatible PyTorch/CUDA installation should not be routinely upgraded. Install only missing compatible packages listed in [requirements.txt](../requirements.txt).

Execute the notebooks in the numbered learning order. For a new runtime, restore the required current stage ZIP using the existing Core helper. Stage-owned current files are replaced on rerun; the ZIP is a recovery aid and remains outside Git. No historical fallback or automatic experiment rerun is used. Record the actual code revision and runtime environment for final execution.

To repeat the independent lightweight tests from the repository root:

```bash
python -m pytest -q tests/test_mmai01_foundations.py
```

Do not download, upload or process restricted datasets in an unauthorised environment. The independent synthetic path does not require MIP, credentials or real patient records.

## 5. Files and Saved Outputs

| Location | Responsibility |
| --- | --- |
| [code/notebooks/](code/notebooks/) | Six implemented learning stages |
| [code/src/](code/src/) | Six reusable scientific Python modules |
| [images/](images/) | One study overview, six notebook overview SVGs and six supplementary teaching SVGs |
| [output/](output/) | Stage-owned runtime tables, arrays, manifests and computed plots |
| [Independent tests](../tests/test_mmai01_foundations.py) | Numerical and synthetic scientific reference checks |
| [Research Methods and Evidence](RESEARCH_METHODS_AND_EVIDENCE.md) | Detailed protocol, methods, limitations and output contracts |

Key interfaces to be generated during execution:

| Producer | Required or representative outputs |
| --- | --- |
| 01 | `01_numerical_examples.csv`, `01_foundation_checks.csv`, synthetic inference and model metrics |
| 02 | `02_modality_schema.json`, `02_modality_qc.csv`, measurement catalogue |
| 03 | `03_cohort.csv`, `03_events.csv`, relational source tables and join audits |
| 04 | `04_modality_arrays.npz`, `04_modality_manifest.json`, QC and simulated MIP interface |
| 05 | `05_pairs.csv`, `05_availability.csv`, linkage audit and known-reference comparisons |
| 06 | `06_cohort.csv`, `06_split.csv`, `06_features.csv`, `06_data_manifest.json`, accounting and coverage |

The source revision includes the notebooks and editable diagrams. The listed runtime files are generated when the corresponding notebook is run.

## 6. Interpretation and Scope

MMAI01 supports education and reproducible data-method development. It does not establish medical prediction accuracy, clinical utility, prospective validation, external generalisation or causal effects. A simulated selected event is metadata, not evidence of an existing corresponding image, waveform or actual patient record. Independent datasets must not be paired by row order, apparent similarity or shared labels. The MIP v1 interface is optional and has only a simulated reference example. Future real-data experiments require source-specific verification, permissions and distinct scientific evaluation.
