# Multimodal Medical Data Foundations

MMAI01 | Presented by Reza Saadatyar (2026).

**Status:** Planned; the study scaffold and initial documentation are present. No scientific implementation or experiment has been executed.

[Research Methods and Evidence](RESEARCH_METHODS_AND_EVIDENCE.md) · [Programme overview](../README.md)

## 1. Dataset and Experimental Protocol

Candidate data: Synthetic relational tables; MIMIC-IV/ED/CXR/ECG only with approved access and verified linkage; HEST-1k for specimen/spot schemas.

Planned evaluation: Integrity, missingness, time eligibility, duplicate/overlap audits and QC. Source releases, access, eligibility, analytical units and split design will be confirmed before the relevant experiments.

## 2. Experimental Programme

The approved learning sequence comprises 6 planned notebooks. These are planned filenames, not existing notebook links.

| ID | Scientific title | Planned filename (under `code/notebooks/`) |
| --- | --- | --- |
| MMAI01.01 | Mathematical, Statistical and Computational Foundations of Multimodal AI | `01_mathematical_statistical_computational_foundations.ipynb` |
| MMAI01.02 | Biomedical Modalities, Measurement Principles and Data Representation | `02_biomedical_modalities_and_representation.ipynb` |
| MMAI01.03 | Clinical Data Engineering, SQL, Electronic Health Records and Medical Text | `03_clinical_data_engineering_sql_ehr_text.ipynb` |
| MMAI01.04 | Imaging, Physiological Signals and Molecular Data Preparation | `04_imaging_signals_molecular_preparation.ipynb` |
| MMAI01.05 | Patient-level Linkage, Temporal Alignment and Missing Data | `05_patient_linkage_temporal_alignment_missing_data.ipynb` |
| MMAI01.06 | Multimodal Cohort Construction, Data Governance and Reproducibility | `06_multimodal_cohort_governance_reproducibility.ipynb` |

## 3. Main Results

No results have been generated. No performance or clinical claims are supported by the scaffold.

## 4. Running and Reviewing the Study

Begin with the [companion scientific document](RESEARCH_METHODS_AND_EVIDENCE.md) and [data guidance](../data/README.md). Learning prerequisites: None; teach Python, data and probability from zero.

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

Never manufacture cross-dataset patient pairs or reuse restricted identifiers in public artefacts. The study is intended for education and research; feasibility and claims depend on actual data, methods and evaluation.
