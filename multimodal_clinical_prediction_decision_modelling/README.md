# Multimodal Clinical Prediction & Decision Modelling

MMAI04 | Presented by Reza Saadatyar (2026).

**Status:** Planned; the study scaffold and initial documentation are present. No scientific implementation or experiment has been executed.

[Research Methods and Evidence](RESEARCH_METHODS_AND_EVIDENCE.md) · [Programme overview](../README.md)

## 1. Dataset and Experimental Protocol

Candidate data: MIMIC-IV/ED/ECG/CXR authorised time-bounded cohort; TCGA/GDC or trial/RT data only with compatible endpoints; synthetic cost scenarios.

Planned evaluation: AUROC/AUPRC, minority recall, C-index, horizon calibration, risk-cost, negative transfer and external evaluation. Source releases, access, eligibility, analytical units and split design will be confirmed before the relevant experiments.

## 2. Experimental Programme

The approved learning sequence comprises 7 planned notebooks. These are planned filenames, not existing notebook links.

| ID | Scientific title | Planned filename (under `code/notebooks/`) |
| --- | --- | --- |
| MMAI04.01 | Clinical Prediction Foundations, Targets and Experimental Protocols | `01_clinical_prediction_targets_protocols.ipynb` |
| MMAI04.02 | Classical Clinical Risk Models and Statistical Baselines | `02_classical_clinical_risk_models.ipynb` |
| MMAI04.03 | Multimodal Diagnosis and Deep Clinical Prediction | `03_multimodal_diagnosis_deep_prediction.ipynb` |
| MMAI04.04 | Survival Analysis, Prognosis and Time-to-event Modelling | `04_survival_prognosis_time_to_event.ipynb` |
| MMAI04.05 | Multi-task Learning and Multi-outcome Clinical Transformers | `05_multitask_multioutcome_transformers.ipynb` |
| MMAI04.06 | Active Feature Acquisition and Cost-aware Decision Modelling | `06_active_feature_acquisition_cost_aware_decisions.ipynb` |
| MMAI04.07 | Clinical Prediction Benchmarking, Calibration and Outcome Evaluation | `07_clinical_prediction_benchmark_calibration.ipynb` |

## 3. Main Results

No results have been generated. No performance or clinical claims are supported by the scaffold.

## 4. Running and Reviewing the Study

Begin with the [companion scientific document](RESEARCH_METHODS_AND_EVIDENCE.md) and [data guidance](../data/README.md). Learning prerequisites: MMAI01–03; MMAI12 for causal/UQ methods.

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

Use a frozen outcome-specific test, class-aware metrics and calibrated deferral; treatment effect is a separate estimand. The study is intended for education and research; feasibility and claims depend on actual data, methods and evaluation.
