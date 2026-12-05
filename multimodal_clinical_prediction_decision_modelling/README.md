# Multimodal Clinical Prediction & Decision Modelling

MMAI04 | Presented by Reza Saadatyar (2026).

This study develops the scientific and computational foundations of outcome-specific clinical prediction, from statistical risk models to multimodal neural models, time-to-event prognosis, multi-outcome clinical transformers and budget-constrained information acquisition. **Status:** Initial implementation; full notebook execution and scientific validation remain pending. The default experiments use explicitly simulated data, not clinical records. No clinical result is claimed.

![Conceptual workflow of the seven clinical prediction and decision modelling stages](images/study_overview.svg)

*Conceptual study overview. The figure describes methods and independent task branches, not experimental findings.*

[Research Methods and Evidence](RESEARCH_METHODS_AND_EVIDENCE.md) · [Programme overview](../README.md) · [Data guidance](../data/README.md)

## 1. Dataset and Experimental Protocol

The independent teaching paths are generated at runtime from seeded simulators. Stages 01–03 use linked fictional encounter records with repeated patient groups, dimensionless tabular, visual, ECG and text representations, a 24-hour prediction horizon and explicit acquisition/release times. A separate continuous response is defined for regression. Missing target values remain unknown. Stages 04, 05 and 06 have their own survival, time-bounded event and complete feature-cost scenarios. There are no fabricated pairings of external datasets. The only shifted cohort is independently simulated; it is not real external validation.

Group-disjoint Train/Validation/Test partitions are constructed for each task. Training fits learned preprocessing and models; validation chooses checkpoints/configurations, calibrates binary probabilities and fixes thresholds; Test reports frozen comparisons. The same validation partition is reused for selection and calibration, a limitation. Complete-case and available-input cohorts are distinguished. Outcome-specific metrics, censoring support, class and subgroup denominators, patient-clustered comparisons and simulated cost/coverage are retained.

Candidate sources (not acquired or selected clinical cohorts): [MIMIC-IV 3.1](https://physionet.org/content/mimiciv/3.1/), [MIMIC-IV-ED 2.2](https://physionet.org/content/mimic-iv-ed/2.2/), [MIMIC-IV-ECG 1.0](https://physionet.org/content/mimic-iv-ecg/1.0/), [MIMIC-CXR 2.1.0](https://physionet.org/content/mimic-cxr/2.1.0/) and [GDC](https://portal.gdc.cancer.gov/). Use only with appropriate access, licence, verified endpoint and permitted processing environment. The optional read-only prepared-exchange audit is not a source-specific clinical loader or a validated cross-repository pipeline. See the [PhysioNet access FAQ](https://physionet.org/about/faqs/), [online-service guidance](https://www.physionet.org/news/post/llm-responsible-use/) and [GDC access rules](https://gdc.cancer.gov/access-data/data-access-processes-and-tools).

## 2. Experimental Programme

| ID | Notebook | Scientific role and computational dependency |
| --- | --- | --- |
| MMAI04.01 | [Clinical Prediction Foundations, Targets and Experimental Protocols](code/notebooks/01_clinical_prediction_targets_protocols.ipynb) | Independent simulated linked cohort; index-time eligibility, labels, patient splits |
| MMAI04.02 | [Classical Clinical Risk Models and Statistical Baselines](code/notebooks/02_classical_clinical_risk_models.ipynb) | Stage 01 task/cohort/split; prior, logistic, forest, XGBoost, linear/ridge regression, calibration |
| MMAI04.03 | [Multimodal Diagnosis and Deep Clinical Prediction](code/notebooks/03_multimodal_diagnosis_deep_prediction.ipynb) | Stage 01 + matched Stage 02 comparator; unimodal, concatenation, gated and cross-attention models |
| MMAI04.04 | [Survival Analysis, Prognosis and Time-to-event Modelling](code/notebooks/04_survival_prognosis_time_to_event.ipynb) | Independent simulated time-to-event cohort; KM, Cox, forest, neural hazards, competing events |
| MMAI04.05 | [Multi-task Learning and Multi-outcome Clinical Transformers](code/notebooks/05_multitask_multioutcome_transformers.ipynb) | Independent time-bounded event cohort; matched single/multi-task PyTorch transformer heads |
| MMAI04.06 | [Active Feature Acquisition and Cost-aware Decision Modelling](code/notebooks/06_active_feature_acquisition_cost_aware_decisions.ipynb) | Independent complete simulator; bounded revelation, information gain, utility and contextual reward learning |
| MMAI04.07 | [Clinical Prediction Benchmarking, Calibration and Outcome Evaluation](code/notebooks/07_clinical_prediction_benchmark_calibration.ipynb) | Current compatible stages 02–06; no fitting, independent task-family evaluation |

## 3. Main Results

No full notebook runs or final experiments have been performed. The repository is intended to contain source code, teaching material and conceptual diagrams only at initial delivery. Numerical metrics and plots must be produced by executing the notebooks. Component-level checks on synthetic fixtures assess specified properties, not clinical performance or independent reproduction.

## 4. Running and Reviewing the Study

Start with [Notebook 01](code/notebooks/01_clinical_prediction_targets_protocols.ipynb) ([open in Colab](https://colab.research.google.com/github/RezaSaadatyar/Multimodal-Medical-AI/blob/main/multimodal_clinical_prediction_decision_modelling/code/notebooks/01_clinical_prediction_targets_protocols.ipynb)) in Google Colab or VS Code attached to a Colab runtime. Use the existing common [requirements](../requirements.txt), including `pyarrow` for Parquet, and install missing stage-specific packages from [requirements-optional.txt](requirements-optional.txt): XGBoost (02) and scikit-survival (04). Notebook setup installs these packages only if missing. The default teaching configurations use small models and can use CPU; the shared device helper selects CUDA when supported. Do not force an upgrade of the existing Torch/CUDA stack; restart if an imported package is replaced. Dependency compatibility in hosted Colab remains to be verified through actual owner runs.

Run 01–07 in the learning order. 04–06 can run independently of stages 01–03. The default path has no mandatory MMAI01–03 or MIP output dependency. Keep the repository revision and configuration fixed for final runs; the existing shared setup supports non-destructive synchronisation and explicit fixed-checkout operation. If reusing the same runtime, current files remain in `output/`. If starting a new session, upload the required ZIPs to `/content` before the consumer runs. They are named `multimodal_clinical_prediction_decision_modelling_Notebook_XX_Outputs.zip`. The restore helper refuses to overwrite existing or mix incomplete current outputs. Download only permitted synthetic teaching outputs. Ignored data and checkpoints are not backed up by Git.

The focused tests are in [test_mmai04_clinical_prediction.py](../tests/test_mmai04_clinical_prediction.py). Run from the repository root with `python -m pytest tests/test_mmai04_clinical_prediction.py`. No complete notebook run or restricted-data download is part of these tests.

## 5. Files and Saved Outputs

- [Notebooks](code/notebooks/), [study-specific modules](code/src/), [editable SVGs](images/), [current outputs](output/).
- [Scientific methods and evidence](RESEARCH_METHODS_AND_EVIDENCE.md) gives the detailed protocol, settings, file contracts, interpretation and limits.

| Producer | Required current artefacts under `output/` (generated at runtime) |
| --- | --- |
| 01 | `01_clinical_task.json`, `01_clinical_cohort.parquet`, `01_clinical_split.parquet` |
| 02 | `02_risk_predictions.parquet`, `02_risk_metrics.csv`, `02_risk_config.json` |
| 03 | `03_deep_predictions.parquet`, `03_deep_metrics.csv`, `03_deep_config.json`, `03_deep_state.pt` |
| 04 | `04_survival_cohort.parquet`, `04_survival_predictions.parquet`, `04_survival_metrics.csv`, `04_survival_config.json` |
| 05 | `05_multitask_predictions.parquet`, `05_multitask_metrics.csv`, `05_multitask_config.json`, `05_transformer_state.pt` |
| 06 | `06_acquisition_traces.parquet`, `06_risk_cost_metrics.csv`, `06_policy_config.json` |
| 07 | `07_clinical_benchmark.csv`, `07_calibration_metrics.csv`, `07_subgroup_metrics.csv`, `07_clinical_errors.parquet` |

Additional stage-prefixed tables, training histories, checkpoints and plots are generated by the notebooks. Reruns replace owned current files; consumers read exact filenames. No generated predictions, model weights, private records, temporary ZIPs or experimental results are distributed. Only reviewed permitted artefacts may be committed; the 50,000,000-byte per-file programme ceiling does not grant permission to publish restricted content.

## 6. Interpretation and Scope

This is a reproducible educational implementation, not an independently validated clinical model. Synthetic risk, survival, cost and uncertainty demonstrate methods and do not establish real-world performance, benefit, safety, transportability or fairness. Modality withholding is an artificial perturbation, attention is not causal attribution, and decision curves do not recommend treatment. Offline clinical policy learning would require a distinct logged-data and causal protocol. Real-data linkage, permissions, endpoint harmonisation, source-specific feature extraction, external validation and prospective assessment remain separate work. MIP retains image-only processing ownership; MMAI04 does not change MMAI01–03 or Shared Core.
