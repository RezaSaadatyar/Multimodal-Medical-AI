# Longitudinal AI, World Models & Virtual Patients

MMAI05 | Presented by Reza Saadatyar (2026).

**Status:** Initial scientific implementation prepared. Seven notebooks, scientific modules and conceptual figures are provided. Full notebook execution, main model training, empirical evaluation and clinical validation are pending. The study is educational and does not implement a clinical digital twin or treatment recommendation system.

![MMAI05 conceptual overview showing longitudinal histories, separate forecast and generation methods, and reliability evaluation](images/study_overview.svg)

[Research Methods and Evidence](RESEARCH_METHODS_AND_EVIDENCE.md) · [Programme overview](../README.md)

## 1. Dataset and Experimental Protocol

The default pathway uses independently simulated longitudinal data, with known reference states, asynchronous acquisition/release times, three correlated state proxies and fixed prediction origins. The principal forecast task uses horizons of 1, 3 and 6 simulated months. Train, Validation, Calibration and Test are patient-disjoint. Continuous state forecasting, known-system recovery, normative reference analysis, conditional trajectory generation and mathematical scenario simulation have distinct populations and endpoints.

The public [MIMIC-IV Clinical Database Demo 2.2](https://physionet.org/content/mimic-iv-demo/2.2/) is an optional laboratory schema and repeat-measurement inspection branch only. It is a 100-patient sample distributed under ODbL 1.0; it does not supply the default simulated forecast target. OASIS-3, ADNI, OAI and credentialled MIMIC-IV remain candidate sources, subject to individual access, release-specific terms, verified linkage and authorised storage/processing. No clinical data have been acquired or included. See [data access guidance](../data/README.md).

## 2. Experimental Programme

| ID | Scientific title | Notebook |
| --- | --- | --- |
| MMAI05.01 | Longitudinal Data, Irregular Time Series and Patient-state Representation | [01](code/notebooks/01_longitudinal_data_patient_state.ipynb) |
| MMAI05.02 | Statistical, Recurrent and Transformer-based Temporal Models | [02](code/notebooks/02_statistical_recurrent_transformer_temporal_models.ipynb) |
| MMAI05.03 | Continuous-time Dynamics, State-space Models and Neural ODEs | [03](code/notebooks/03_continuous_time_state_space_neural_odes.ipynb) |
| MMAI05.04 | Normative Modelling, Disease Trajectories and Patient Phenotypes | [04](code/notebooks/04_normative_disease_trajectories_phenotypes.ipynb) |
| MMAI05.05 | Prognostic World Models and JEPA-inspired Learning | [05](code/notebooks/05_prognostic_world_models_jepa.ipynb) |
| MMAI05.06 | Virtual Patients, Generative Cohorts and Digital Twins | [06](code/notebooks/06_virtual_patients_generative_cohorts_digital_twins.ipynb) |
| MMAI05.07 | In-silico Simulation, Prognostic Uncertainty and Longitudinal Evaluation | [07](code/notebooks/07_in_silico_simulation_prognostic_uncertainty.ipynb) |

The direct state forecast compares persistence, historical mean/trend, mixed effects, ridge, GRU-D-style decay, LSTM and a causal temporal Transformer, plus quantile forecasts. Separate experiments develop Kalman filtering and differentiable Neural ODEs, reference norms and trajectory clustering, JEPA-inspired latent prediction, conditional generative methods and patient-level conformal prediction. See the companion document for actual implementation choices and limitations.

## 3. Main Results

No main experiments have been executed. No performance values or clinical results are supplied. Focused local CPU tests exercised known-reference time alignment, patient separation, mathematical calculations, model gradients, masking, generation, interval definitions and scenario replay. Small synthetic interface tests were also performed at one training epoch with reduced configured populations, not the main experiments. Parquet round-trip and full Colab runtime verification remain pending. The figures are scientific schematics, not quantitative findings.

## 4. Running and Reviewing the Study

Start with [Notebook 01](code/notebooks/01_longitudinal_data_patient_state.ipynb). In a published checkout, open it in [Google Colab](https://colab.research.google.com/github/RezaSaadatyar/Multimodal-Medical-AI/blob/main/longitudinal_ai_world_models_virtual_patients/code/notebooks/01_longitudinal_data_patient_state.ipynb), or use VS Code connected to Colab. For a locally delivered file bundle, first incorporate its contents into the actual repository; the bundle is not a standalone replacement for Shared Core. Choose a fixed reviewed repository revision for all main runs. The setup cells use the existing helper in explicit fixed-checkout mode; update the checkout deliberately between experiments, not during a run. No routine package upgrade is performed. Install only missing compatible packages from the stage setup; `pyarrow` is needed for Parquet and `statsmodels` for mixed effects. Neural ODE integration uses native differentiable PyTorch RK4, not a compulsory `torchdiffeq` installation. Spline-based additive regression uses scikit-learn, not `pyGAM`. CPU is the default for the teaching settings; only the direct neural forecast exposes an optional CUDA setting. GPU and hosted Colab execution have not been verified.

Run in the learning order 01–07. Computational dependencies are narrower:

- 01 is independent; 02 consumes the 01 state arrays, manifest and split.
- 03 and 04 have their own simulated reference populations; no 02 output is required.
- 05 consumes 01 and the direct predictions/selection configuration from 02.
- 06 uses an independent conditional cohort and a separate known-system updating experiment.
- 07 consumes compatible 02–06 output files; it never reruns upstream training.

For independent Colab sessions, download the stage archive after each run and upload the required previous stage ZIPs to `/content` before a consumer runs. Archive names follow `longitudinal_ai_world_models_virtual_patients_Notebook_XX_Outputs.zip`. The existing `ensure_stage_inputs` refuses incomplete current sets and archive overwrites. Current stage outputs are replaced by rerunning their producer. If a partial set is present, inspect it rather than combining incompatible files. Only package permitted synthetic demonstration files. No restricted data, real identifiers or credentials belong in Git or the stage ZIPs.

Focused tests (from repository root):

```bash
python -m pytest -q tests/test_mmai05_longitudinal_ai.py
```

Tests use small synthetic fixtures and do not run the notebooks or download datasets.

## 5. Files and Saved Outputs

[Notebooks](code/notebooks/) · [Reusable scientific modules](code/src/) · [Editable figures](images/) · [Current output directory](output/) · [Focused tests](../tests/test_mmai05_longitudinal_ai.py)

| Stage | Required or meaningful current files in `output/` (generated at runtime) |
| --- | --- |
| 01 | `01_state_manifest.parquet`, `01_state_arrays.npz`, `01_longitudinal_split.parquet` |
| 02 | `02_temporal_predictions.parquet`, `02_forecast_metrics.csv`, `02_temporal_config.json`, `02_stress_predictions.parquet` |
| 03 | `03_latent_trajectories.npz`, `03_dynamics_metrics.csv`, `03_dynamics_config.json` |
| 04 | `04_normative_trajectories.parquet`, `04_phenotype_assignments.parquet`, `04_normative_metrics.csv` |
| 05 | `05_world_predictions.parquet`, `05_latent_metrics.csv`, `05_world_config.json`, `05_stress_predictions.parquet` |
| 06 | `06_synthetic_cohort.parquet`, `06_generation_metrics.csv`, `06_privacy_utility_metrics.csv` |
| 07 | `07_longitudinal_benchmark.csv`, `07_interval_metrics.csv`, `07_scenario_evaluation.csv`, `07_shift_metrics.csv`, `07_scenario_trace.csv` |

The stage-owned PNG plots are computed by their notebooks. None of the above runtime result files is included before execution. The [editable figures](images/) include the study overview, seven notebook-opening schematics and supplementary model diagrams. Empirical plots are generated at runtime. Models are trained within their producing stages; no downstream checkpoint is required by the default workflow.

## 6. Interpretation and Scope

Observational prediction, known-system state estimation, normative deviation, conditional cohort generation, individual-linked state updating and bounded simulator changes are not interchangeable evidence. A JEPA-inspired latent representation is not necessarily physiological; normative deviations are not diagnoses, clusters are not proven biological subtypes, and synthetic data are not automatically private. Coverage claims depend on the calibration protocol and distributional assumptions. The missing-modality and parameter-shift examples are synthetic stress tests, not clinical external validation. Model fitting and evaluation on a genuinely linked real cohort require a separate, source-specific protocol and authorised environment.
