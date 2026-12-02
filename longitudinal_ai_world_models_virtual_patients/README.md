# Longitudinal AI, World Models & Virtual Patients

MMAI05 | Presented by Reza Saadatyar (2026).

**Status:** Planned; the study scaffold and initial documentation are present. No scientific implementation or experiment has been executed.

[Research Methods and Evidence](RESEARCH_METHODS_AND_EVIDENCE.md) · [Programme overview](../README.md)

## 1. Dataset and Experimental Protocol

Candidate data: OASIS-3/ADNI/OAI or MIMIC longitudinal records subject to access and valid time labels; synthetic known dynamics.

Planned evaluation: Horizon MAE/AUC, C-index, coverage/width, fidelity/diversity, privacy and downstream utility; no causal simulation claim. Source releases, access, eligibility, analytical units and split design will be confirmed before the relevant experiments.

## 2. Experimental Programme

The approved learning sequence comprises 7 planned notebooks. These are planned filenames, not existing notebook links.

| ID | Scientific title | Planned filename (under `code/notebooks/`) |
| --- | --- | --- |
| MMAI05.01 | Longitudinal Data, Irregular Time Series and Patient-state Representation | `01_longitudinal_data_patient_state.ipynb` |
| MMAI05.02 | Statistical, Recurrent and Transformer-based Temporal Models | `02_statistical_recurrent_transformer_temporal_models.ipynb` |
| MMAI05.03 | Continuous-time Dynamics, State-space Models and Neural ODEs | `03_continuous_time_state_space_neural_odes.ipynb` |
| MMAI05.04 | Normative Modelling, Disease Trajectories and Patient Phenotypes | `04_normative_disease_trajectories_phenotypes.ipynb` |
| MMAI05.05 | Prognostic World Models and JEPA-inspired Learning | `05_prognostic_world_models_jepa.ipynb` |
| MMAI05.06 | Virtual Patients, Generative Cohorts and Digital Twins | `06_virtual_patients_generative_cohorts_digital_twins.ipynb` |
| MMAI05.07 | In-silico Simulation, Prognostic Uncertainty and Longitudinal Evaluation | `07_in_silico_simulation_prognostic_uncertainty.ipynb` |

## 3. Main Results

No results have been generated. No performance or clinical claims are supported by the scaffold.

## 4. Running and Reviewing the Study

Begin with the [companion scientific document](RESEARCH_METHODS_AND_EVIDENCE.md) and [data guidance](../data/README.md). Learning prerequisites: MMAI01–04; MIP06/08/09 for image-derived states; MMAI12 UQ.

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

Temporal leakage, latent collapse, cohort fidelity/privacy and causal extrapolation limits are independent checks. The study is intended for education and research; feasibility and claims depend on actual data, methods and evaluation.
