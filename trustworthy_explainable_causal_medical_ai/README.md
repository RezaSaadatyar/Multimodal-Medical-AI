# Trustworthy, Explainable & Causal Medical AI

MMAI12 | Presented by Reza Saadatyar (2026).

**Status:** Planned; the study scaffold and initial documentation are present. No scientific implementation or experiment has been executed.

[Research Methods and Evidence](RESEARCH_METHODS_AND_EVIDENCE.md) · [Programme overview](../README.md)

## 1. Dataset and Experimental Protocol

Candidate data: Synthetic known effects/shortcuts/faults; held-out clinical predictions, calibration sets, small open-weight models and mock tools.

Planned evaluation: Coverage/width, Brier/NLL, subgroup errors, intervention effects, causal recovery/balance, invariant violations and fault detection. Source releases, access, eligibility, analytical units and split design will be confirmed before the relevant experiments.

## 2. Experimental Programme

The approved learning sequence comprises 8 planned notebooks. These are planned filenames, not existing notebook links.

| ID | Scientific title | Planned filename (under `code/notebooks/`) |
| --- | --- | --- |
| MMAI12.01 | Scientific Evaluation, Statistical Inference and Responsible Medical AI | `01_scientific_evaluation_statistics_responsible_ai.ipynb` |
| MMAI12.02 | Calibration, Bayesian Uncertainty and Deep Ensembles | `02_calibration_bayesian_uncertainty_ensembles.ipynb` |
| MMAI12.03 | Conformal Prediction, Distribution Shift and Selective Prediction | `03_conformal_shift_selective_prediction.ipynb` |
| MMAI12.04 | Explainable AI, Feature Attribution and Counterfactual Evaluation | `04_explainable_ai_attribution_counterfactuals.ipynb` |
| MMAI12.05 | Mechanistic Interpretability and LLM Explanation Faithfulness | `05_mechanistic_interpretability_llm_faithfulness.ipynb` |
| MMAI12.06 | Causal Inference, Confounding and Treatment-effect Estimation | `06_causal_inference_confounding_treatment_effects.ipynb` |
| MMAI12.07 | Formal Verification, Temporal Logic and Accountable Agent Safety | `07_formal_verification_temporal_logic_agent_safety.ipynb` |
| MMAI12.08 | Automated Testing, Fault Injection and Integrated Trustworthiness Evaluation | `08_automated_testing_fault_injection_trustworthiness.ipynb` |

## 3. Main Results

No results have been generated. No performance or clinical claims are supported by the scaffold.

## 4. Running and Reviewing the Study

Begin with the [companion scientific document](RESEARCH_METHODS_AND_EVIDENCE.md) and [data guidance](../data/README.md). Learning prerequisites: Cross-cutting from MMAI01; use earlier task predictions and agents selectively.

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

Causal identification, model-internal intervention, factual grounding and formal guarantees are separate evidence categories. The study is intended for education and research; feasibility and claims depend on actual data, methods and evaluation.
