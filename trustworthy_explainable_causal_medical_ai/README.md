# Trustworthy, Explainable & Causal Medical AI

MMAI12 | Presented by Reza Saadatyar (2026).

**Status:** Implemented and reviewed at source level for an independent synthetic teaching route. Notebook execution, test execution and assessment of generated evidence are pending. No clinical results are claimed.

![MMAI12 conceptual overview](images/00_mmai12_overview.svg)

[Research Methods and Evidence](RESEARCH_METHODS_AND_EVIDENCE.md) · [Programme overview](../README.md) · [Data guidance](../data/README.md)

## 1. Dataset and Experimental Protocol

The default route generates fictional grouped binary records, independent classification and regression examples, known model functions, token sequences, structural causal cohorts and finite mock agent states locally. No raw medical data, external API or pretrained download is required. The feature blocks are synthetic analogues, not measured modalities. Each task has a separate reference and unit. Probability calibration and conformal calibration are not shared. The causal simulator supplies known effects for evaluation only. The mock agent oracle is fixed by fixture construction, not a clinical reference.

## 2. Experimental Programme

| ID | Notebook | Methods |
| --- | --- | --- |
| MMAI12.01 | [Scientific Evaluation, Statistical Inference and Responsible Medical AI](code/notebooks/01_scientific_evaluation_statistics_responsible_ai.ipynb) | Grouped logistic and prevalence baselines; paired group bootstrap, subgroup audit and shortcut control |
| MMAI12.02 | [Calibration, Bayesian Uncertainty and Deep Ensembles](code/notebooks/02_calibration_bayesian_uncertainty_ensembles.ipynb) | Temperature/isotonic scaling, ensemble, MC dropout, shift and reliability |
| MMAI12.03 | [Conformal Prediction, Distribution Shift and Selective Prediction](code/notebooks/03_conformal_shift_selective_prediction.ipynb) | LAC, deterministic APS/RAPS, residual/CQR horizon intervals, risk–coverage |
| MMAI12.04 | [Explainable AI, Feature Attribution and Counterfactual Evaluation](code/notebooks/04_explainable_ai_attribution_counterfactuals.ipynb) | Fixed-baseline Shapley, integrated gradients, concept/perturbation controls and grid recourse |
| MMAI12.05 | [Mechanistic Interpretability and LLM Explanation Faithfulness](code/notebooks/05_mechanistic_interpretability_llm_faithfulness.ipynb) | Controlled token model, probes, activation patches, SAE, scripted behavioural audit |
| MMAI12.06 | [Causal Inference, Confounding and Treatment-effect Estimation](code/notebooks/06_causal_inference_confounding_treatment_effects.ipynb) | G-computation, IPW, cross-fitted AIPW, T/DR meta-learners and sensitivity |
| MMAI12.07 | [Formal Verification, Temporal Logic and Accountable Agent Safety](code/notebooks/07_formal_verification_temporal_logic_agent_safety.ipynb) | Finite reachability, invariants, bounded progress, counterexamples and optional SMT |
| MMAI12.08 | [Automated Testing, Fault Injection and Integrated Trustworthiness Evaluation](code/notebooks/08_automated_testing_fault_injection_trustworthiness.ipynb) | Current-stage integration, independent fault oracle, combinatorial traces and metamorphic controls |

Stages 01–07 generate separate task-specific evidence. Stage 08 reads their current metric and configuration files without retraining. Earlier MMAI studies are not required.

## 3. Main Results

No full notebook execution or scientific validation has been performed. Figures show conceptual methods, not empirical findings. The notebooks calculate and save evidence on execution; results will be interpreted from compatible outputs afterwards.

## 4. Running and Reviewing the Study

1. Open [Notebook 01](code/notebooks/01_scientific_evaluation_statistics_responsible_ai.ipynb) in Colab or VS Code connected to Colab, then run stages 01–08 in order.
2. Use the existing [requirements](../requirements.txt) and compatible installed PyTorch. Default models are small and CPU-oriented. The optional Z3 example skips if z3-solver is unavailable; PRISM is discussed, not required.
3. Preserve each stage ZIP. In a fresh runtime upload the required `<study>_Notebook_<NN>_Outputs.zip` files to `/content`. Notebook 08 uses the shared restore interface. Do not mix partial current outputs with archived files.
4. Run focused checks using `python -m pytest tests/test_mmai12_trustworthiness.py` from the repository root. These tests are not full experiments.
5. Pin the intended code revision and settings for final runs. Do not choose models or thresholds using Test results.

## 5. Files and Saved Outputs

- [code/notebooks/](code/notebooks/): eight numbered scientific notebooks.
- [code/src/](code/src/): reusable scientific modules.
- [images/](images/): overview, eight notebook-opening SVGs, eight explanations of individual methods and the controlled token-model architecture.
- [output/](output/): stage-owned flat files produced on execution. Every stage writes `NN_metrics.csv` and `NN_config.json`; other artefacts are listed in the scientific document.

Reruns replace owned current files. No experimental outputs, restricted data or weights are distributed.

## 6. Interpretation and Scope

Discrimination, probability reliability, conformal coverage, attribution, mechanistic intervention, factual support, causal identification and finite-model guarantees are distinct. Simulator effects do not establish real treatment effects. The token classifier is not a medical LLM; scripted claims test observable behaviour only. The checker deliberately has incomplete evidence verification and must not be used for real decisions. No overall trustworthiness percentage, deployment, generalisation or comprehensive safety claim is supported. Real-data or pretrained integration remains optional future work subject to permissions, compatibility and independent evaluation.
