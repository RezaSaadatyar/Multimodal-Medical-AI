# Medical Vision-Language Models & Multimodal Generative AI

MMAI08 | Presented by Reza Saadatyar (2026).

An educational and research-oriented programme covering image–language tokenisation, visual connectors, VLM adaptation, volumetric grounding, visual question answering, report generation and independent reference evaluation. The small 2D and 3D experiments have deterministic synthetic reference mechanisms. SmolVLM is a separate genuine pretrained general VLM route, with an optional permitted radiology VQA branch.

**Status:** Revised notebook, figure and evaluation structure; full notebook execution, model training, clinical-data integration and scientific validation remain pending. Pretrained and optional GPU branches require runtime verification. No patient-level findings are claimed.

![MMAI08 conceptual research programme](images/00_mmai08_overview.svg)

[Research Methods and Evidence](RESEARCH_METHODS_AND_EVIDENCE.md) · [Programme overview](../README.md)

## 1. Dataset and Experimental Protocol

- The independent 2D phantom source `phantoms-v1` generates two noisy views per case and two independent region labels. Use case-disjoint Train, Validation and Test partitions. Each stage uses a recorded independent seed; do not compare unrelated tasks as if they used the same cohort.
- `volume-v1` supplies synthetic 3D region masks and an explicit anisotropic voxel-to-world affine. Physical measurements describe synthetic objects only.
- Optional [VQA-RAD derivative](https://huggingface.co/datasets/flaviagiammarino/vqa-rad), listed CC0-1.0, is a genuine image–question–answer source. Its card documents overlapping original train/test images. The optional branch uses pinned dataset revision `bcf91e7654fb9d51c8ab6a5b82cacf3fafd2fae9`, groups exact and approximate visual duplicates before a custom split, and does not certify patient independence. Review original [OSF source](https://osf.io/89kps/) and runtime permission first. Do not publish record-level data or generated clinical text.
- [SLAKE](https://www.med-vqa.com/slake/), [MIMIC-CXR](https://physionet.org/content/mimic-cxr/2.1.0/) and [CT-RATE](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE) remain candidate sources; access, rights, pairing and reference validation are not assumed. PhysioNet restricts sharing with third-party online services. CT-RATE declares CC BY-NC-SA and requires terms acceptance. Do not send restricted data to an unauthorised hosted environment.

## 2. Experimental Programme

| ID | Notebook | Methods and task |
| --- | --- | --- |
| MMAI08.01 | [Vision-Language Foundations and Multimodal Tokenisation](code/notebooks/01_vision_language_foundations_tokenisation.ipynb) | Patch and text tokens, dual encoder, symmetric multi-positive loss, ridge baseline, fixed galleries |
| MMAI08.02 | [Visual Projectors, Cross-attention and Multimodal LLM Architectures](code/notebooks/02_visual_projectors_cross_attention_mllms.ipynb) | Prefix and cross-attention tiny causal models, assistant-only loss, modality controls |
| MMAI08.03 | [Medical VLM Adaptation and Multimodal Instruction Tuning](code/notebooks/03_medical_vlm_adaptation_instruction_tuning.ipynb) | Actual pinned SmolVLM processor and inference; connector, LoRA, optional QLoRA/full SFT and public VQA |
| MMAI08.04 | [Three-dimensional VLMs, Anatomical Grounding and Spatial Intelligence](code/notebooks/04_3d_vlms_anatomical_grounding.ipynb) | Affine-aware slice-pooled, volumetric and query/coordinate grounders; physical measurements and synthetic allometry |
| MMAI08.05 | [Medical VQA, Report Generation and Multimodal Generative Models](code/notebooks/05_medical_vqa_report_generation_generative_models.ipynb) | Image-conditioned QA and autoregressive structured reports; optional frozen inference; MIP07 fidelity interface |
| MMAI08.06 | [Groundedness, Hallucination, Generative Fidelity and VLM Benchmarking](code/notebooks/06_vlm_groundedness_hallucination_fidelity_benchmark.ipynb) | Exact prediction rosters, independent claim checks, Validation-fitted calibration and abstention, paired group comparisons |

## 3. Main Results

The notebook structure, Python source and SVG links were checked statically. Full notebooks, tests and model training were not run during this revision. No empirical model performance is reported. Tests concern small numerical and interface examples, not clinical performance, and do not establish pretrained integration or hosted runtime compatibility.

## 4. Running and Reviewing the Study

Read the notebooks in numbered order. Stages 01–05 use independently generated task data and can run independently. Stage 06 restores their compatible current outputs and performs evaluation without refitting. Start with CPU/GPU as available for 01/02; a supported GPU is strongly preferred for 03 and required by the supplied adaptation route; use GPU for 04/05 training if available. Stage 06 mainly needs CPU. It checks prediction and reference rosters before scoring. The binary QA abstention threshold is fitted on matched Validation probabilities and applied to Test. Use the repository's existing Colab checkout and `setup_colab` workflow. In Notebook 03, run every enabled model cell before saving the synthetic stage. Each rerun of an enabled model gets a fresh checkpoint path. Run the separately stored radiology VQA branch after saving the synthetic results. Pin the actual final run revision; do not change source mid-experiment.

Check the existing Colab environment, install only missing compatible packages from the [root requirements](../requirements.txt) and [study requirements](requirements-vision-language.txt), and run `pip check`. Do not routinely reinstall torch, torchvision or CUDA. The requirements are candidate ranges, not a verified lock. The optional QLoRA path requires an actual compatible bitsandbytes backend; do not treat a failed four-bit branch as ordinary LoRA. See the [methods document](RESEARCH_METHODS_AND_EVIDENCE.md) for model revision and cache recovery. Small smoke checks: from the repository root run `python -m pytest -q tests/test_mmai08_vision_language_models.py`. The pretrained processor test requires an explicitly supplied local cache; full runs are not tests.

Save each permitted stage ZIP outside the repository and upload it to `/content` in a fresh Colab session when needed. Stage 06 calls the existing `ensure_stage_inputs` for exact required flat files. Do not combine incomplete outputs with a ZIP. Do not upload restricted data. The optional VQA-RAD branch stores its local outputs separately from the study ZIP; those results are not automatically included in stage 06. Model weights and multi-file processors are stored under `data/processed/mmai08_pretrained/`, not in Git or stage ZIPs. Preserve permitted durable caches before restarting Colab.

## 5. Files and Saved Outputs

| Stage | Required current artefacts for stage 06 |
| --- | --- |
| 01 | `01_pair_manifest.parquet`, `01_pair_split.parquet`, `01_token_interface.json`, `01_retrieval_predictions.parquet` |
| 02 | `02_qa_reference.parquet`, `02_modality_control_predictions.parquet`, `02_vlm_architecture_config.json` |
| 03 | `03_instruction_data.parquet`, `03_vlm_config.json`, `03_model_artifacts.json`, `03_vlm_predictions.parquet`, `03_resource_metrics.csv` (explicit optional omission if stage cannot run) |
| 04 | `04_volume_manifest.parquet`, `04_spatial_grounding_predictions.parquet`, `04_measurement_provenance.parquet`, `04_spatial_config.json` |
| 05 | `05_vqa_predictions.parquet`, `05_report_predictions.parquet`, `05_vqa_reference.parquet`, `05_report_reference.parquet`, `05_generative_fidelity_metrics.csv`, `05_generation_config.json` |
| 06 | `06_vlm_benchmark.csv`, `06_grounding_factuality_errors.parquet`, `06_abstention_metrics.csv`, `06_paired_control_metrics.csv`, `06_risk_coverage.csv`, `06_calibration_bins.csv`, optional `06_resource_comparison.csv`, `06_evaluation_config.json` |

Other stage-owned training histories and metric summaries are generated at runtime. [Study source modules](code/src/) contain import-safe functions. [Images](images/) contains an overview, six notebook-opening schematics, model diagrams and three protocol figures. The notebooks produce empirical plots at runtime. Output files are not distributed at initial development. Each stage overwrites its owned current files; inspect failed or partial runs before restoring or consuming them.

## 6. Interpretation and Scope

Semantic retrieval is distinct from generative VLM performance. Tiny trained models are educational prototypes, and SmolVLM is not a dedicated medical foundation model. The optional public VQA route is a custom visual-group-disjoint benchmark, not patient-disjoint external evaluation. The 3D grounder is a region-conditioned localisation model, not a pretrained 3D VLM. Conditional VAE, diffusion and flow-matching mechanisms are explained, while MIP07 owns their image-generation experiments; the implemented synthetic fidelity control applies a deterministic blur to a phantom. A trained image generator is outside the default MMAI08 path. The specialist MIP interfaces require compatible verified producers. Neither image fidelity nor report fluency establishes medical truth. Clinical validity, medical reasoning, pretraining contamination and human adjudication remain open.
