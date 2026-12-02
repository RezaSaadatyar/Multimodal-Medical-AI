# Medical Vision-Language Models & Multimodal Generative AI

MMAI08 | Presented by Reza Saadatyar (2026).

**Status:** Planned; the study scaffold and initial documentation are present. No scientific implementation or experiment has been executed.

[Research Methods and Evidence](RESEARCH_METHODS_AND_EVIDENCE.md) · [Programme overview](../README.md)

## 1. Dataset and Experimental Protocol

Candidate data: MIMIC-CXR image/report, VQA-RAD/SLAKE, CT-RATE where available/licensed; genuine paired labels only.

Planned evaluation: Retrieval/VQA accuracy, finding F1, spatial localisation, unsupported claims, fidelity, resource use. Source releases, access, eligibility, analytical units and split design will be confirmed before the relevant experiments.

## 2. Experimental Programme

The approved learning sequence comprises 6 planned notebooks. These are planned filenames, not existing notebook links.

| ID | Scientific title | Planned filename (under `code/notebooks/`) |
| --- | --- | --- |
| MMAI08.01 | Vision-Language Foundations and Multimodal Tokenisation | `01_vision_language_foundations_tokenisation.ipynb` |
| MMAI08.02 | Visual Projectors, Cross-attention and Multimodal LLM Architectures | `02_visual_projectors_cross_attention_mllms.ipynb` |
| MMAI08.03 | Medical VLM Adaptation and Multimodal Instruction Tuning | `03_medical_vlm_adaptation_instruction_tuning.ipynb` |
| MMAI08.04 | Three-dimensional VLMs, Anatomical Grounding and Spatial Intelligence | `04_3d_vlms_anatomical_grounding.ipynb` |
| MMAI08.05 | Medical VQA, Report Generation and Multimodal Generative Models | `05_medical_vqa_report_generation_generative_models.ipynb` |
| MMAI08.06 | Groundedness, Hallucination, Generative Fidelity and VLM Benchmarking | `06_vlm_groundedness_hallucination_fidelity_benchmark.ipynb` |

## 3. Main Results

No results have been generated. No performance or clinical claims are supported by the scaffold.

## 4. Running and Reviewing the Study

Begin with the [companion scientific document](RESEARCH_METHODS_AND_EVIDENCE.md) and [data guidance](../data/README.md). Learning prerequisites: MMAI03/07; MIP11 visual tokens; MMAI09 evidence optional.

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

Spatial grounding and report factuality require independent reference; do not invent patient observations. The study is intended for education and research; feasibility and claims depend on actual data, methods and evaluation.
