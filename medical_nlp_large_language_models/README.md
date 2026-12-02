# Medical Natural Language Processing & Large Language Models

MMAI07 | Presented by Reza Saadatyar (2026).

**Status:** Planned; the study scaffold and initial documentation are present. No scientific implementation or experiment has been executed.

[Research Methods and Evidence](RESEARCH_METHODS_AND_EVIDENCE.md) · [Programme overview](../README.md)

## 1. Dataset and Experimental Protocol

Candidate data: Publicly licensed biomedical corpora, suitable medical QA/instructions, authorised notes; synthetic cases for negation and time.

Planned evaluation: Task F1/accuracy, perplexity where meaningful, factual support, calibration, memory/latency; no faithful reasoning claims. Source releases, access, eligibility, analytical units and split design will be confirmed before the relevant experiments.

## 2. Experimental Programme

The approved learning sequence comprises 6 planned notebooks. These are planned filenames, not existing notebook links.

| ID | Scientific title | Planned filename (under `code/notebooks/`) |
| --- | --- | --- |
| MMAI07.01 | Natural Language Processing, Tokenisation and Text Representations | `01_nlp_tokenisation_text_representations.ipynb` |
| MMAI07.02 | Attention, Transformer Architecture and Language Modelling | `02_attention_transformers_language_modelling.ipynb` |
| MMAI07.03 | Large Language Models and Biomedical Language Intelligence | `03_llms_biomedical_language_intelligence.ipynb` |
| MMAI07.04 | Medical Instruction Data, Prompt Design and Supervised Fine-tuning | `04_medical_instruction_prompt_sft.ipynb` |
| MMAI07.05 | PEFT, LoRA, QLoRA, Quantisation and Model Adaptation | `05_peft_lora_qlora_quantisation_adaptation.ipynb` |
| MMAI07.06 | Medical LLM Evaluation, Clinical NLP and Generative Reliability | `06_medical_llm_clinical_nlp_reliability.ipynb` |

## 3. Main Results

No results have been generated. No performance or clinical claims are supported by the scaffold.

## 4. Running and Reviewing the Study

Begin with the [companion scientific document](RESEARCH_METHODS_AND_EVIDENCE.md) and [data guidance](../data/README.md). Learning prerequisites: MMAI01/02; MMAI09 uses language outputs.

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

Evaluate facts, negation and time context; generated explanations do not prove model reasoning. The study is intended for education and research; feasibility and claims depend on actual data, methods and evaluation.
