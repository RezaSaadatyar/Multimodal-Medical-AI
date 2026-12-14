# Medical Natural Language Processing & Large Language Models

MMAI07 | Presented by Reza Saadatyar (2026).

**Status:** Revised notebook and experiment structure; full notebook execution, pretrained-model loading, main training and scientific validation remain pending. No experimental results are distributed.

![Conceptual MMAI07 workflow](images/00_mmai07_overview.svg)

[Research Methods and Evidence](RESEARCH_METHODS_AND_EVIDENCE.md) · [Programme overview](../README.md)

## 1. Dataset and Experimental Protocol

The default independent teaching route uses explicitly fictional research passages and clinical minimal pairs. The optional real route loads the labelled PubMedQA subset from [its dataset card](https://huggingface.co/datasets/qiaojin/PubMedQA) after checking underlying article-text reuse and cloud-processing rights. The dataset card and [original repository](https://github.com/pubmedqa/pubmedqa) report MIT licensing; this does not automatically grant rights to all source articles. No raw data are included. The custom source-group split is an exploratory protocol, not a reproduction of the published leaderboard. Exact duplicate questions/contexts and conservative question near-duplicates are connected before splitting; semantic overlap and pretraining contamination remain possible.

Inputs are question and passage; the independent yes/no/maybe reference is excluded from inference prompts. Use the same eligible cases and revisions for matched QA. Separate the fictional clinical extraction challenge from QA and language modelling. Restricted clinical notes such as MIMIC-IV-Note are not downloaded by this implementation; follow [PhysioNet responsible-use guidance](https://www.physionet.org/news/post/llm-responsible-use/) and the [data guide](../data/README.md).

## 2. Experimental Programme

| ID | Notebook | Main scientific methods |
| --- | --- | --- |
| MMAI07.01 | [Natural Language Processing, Tokenisation and Text Representations](code/notebooks/01_nlp_tokenisation_text_representations.ipynb) | Token boundaries, BPE, TF-IDF, skip-gram embedding, classical baselines |
| MMAI07.02 | [Attention, Transformer Architecture and Language Modelling](code/notebooks/02_attention_transformers_language_modelling.ipynb) | Small PyTorch Transformer, causal and masked LM objectives, unigram baseline |
| MMAI07.03 | [Large Language Models and Biomedical Language Intelligence](code/notebooks/03_llms_biomedical_language_intelligence.ipynb) | Matched prior/TF-IDF, BiomedBERT frozen probe, Qwen2.5 prompt-only candidate scoring and generation |
| MMAI07.04 | [Medical Instruction Data, Prompt Design and Supervised Fine-tuning](code/notebooks/04_medical_instruction_prompt_sft.ipynb) | Chat templates, assistant-token labels, full-model SFT and selected checkpoint |
| MMAI07.05 | [PEFT, LoRA, QLoRA, Quantisation and Model Adaptation](code/notebooks/05_peft_lora_qlora_quantisation_adaptation.ipynb) | Transparent LoRA arithmetic, PEFT, actual NF4/double-quantised base, adapter reload |
| MMAI07.06 | [Medical LLM Evaluation, Clinical NLP and Generative Reliability](code/notebooks/06_medical_llm_clinical_nlp_reliability.ipynb) | Task-specific QA, calibration, risk–coverage, grouped uncertainty, source-span and qualifier errors, fictional multi-claim report and extractive QA |

The biomedical encoder is [BiomedBERT](https://huggingface.co/microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext) (MIT; official PyTorch .bin weights). The decoder is [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (Apache-2.0), a general instruction model, not a specialised medical foundation model. Exact Hub revisions are resolved and saved at runtime; pin them for reproduction. Both have genuine pretrained inference paths; model execution is unverified. A larger BioMistral route, real clinical NER corpora, real open-ended medical factuality benchmarks and independent clinical validation remain future extensions, not implemented results.

## 3. Main Results

No main experiment has been executed. The revised notebooks were checked statically. Actual performance, calibration, training cost and GPU compatibility require execution. The educational Transformer and fictional cases do not establish clinical accuracy. Report failed and deferred branches explicitly.

## 4. Running and Reviewing the Study

1. Use Google Colab or VS Code attached to Colab; open the notebooks in numerical order. The first two are independent of the pretrained stages and require the common scientific environment only.
2. Keep compatible installed PyTorch/CUDA; inspect [requirements-language.txt](requirements-language.txt) for language-specific dependencies and install missing compatible packages in the runtime. Use `pip check` and restart only if dependencies changed after imports. BiomedBERT's official .bin route requires PyTorch >= 2.6 with weights-only loading. A safe-format decoder is loaded using safetensors. Do not run arbitrary remote code.
3. Notebook 03 defaults to fictional QA. To use PubMedQA, set SOURCE to pubmedqa after checking rights; set explicit DATA_REVISION, DECODER_REVISION and ENCODER_REVISION for reproducible reruns. CPU can run small inference slowly; GPU is preferable. The decoder uses a 512-token eligibility budget and a 256-token encoder representation budget. The encoder token-count audit records actual truncation per case and split; the comparison does not guarantee identical visible context or numerical precision.
4. Notebook 04 restores stage 03 outputs. Full SFT requires CUDA; the default training configuration uses two epochs, one example per microbatch, accumulation four and gradient checkpointing. Notebook 05 restores stage 03/04 files and runs fresh LoRA and QLoRA adapters in separate cells from the original base; install compatible bitsandbytes only for the CUDA NF4 branch. The theoretical full SFT parameter/gradient/AdamW cost is roughly 8 GB for 0.5B weights before activations and temporary buffers. VRAM requirements depend on runtime; 16 GB-class GPU may be practical with short contexts but is not verified. Use measured resource outputs.
5. Notebook 06 consumes current compatible predictions, does not retrain missing models, and evaluates closed-set QA, free generation and three separate fictional text challenges. Deferred branches must not be compared as completed runs.

Each stage exports a flat ZIP via the existing Shared Core helper. Download to approved storage; in a fresh session upload the exact `medical_nlp_large_language_models_Notebook_03_Outputs.zip` (or 04/05 as required) to `/content/`. The restore helper refuses mixed partial sets. Stage 04/05 record the current status before training; an interrupted branch is not eligible for final comparison. Rerun the incomplete route or disable it and regenerate its current configuration. In Notebook 05, re-running shared setup starts a new stage, while re-running a method cell replaces that route's current results. For model directories, preserve the entire `data/processed/mmai07/models/04_full_sft`, `05_lora` or `05_qlora_nf4` directory (including tokenizer/config and safe weights) in authorised private persistent storage, restore the exact run subdirectory recorded in the current configuration or use the explicitly recorded base revision and adapter recovery path. Each new training run writes to a fresh run subdirectory to avoid stale checkpoint files; previous expensive private weights are not automatically deleted. Do not flatten model files into the stage ZIP. Do not transfer restricted artefacts to an unauthorised destination.

To check the focused cases when executing the study, use `python -m pytest tests/test_mmai07_medical_nlp.py -q` from repository root in an appropriate environment. Optional cached-tokenizer, Transformers/PEFT, bitsandbytes/CUDA and Parquet tests may skip when unavailable; test success is not clinical validation.

## 5. Files and Saved Outputs

| Stage | Current named outputs (generated at runtime, not distributed) |
| --- | --- |
| 01 | `01_text_baselines.csv`, `01_tokenisation_examples.json`, `01_text_task_split.parquet`, `01_text_predictions.parquet` |
| 02 | `02_attention_checks.csv`, `02_lm_demo_metrics.csv`, `02_lm_demo_config.json`, `02_lm_demo_history.csv` |
| 03 | `03_lm_baseline_predictions.parquet`, `03_lm_config.json`, `03_generation_errors.parquet`, `03_encoder_token_counts.parquet` |
| 04 | `04_instruction_data.parquet`, `04_instruction_split.parquet`, `04_sft_config.json`; predictions, history and resource CSV if full SFT executes |
| 05 | `05_adapter_config.json`, `05_model_artifacts.json`; adaptation predictions, resource metrics and per-method history if trained |
| 06 | `06_language_benchmark.csv`, `06_factuality_errors.parquet`, `06_abstention_metrics.csv`, calibration bins, paired group differences, `06_extractive_qa_predictions.parquet`, free-generation format/refusal/coverage metrics and evaluation configuration |

[Study modules](code/src/) · [Overview, notebook-opening SVGs and model diagrams](images/) · [Focused tests](../tests/test_mmai07_medical_nlp.py). Stage-prefixed artefacts are replaced by their producing notebook; no historical fallback. Case-level outputs may contain source text or identifiers, so keep them local unless publication is authorised. Every eligible newly published file must satisfy the repository size, licence and privacy policy. No model weights, actual predictions or generated outputs are committed during initial implementation.

## 6. Interpretation and Scope

Closed-set likelihood, free generation, educational perplexity and clinical extraction metrics are distinct. Calibration is task-specific and fitted on validation only. Unsupported or contradicted claims, invalid outputs, omissions and abstentions are separately counted. The synthetic extraction and report references are limited to known patterns, including multiple findings and literal numeric/unit/dose errors; they are not clinical validation. Extractive QA and report-claim metrics are distinct from closed-set QA. Text-only evaluation cannot establish image interpretation or faithful reasoning. MMAI08 owns VLMs; MMAI09 owns retrieval and knowledge graphs; MMAI10/11 own agents; MMAI12 owns broader assurance. No prior MSc results or estimated omics values are treated as evidence for this study.
