# Medical Natural Language Processing & Large Language Models: Research Methods and Evidence

MMAI07 | **Status:** Initial implementation. Main notebook execution, genuine pretrained loading, fine-tuning and scientific validation are pending.

This document describes the implemented paths and intended experiments, not achieved results. See the [study README](README.md) and [programme overview](../README.md).

## 1. Research Objective and Scope

Construct an independent educational and reproducible workflow from tokenisation to biomedical encoders, decoder language models, supervised instruction adaptation, LoRA and genuine four-bit QLoRA, followed by task-specific reliability assessment. Compare distinct model families using matched permitted data, not a pooled score across unrelated endpoints. Separate mathematical demonstrations, pretrained models, full SFT, PEFT, clinical information extraction and generated text. Use existing Shared Core without edits. No prior MSc cohort, adapter, metrics or virtual omics estimates are transferred as clinical facts.

## 2. Data Sources, Cohort and Target Definitions

| Source | Reference and task | Access / status |
| --- | --- | --- |
| Fictional research QA | Authored yes/no/maybe labels, source topic groups | Default, synthetic; no clinical observations |
| [PubMedQA](https://huggingface.co/datasets/qiaojin/PubMedQA) pqa_labeled | Question, contexts and final_decision; pubid group | Optional genuine biomedical benchmark; MIT card; underlying article rights apply |
| Fictional clinical challenge | Independently specified one-entity span, assertion, temporality, experiencer | Controlled minimal pairs; not actual clinical notes |
| [MIMIC-IV-Note](https://physionet.org/content/mimic-iv-note/) and other clinical corpora | Potential real extraction tasks | Not implemented/acquired; restricted data require authorised environment and DUA |

Only question and provided context enter QA inference. The source long answer and final decision never enter predictors. PubMedQA grouping uses publication identity plus connected duplicate questions/contexts and conservative character n-gram cosine near-duplicates (radius 0.08). This is a custom group-aware protocol, not the published test split or leaderboard. Synthetic cases share authored templates across topic groups; evaluation estimates generalisation across topics under these patterns, not generalisation to arbitrary clinical wording. The clinical extraction challenge is a separate fixed test, not a patient sample.

Model sources: [Microsoft BiomedBERT](https://huggingface.co/microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext), MIT, BERT encoder, WordPiece tokenizer and official .bin weights; [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), Apache-2.0, decoder and chat tokenizer, safetensors. The latter is a general language model. Exact model/data revision and tokenizer configuration are resolved and recorded at runtime. No actual weight download or cohort inspection occurred in initial development. PMC open-access article licences, BioASQ, MedQA/MedMCQA and BC5CDR remain candidates, not verified implemented acquisitions. [PhysioNet responsible use](https://www.physionet.org/news/post/llm-responsible-use/) governs credentialed data; no cloud transfer without permission.

## 3. Data Preparation and Representations

Retain original text for spans. NFC and whitespace normalisation support tokenisation; retain negation and decimal quantities. Stage 01 implements count and TF-IDF n-grams, a deterministic character-BPE merge example, cosine similarity and a small skip-gram mean-embedding probe with Train vocabulary and sampled Train context pairs. Classical and dense probes are train-fitted; Validation chooses the preferred educational comparator. Stage 02 creates a separate Train token vocabulary, padded sequences, validity masks, and two independent educational models. It does not supply the pretrained weights in Stage 03.

For Stage 03, each possible answer completion must fit the same 512-token budget under the actual decoder tokenizer. Overlong cases are excluded and recorded; the 256-token encoder limit is a distinct representation choice. The exact eligible case keys, labels, source revision and split are persisted. Stage 04 reconstructs and checks that contract, builds explicit system/user/assistant messages and masks non-assistant tokens and padding with -100. Template prefixes are verified against full token IDs, including the template completion terminator. Overlong/empty targets are rejected. Multiple turns are supported for the prefix-compatible template and tested with a deterministic mock; actual Qwen template validation requires a cached tokenizer.

No test examples, labels, future clinical information or post-index records are used for model fitting, prompt examples or calibration. The separately labelled few-shot example uses only a Train demonstration and a Validation query. No restricted notes are transmitted to external LLM services.

## 4. Experimental Design and Evaluation

GroupShuffleSplit uses an approximate 60/20/20 group partition with seed 42; class/group support is inspected from observed data rather than fixed counts. The real source split is constructed before fitting. Stage 03 prior, TF-IDF, biomedical encoder probe and prompt-only decoder use matched eligible cases; Stage 04 and 05 preserve the case and model revision contract. The independent Stage 02 causal model compares a train-smoothed unigram on the same tokenizer; masked-LM NLL is not next-token perplexity.

Validation NLL selects the full-SFT or adapter checkpoint. Test scores never select hyperparameters. Compare prompt-only, full SFT and LoRA/QLoRA only for executed compatible branches; training learning rates differ between full and adapter optimisation and do not establish matched total compute. Closed-set QA probabilities are conditional on the three alternatives and include the completion terminator. Argmax classification and free greedy generation are distinct endpoints. Reference answer likelihood is not provided at inference; all candidate answers are scored without choosing by reference.

QA metrics: accuracy, macro F1, per-class precision/recall/F1/support; zero-division convention is explicitly zero in sklearn classification reporting, inspect class support. Multiclass NLL and Brier use explicit label-column alignment. Fit temperature and selective threshold on Validation only. Report Test reliability bins, risk–coverage, stepwise AURC and coverage at the Validation-selected threshold; invalid free generations are a separate denominator. Clinical extraction: exact span/entity precision, recall, F1, exact claim rate, assertion/temporality/experiencer accuracy, invalid, unsupported, contradicted and omitted categories. Extractive QA exact match/token F1 are illustrated as metric exercises, not a full extractive QA benchmark. Open-ended factuality and judge validation are not implemented as a general clinical hallucination detector.

## 5. Methods, Models and Configurations

### Classical text and educational Transformer

For term count c, document frequency df and N training documents, smoothed IDF is 1 + log((1+N)/(1+df)). Cosine similarity normalises nonzero vector dot products. Train-only skip-gram uses a vocabulary cap 2048, a 32-dimensional embedding, up to 12000 sampled neighbour pairs, three epochs and a mean-pooling logistic probe. The initial notebook includes independent worked examples. See [text_processing.py](code/src/text_processing.py).

The educational transformer has learned position embeddings, pre-norm self-attention, four heads, width 48, two blocks, a 4×-width MLP and token logits. Q/K/V shape is B × H × T × d; scores are QK transpose divided by sqrt(d). Key/query validity and causal masks use True for allowed positions. All-masked rows return zero attention. The causal objective shifts targets once, ignores padding and uses valid-token NLL; perplexity is exp(mean token NLL). The masked objective predicts selected valid non-special tokens using bidirectional attention. Separate weights are optimised on the independent fictional corpus with AdamW and 12 educational epochs; Validation selects checkpoints. See [transformer.py](code/src/transformer.py). No educational model is represented as pretrained.

### Pretrained QA and SFT

[medical_lm.py](code/src/medical_lm.py) implements actual Transformers loads, with trust_remote_code=False. BiomedBERT official PyTorch .bin loading is restricted to the trusted Microsoft model and PyTorch >= 2.6 weights-only loading; Qwen uses safetensors. Masked mean pooling of frozen BiomedBERT states supplies a train-only logistic probe. The decoder generates new tokens only; candidate sequence log-likelihoods are normalised over the three labels (length/format bias possible). Greedy parsing preserves invalid results; this score is not clinical confidence.

[instruction_data.py](code/src/instruction_data.py) implements response-only conditional NLL. Assistant supervision uses validated prefixes; padding is identified by sequence lengths, not EOS equality. Hugging Face causal LM shifts the labels internally. A manual shifted-loss test uses valid targets only. Full SFT trains all base parameters in CUDA, with AdamW, two epochs, lr 2e-5, batch size one, accumulation four and gradient checkpointing. Gradients accumulate token-summed loss and are normalised by the valid target count. Validation NLL selects the safe checkpoint and its tokenizer is reloaded for matched prediction. If the full route is disabled or no CUDA exists, no trained predictions are produced; this is recorded rather than replaced by a toy model.

### LoRA and QLoRA

[adaptation.py](code/src/adaptation.py) implements transparent PyTorch low-rank arithmetic and actual PEFT adapters. For W of shape d_out × d_in, W_eff = W + (alpha/r)BA with A of shape r × d_in and B of shape d_out × r. The base is frozen; B is zero-initialised. Only adapter gradients are trainable. The pretrained routes load fresh base models with rank 8, alpha 16, dropout 0.05 and actual inspected Qwen projections (attention and MLP). Both use two epochs, lr 1e-4, batch size one, accumulation four and the same training cases. BF16 is used when supported, otherwise FP32 compute. Genuine QLoRA uses bitsandbytes NF4, double quantisation, actual Linear4bit/Params4bit state and prepare_model_for_kbit_training. It is not ordinary LoRA, FP16, eight-bit or simulated quantisation. Unsupported hardware/backend prevents a valid QLoRA claim. Check nonzero finite adapter gradients, frozen-base gradients and adapter-only reload. The base is not merged into four-bit weights.

Memory estimates are not measured results: a 0.5B full FP32 AdamW training state is roughly 8 GB for weights, gradients and two moments before activations and temporary buffers; four-bit raw weight storage lower bound is approximately 0.25 GB, excluding nonquantised layers and quantisation metadata. Record actual GPU peak allocated/reserved bytes, wall time including checkpoint operations, token throughput, hardware, dtype and logical base parameter count. Packed quantised tensor element count is not the logical parameter count. Resource comparisons are practical configured pipelines.

## 6. Results and Comparative Analysis

No main experiment, pretrained inference, full SFT or genuine QLoRA run has been performed in initial development. No metric table, generated output, empirical plot or checkpoint is supplied as a result. Inspect runtime output files and failed/deferred branches after execution. The conceptual figures illustrate methods only.

## 7. Robustness, Uncertainty and Additional Analyses

[language_evaluation.py](code/src/language_evaluation.py) implements explicit matched identity checks and independent QA reference alignment. The fitted temperature and 20th-percentile validation confidence threshold are applied to held-out Test. Stepwise AURC uses achievable tie-respecting thresholds; conditional risk and coverage are reported together. Group-level paired bootstrap uses the same cases, resamples source groups with replacement, 300 draws and seed 42; intervals condition on fitted models and small numbers of independent groups limit inference.

A separate fictional challenge contrasts current vs historical, present vs denied or uncertain, patient vs family and hypothetical assertions. An authored rule baseline is deliberately matched to these patterns and is not an external clinical rule system. The decoder returns strict JSON with zero-based half-open span offsets. Invalid output, unsupported span, contradicted qualifier and omitted reference are separately tracked with explicit denominators. Factuality is bounded to controlled one-entity source evidence. No unvalidated automatic judge, causal clinical inference, or claim of faithful reasoning is made. No real clinical subgroup analysis, independent clinical annotation study or external validation is available.

## 8. Current Outputs and Reproducibility

Use the explicit producer-prefixed filenames in the [README](README.md). Stage 01/02 are independent educational branches. Stage 03 supplies config and matched prediction tables; Stage 04 supplies instruction data/split and full-SFT configuration; Stage 05 consumes those exact inputs and records adapter status. Stage 06 reads compatible current predictions; absence of a completed branch output is an error, not permission to retrain. Stage ZIP helpers support permitted flat files only; model/tokenizer directories are retained in ignored authorised caches with the model configuration and base revision. Preserve the entire directory, not individual flattened files. Never commit raw sources, credentials, restricted output or weights. Data/version, code commit, environment packages and configuration must be pinned for actual final runs.

Use common requirements and [language-specific dependency guidance](requirements-language.txt). Exact Colab compatibility, actual model loading, PEFT and bitsandbytes execution remain to be verified in a suitable runtime. The [focused tests](../tests/test_mmai07_medical_nlp.py) target masks, causal invariance, labels, gradient isolation, identity, probability order, extraction errors, optional actual local Transformers/PEFT/NF4 integration and Parquet restore. The mock template tests only the boundary algorithm; real cached Qwen tokenizer tests require explicit local availability. A syntax or smoke check is not a full experiment. See the seven conceptual [figures](images/).

## 9. Discussion, Limitations and Future Work

The initial implementation teaches a progressively connected language programme without making all notebooks mandatory computational dependencies. The real-data QA path is available but not acquired; access and underlying article rights require review. Public benchmark contamination, templated synthetic examples, small model context, limited independent groups and hardware constraints affect interpretation. Real clinical NER, broad open-generation factuality, large biomedical model adaptation and external clinical evaluation are future extensions. The optional actual QLoRA branch must be tested with its genuine backend before making resource or accuracy claims. No clinical deployment, causal interpretation, visual inference, RAG/KG or agent orchestration is performed here.

### References

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
- [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805).
- [Domain-Specific Language Model Pretraining for Biomedical Natural Language Processing](https://arxiv.org/abs/2007.15779).
- [PubMedQA: A Dataset for Biomedical Research Question Answering](https://arxiv.org/abs/1909.06146).
- [Qwen2.5-0.5B-Instruct model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct).
- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685).
- [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314).
- [Transformers bitsandbytes integration](https://huggingface.co/docs/transformers/quantization/bitsandbytes).
- [bitsandbytes quickstart](https://huggingface.co/docs/bitsandbytes/quickstart).
