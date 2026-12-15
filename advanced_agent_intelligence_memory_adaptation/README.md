# Advanced Agent Intelligence, Memory & Adaptation

MMAI11 | Presented by Reza Saadatyar (2026).

![Seven-stage adaptive agent research programme](images/00_mmai11_overview.svg)

*Conceptual workflow. The diagrams describe implemented protocols and do not display experimental results.*

This study develops persistent agent memory, sequential decision-making, observable self-monitoring, bounded continual learning, scientific experiment selection and compact action-language policies. It separates retrieval quality, decision quality, adaptation, resource use and failure handling. The default route is an offline, CPU-oriented educational research programme using fictional data and known simulator references.

**Status:** Revised research notebooks, policy comparisons and audit checks. All seven notebooks, seven study modules and twelve conceptual SVGs are present. Full notebook execution, main training, final benchmark and scientific validation are pending. No experimental result or clinical capability is claimed.

**Detailed methods and evidence:** [RESEARCH_METHODS_AND_EVIDENCE.md](RESEARCH_METHODS_AND_EVIDENCE.md) · [Programme overview](../README.md).

## 1. Dataset and Experimental Protocol

| Aspect | Definition |
| --- | --- |
| Data source | Procedurally generated fictional case groups, noisy observations, sequential tasks, known mechanisms and synthetic rule-teacher traces (schema `mmai11-synthetic-v1`). No patient records, real teacher API or downloaded dataset. |
| Independent unit | Task group within its own task family; related variants remain in one partition. The adaptation sequence has separate generated samples per task and partition. |
| Inputs and targets | Scoped prior records and marker reference; gate observations and completion; noisy observations and latent sign; four features plus context and binary label; controlled experiment and mechanism; six-token prompt and action reference. |
| Development | Independent validation streams for stages 01–03 and 05. Training and validation streams for stages 04 and 06; only validation can promote a learning candidate. |
| Final evaluation | Notebook 07 generates independent test streams and reads frozen settings and active states. No model fitting or test-informed selection. |
| Measures | Task success, precision/recall, invalid retrieval, action cost, error transitions, selective risk/coverage, forgetting, mechanism recovery, false release, action validity and measured CPU resources. |

The protocols share implementation conventions, not a common clinical cohort. Group identifiers from different families do not establish a linked case. All tasks are synthetic and all tool actions are sandbox operations. Optional pretrained integration requires a documented local model, verified licence, exact revision and processing permission. No external model is required for the default route.

## 2. Experimental Programme

| Stage | Notebook | Scientific role | Main generated outputs |
| --- | --- | --- | --- |
| MMAI11.01 | [Agent Memory Foundations and Memory Architectures](code/notebooks/01_agent_memory_foundations_architectures.ipynb) | Scoped memory stores, six baseline/control families and hybrid retrieval | `01_config.json`, `01_memory_cases.csv`, `01_retrieval_traces.jsonl` |
| MMAI11.02 | [Long-horizon Reasoning, Planning and Memory-dependent Decisions](code/notebooks/02_long_horizon_planning_memory_decisions.ipynb) | Partial observations, bounded subgoals and matched memory ablations | `02_config.json`, `02_planning_cases.csv`, `02_transition_traces.jsonl` |
| MMAI11.03 | [Metacognition, Reflection and Self-monitoring](code/notebooks/03_metacognition_reflection_self_monitoring.ipynb) | Observable review, independent corroboration, error transitions and selective risk | `03_config.json`, `03_monitor_cases.csv`, `03_risk_coverage.csv` |
| MMAI11.04 | [Continual Learning and Dependable Agent Adaptation](code/notebooks/04_continual_learning_dependable_adaptation.ipynb) | Small PyTorch task sequence, replay, validation promotion and rollback | `04_config.json`, `04_snapshots.npz`, `04_validation_matrix.csv` |
| MMAI11.05 | [Scientific Agents, Hypothesis Generation and Experiment Planning](code/notebooks/05_scientific_agents_hypothesis_experiment_planning.ipynb) | Bayesian mechanism inference and cost-aware experiment selection | `05_config.json`, `05_scientific_cases.csv`, `05_experiment_traces.jsonl` |
| MMAI11.06 | [Small Language Models, Agent Distillation and Efficient Local Inference](code/notebooks/06_small_language_models_distillation_local_inference.ipynb) | Verified teacher actions, compact token GRU, hard/soft losses and optional int8 | `06_config.json`, `06_students.npz`, `06_inference_resources.csv` |
| MMAI11.07 | [Adaptive Agent Benchmarking, Regression Testing and Reliability](code/notebooks/07_adaptive_agent_benchmark_regression_reliability.ipynb) | Frozen, independent task-family tests, paired uncertainty and failure taxonomy | `07_frozen_protocol.json`, `07_*_metrics.csv`, `07_failure_taxonomy.csv` |

The learning sequence is 01–07. Notebooks 01–06 run independently; Notebook 07 is the genuine consumer of their current configurations and the numerical snapshots from 04 and 06. The accompanying SVGs are editable method illustrations.

## 3. Main Results

No research outcomes have been generated. Notebook structure, Python source and figure links passed static review. The planned comparisons, full training and held-out experiments still require execution before numerical findings can be reported. CPU timing, quantised backend availability and model performance are unmeasured at this stage.

## 4. Running and Reviewing the Study

### Reviewing the implementation

Start with this README, the [scientific methods](RESEARCH_METHODS_AND_EVIDENCE.md) and the numbered notebooks. Review the stage-specific figures in [images/](images/) and source in [code/src/](code/src/). The repository contains no generated study outputs initially.

### Running the analysis

Use Google Colab or VS Code connected to a Colab kernel. The root [requirements.txt](../requirements.txt) covers the default NumPy, pandas, SciPy, scikit-learn, Matplotlib, psutil and PyTorch implementation. Install only missing compatible dependencies; do not automatically upgrade the Colab PyTorch/CUDA stack. A CPU runtime is sufficient for the intended small teaching configurations, subject to actual execution. A GPU is not assumed. Open [Notebook 01](https://colab.research.google.com/github/RezaSaadatyar/Multimodal-Medical-AI/blob/main/advanced_agent_intelligence_memory_adaptation/code/notebooks/01_agent_memory_foundations_architectures.ipynb), then run the remaining notebooks in order.

Use a clean, current checkout. The shared setup handles repository paths and synchronisation; record the code revision used at the start and end of each stage. Do not mix outputs generated across materially different revisions. For the final benchmark, use the same reviewed code and frozen configurations; its setup uses fetch-only synchronisation and disables automatic module refresh for the run. This does not modify the shared helper.

Each notebook writes current flat stage-prefixed files to `output/` and packages its own stage ZIP. Preserve these ZIPs outside ephemeral Colab storage. If starting a fresh kernel before Notebook 07, upload the relevant ZIPs to `/content/`. The restore helper reads only the explicit current inputs below and refuses to mix a partial output set with an uploaded archive.

| Producer | Required by Notebook 07 |
| --- | --- |
| 01 | `01_config.json` |
| 02 | `02_config.json` |
| 03 | `03_config.json` |
| 04 | `04_config.json`, `04_snapshots.npz` |
| 05 | `05_config.json` |
| 06 | `06_config.json`, `06_students.npz` |

A missing input requires executing the producer or restoring its current ZIP; it never triggers training in Notebook 07. Reruns replace the producer's own outputs. Regenerate affected stages when their protocol or model schema changes.

The optional local model cell in Notebook 06 is disabled by default. It accepts only already available, authorised local weights in safetensors format, with no network download or remote custom code. The [MMAI07 language dependencies](../medical_nlp_large_language_models/requirements-language.txt) are relevant only for compatible optional Transformers-based use. The compact default uses the root dependencies. LoRA/QLoRA are taught as extension methods; pretrained adapter training is not part of the current benchmark.

Run focused implementation tests from the repository root with `python -m pytest tests/test_mmai11_adaptive_agents.py -q`. This is a targeted test command, not evidence that the suite or full Colab workflow has passed.

## 5. Files and Saved Outputs

| Location | Responsibility |
| --- | --- |
| [code/notebooks/](code/notebooks/) | Seven research stages with theory, code and generated evaluation |
| [code/src/](code/src/) | Seven study-specific modules: shared data/output/evaluation, memory, planning, monitoring, adaptation, scientific selection and compact language policy |
| [images/](images/) | Overview, seven notebook-opening SVGs, the compact action-token architecture and three supplementary protocol figures |
| `output/` | Local, current stage-prefixed CSV, JSON, JSONL, NPZ and PNG files after execution |
| [RESEARCH_METHODS_AND_EVIDENCE.md](RESEARCH_METHODS_AND_EVIDENCE.md) | Protocol, models, evidence boundaries and limitations |
| [Focused tests](../tests/test_mmai11_adaptive_agents.py) | Small synthetic contract checks |

No generated data, model snapshots or numerical results are distributed by the initial implementation. The code generates synthetic inputs at runtime. Keep any future restricted records, external teacher traces, local models and credentials outside public Git. See [data guidance](../data/README.md).

## 6. Interpretation and Scope

The study is a controlled demonstration of adaptive agent methods, not a clinical system. No-memory and sham controls are informative only for the specified tasks. A bounded planner is not a general reasoning engine; reflection is observable behaviour, not faithful internal reasoning. The compact model predicts one structured action token, not general medical language. Synthetic teacher logits are designed targets, not outputs from an external pretrained teacher. Retrieval validity, bounded actions and passing selected tests would not establish comprehensive cybersecurity, clinical safety or generalisation.

Future research can use authorised MMAI10 tool outputs and MMAI09 evidence interfaces only after a compatible scope, time, representation and source contract is established. No previous project's raw data, execution results or labels are imported. Independent evaluation of local pretrained LoRA/QLoRA variants remains a separate extension. See the companion document for references and detailed limitations.
