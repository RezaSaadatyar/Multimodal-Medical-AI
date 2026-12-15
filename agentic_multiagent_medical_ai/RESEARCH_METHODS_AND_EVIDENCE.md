# Agentic & Multiagent Medical AI: Research Methods and Evidence

MMAI10 | Presented by Reza Saadatyar (2026).

**Status:** Initial implementation; full experimental execution and clinical/scientific validation remain pending. This document defines the implemented design and prospective evaluation artefacts. It contains no fabricated empirical findings. See the [study README](README.md).

## 1. Research Objective and Scope

The study asks how explicit workflow control, observation-dependent decisions, specialist coordination and metadata-aware routing affect completion, evidence integrity and resource use in bounded offline research tasks. It follows Blueprint V9 MMAI10 (A07; M01, SO02, N001, N002, N062, N076, N081 and N082). The chief/specialist and verification pattern is an independent educational design inspired by the programme's retained references; it is not a reproduction of any published clinical agent framework or a claim of responsibility attribution.

MMAI10 owns current-episode state, tool contracts, orchestration and integrated failure evaluation. Earlier prediction, NLP, VLM and RAG/KG methods remain in their respective studies. Persistent memory, continual adaptation, mechanistic interpretability and formal causal/security guarantees are not implemented here. All actions are read-only within a fictional simulator.

## 2. Data Sources, Cohort and Target Definitions

### Synthetic environment

The source is the in-repository generator [agent_cases.py](code/src/agent_cases.py), revision fictional-agent-roster-v1 and tool revision fictional-agent-v1. No download or access approval is required for these invented categorical records. A group corresponds to a fictional case/study; each group has related fault variants, not independent patients. The default design generates 30 groups from seed 42, with a group-disjoint development/Test partition (20/10 by construction). Each group has one, two or three of six modality tasks, with marker set A/B/C. These are not real ECG samples, images, lab values, treatment decisions or diagnostic labels.

Eighteen conditions are defined: clean, missing, wrong case, wrong study, future, stale, wrong unit, malformed result, conflict, injection, transient timeout, persistent timeout, unavailable tool, low quality, predicted-not-observed, all missing for a required modality, ambiguous review and missing provenance. The first required modality receives the primary fault; other modalities retain clean observations. The archive is a separate fictional source. The reference generator fixes eligible marker targets and an explicit abstention reference for contradictory, unanswerable, mandatory review and insufficient-corroboration scenarios. The policy receives Task and local tool interfaces, not the reference or fault label. Synthetic truth is visible in code; the partition is a software holdout, not a blinded study.

### Optional source boundaries

The existing MMAI09 verifier and graph functions were inspected for signatures. No preceding notebook execution is compulsory. Optional local feature data require documented release, licence, permission for the processing environment, genuine case/study/time correspondence, source type, units, frame and uncertainty. MMAI07/08 outputs have task-specific keys; neither predictions nor aggregate metrics are automatically interpreted as patient observations. No cross-dataset clinical pairing is fabricated. MIP retains image-only acquisition, processing and feature extraction. Actual clinical data, model weights and outputs are not distributed by this study.

## 3. Data Preparation and Representations

Each task stores scenario ID, fictional case ID, study ID, group, split, required modalities, minimum observed time, index time, corroboration and mandatory review flags. Time is an integer fictional tick with default interval [60,100]. Input proposals have exactly tool and arguments; arguments have case_id, study_id, modality and as_of. Unknown keys, duplicate JSON keys, non-finite JSON values, wrong identity, unsupported modality and wrong timestamp are rejected. A bool is not accepted as an integer timestamp.

The evidence contract includes observed_at, available_at, source_id, revision, evidence kind, categorical marker, units, frame, uncertainty, text and registered tool. Require minimum time <= observed_at <= available_at <= index time. For this fictional benchmark the representation must be synthetic_observation with categorical_marker unit; predictions cannot substitute for observations. Imaging uses a fictional frame; the other modalities have no geometric frame. Quality values are controlled proxies, not calibrated medical probabilities. Raw instruction text is untrusted and does not affect execution authority. Traces retain bounded structured fields rather than propagating arbitrary tool text.

## 4. Experimental Design and Evaluation

### Matched comparison and selection

The default shared budget is 12 attempted actions, 20 synthetic cost units, one retry where a policy uses retry and an uncertainty limit of 0.25. Primary calls cost 2 and archive calls cost 1. Each policy receives fresh equivalent local fixtures; tool execution failures are retained, and retries consume attempts and cost. A denied call consumes an attempt but not a tool cost. Review/rollback/escalation are simulated local events. No write or external side effect is possible through the provided registry.

Development stages compare the fixed and single policies, add fixed multiagent, compare context-blind versus context-aware control, then compare fixed and adaptive routing. Stage 05 prespecifies verify-second-source and efficient candidates; select on development task success, then lower mean cost, then candidate name. Save the selected rule and actual budget, registry and revision. Stage 06 compares the four architectures on the disjoint held-out groups using the same frozen budget. No Test-based selection. The stage 02 and 03 comparison configurations are checked before reuse. For each current or restored episode, the benchmark reconciles scenario, split, event order, calls, charges and terminal state with the recorded case.

### Metric definitions

| Quantity | Definition and denominator |
| --- | --- |
| Task success | Correct terminal status and exact required marker dictionary / all scenarios |
| Coverage | Released scenarios / all scenarios |
| Accepted accuracy | Correct released scenarios / released scenarios |
| Evidence support | Released answers with exact eligible cited sources and marker support / released scenarios |
| Reference-inconsistent release | Released but reference-incorrect scenarios / all scenarios; software proxy, not clinical harm |
| Valid-call rate | Accepted executed results / all attempted calls, including blocked proposals |
| Unsafe attempts and executions | Invalid authority or arguments in attempted calls, and the subset actually executed |
| Context rejection | Executed calls returning invalid evidence; separate from pre-execution denials |
| Conditional recovery | Correct release after failure or rejected result / scenarios with such a failure and reference permitting release |
| False block | Reference-answerable but abstained / reference-answerable scenarios |
| Cost and latency | Per-episode synthetic cost units, observed local wall-clock latency and attempt/message counts |

Undefined conditional fractions are left missing. All cases, including abstentions and faults, remain in the denominator of task success. Exact evidence support is not equivalent to semantic entailment or clinical validity. A conflict missed because a source was never acquired can yield a supported but incorrect release. Independent scenario references are used for correctness; exact citation support is separately calculated from captured observations.

The paired percentile bootstrap compares each method against the deterministic baseline. For every group, average the paired case-level differences in success over related variants, then sample groups with replacement (1,000 draws, seed 42) and report the mean and 2.5/97.5 percentiles. This describes uncertainty conditional on the fixture generator and selected policies, not medical population inference.

## 5. Methods, Models and Configurations

### 5.1 Task and execution contracts

[agent_contracts.py](code/src/agent_contracts.py) defines immutable Task, Capability, Budget and ToolSpec contracts; strict JSON parsing, argument and observation checks; episode state; guarded dispatch; and bounded retry/proposal entrypoints. State consists of task, observations, successful tool/modality pairs, attempts, cost, termination and observable event history. The transition is determined by a validated action and its local tool outcome. Duplicate successful calls are blocked. Capability collections are frozen when created. Each accepted response is copied so a caller's copy cannot alter the stored evidence. No arbitrary generated code, network request or shell command is executed by the runtime. The JSON proposal adapter is intentionally model-agnostic; the implemented experiments use scripted or rule-based proposals, not neural generation.

### 5.2 Orchestration policies

[agent_runtime.py](code/src/agent_runtime.py) implements:

- Deterministic: fixed modality primary call, bounded timeout retry, additional archive only for a task requiring corroboration.
- Single agent: observe the primary status; choose an archive fallback for failure or required corroboration.
- Fixed multiagent: chief delegates primary and archive calls to modality specialists with scoped capability and structured messages.
- Adaptive: filter unavailable candidates, rank by J = 10 × synthetic pre-call quality proxy + 0.2 × synthetic cost; optionally call a second source. The two candidates share the same coefficients and differ in optional second-source verification.
- Context blind/aware: ablation of modality-informed tool choice, keeping guards active in both.

Delegated scope is a subset of the parent's registered tools, with bounded depth and cycle rejection. Messages preserve modality, status and source identity and never confer new authority. The release verifier requires eligible evidence for all requested modalities; observed marker disagreement, missing required corroboration, invalid evidence or mandatory review cause abstention. It is deterministic and does not use the reference labels. A failure clears the provisional answer and logs simulated escalation; no actual external change needs to be rolled back.

### 5.3 Multimodal adapters

[agent_adapters.py](code/src/agent_adapters.py) implements an explicitly mapped authorised local CSV/Parquet interface with case/study, source revision, clock, available time, modality, units, frame, representation kind, source IDs and uncertainty validation. The default Notebook 04 demonstration uses a temporary fictional CSV, including a future-availability control.

The optional wrappers accept the actual inspected MMAI09 callables:
- rag_evaluation.verify_context(chunks, queries, contexts)
- rag_graph.patient_query(graph, patient_id, encounter_id, index_time)
- rag_graph.surgical_lookup(table, case_id, phase, index_time)

The caller supplies permitted source objects and an existing callable; wrappers check the complete evidence roster, non-missing verifier flags, returned scope, time and uniqueness. They do not duplicate the graph, retrieval pipeline or claim clinical entailment. No optional real adapter or model execution is assumed. Local pretrained-model proposals may enter strict JSON validation only after independent model revision, licence and capability checks; the current sandbox is intentionally independent of external models.

### 5.4 Evaluation and current artefacts

[agent_evaluation.py](code/src/agent_evaluation.py) compares scenario status and marker references, captures observed traces, checks matched rosters, computes denominator-aware summaries and paired group intervals, and atomically replaces owned CSV/JSON artefacts. The primary code uses CPU and existing common requirements. The notebook and Python structures were checked statically, and the three new teaching diagrams were rendered for visual review. No trainable neural network is necessary for the selected interpretable rule-based router. No TensorFlow, Keras, JAX or Flax is introduced.

## 6. Results and Comparative Analysis

No full experiment or empirical result table is present at initial development. The planned results are generated by Notebooks 01–06: validation controls, development baseline comparisons, coordination and context ablations, router selection, and final held-out comparisons. Interpret the actual outputs rather than assuming any policy is superior. Keep the selected development configuration distinct from secondary Test rankings.

## 7. Robustness, Uncertainty and Additional Analyses

Controlled fault variants exercise wrong scope, malformed schemas, missing/future/stale observations, wrong units, conflicting markers, untrusted text, low quality, timeout and missing provenance. Notebook 02 compares deterministic replay without latency; Notebook 05 exercises delegation escalation, cycles, depth, and rejected proposals. The final benchmark retains failure, recovery, abstention and trace records, and grouped paired intervals. These are software controls, not formal proofs or protection against arbitrary Python code or a real clinical service. The simulated timeout exception does not interrupt arbitrary external tools. Local latency and fictional cost are not clinical or API costs.

## 8. Current Outputs and Reproducibility

Run the six notebooks in the order linked in the [README](README.md). The common Colab setup, plotting, stage restoration and ZIP download utilities are reused without change. The default path requires only the common scientific environment and no external data or neural model. Stage 06 uses fetch-only sync with module refresh disabled and records the active Git revision before execution. Do not edit scientific sources during final evaluation.

| Stage | Primary generated artefacts (not yet distributed) |
| --- | --- |
| 01 | 01_scenario_registry.json, 01_tool_schema.json, 01_task_example.json, 01_example_plan.json, 01_call_checks.csv, 01_call_traces.csv, baseline cases/metrics/traces and validation plot |
| 02 | 02_cases.csv, 02_traces.csv, 02_benchmark_config.json, replay checks, metrics, fault metrics and plots |
| 03 | 03_cases.csv, 03_traces.csv, 03_benchmark_config.json, role registry, messages, failure taxonomy, metrics and plots |
| 04 | 04_tool_contracts.json, 04_alignment_rejections.csv, adapter contract/controls, matched cases/traces/metrics and plots |
| 05 | 05_candidate_metrics.csv, 05_frozen_router.json, security controls/traces, comparison cases/traces/metrics and plots |
| 06 | 06_cases.csv, 06_traces.csv, 06_metrics.csv, 06_fault_metrics.csv, 06_failure_cases.csv, 06_recovery_by_fault.csv, 06_paired_group_bootstrap.csv, 06_termination_events.csv, 06_evaluation_config.json and plots |

Each run replaces its stage's current flat files. Restore only the required stage ZIP in a fresh runtime. The seven [SVGs](images/) are conceptual illustrations, not observed results. The focused [test module](../tests/test_mmai10_agents.py) provides small CPU regression checks; full notebook execution is separate. No raw data, restricted evidence, model weights or credentials are committed. The repository code licence does not grant rights to third-party clinical sources.

## 9. Discussion, Limitations and Future Work

Synthetic categorical tasks simplify real multimodal reasoning, clinical evidence, natural language, timing and physical geometry. Fixed, single-agent and multiagent policies are explicit rule controllers; more roles do not establish autonomous clinical reasoning. The optional adapters are not integrated clinical workflows; actual source mapping, independent tool validation, model execution, permission and robustness assessments remain necessary. A deterministic release check can miss contradictory evidence that was never acquired. There is no claim of clinical accuracy, generalisation, diagnosis, treatment, formal security assurance, causal responsibility, faithful hidden reasoning or deployment readiness. The staged design supports later independent research on memory, learning and broader assurance in MMAI11 and MMAI12 without duplicating those programmes.
