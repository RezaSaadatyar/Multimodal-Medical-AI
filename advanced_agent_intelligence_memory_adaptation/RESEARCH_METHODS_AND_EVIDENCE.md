# Advanced Agent Intelligence, Memory & Adaptation: Research Methods and Evidence

MMAI11 | Presented by Reza Saadatyar (2026).

**Status:** Initial implementation; scientific execution and validation pending. This document describes the source code and prespecified experiments, not observed results. See the [study README](README.md) for the seven entry points and current-output instructions.

## 1. Research Objective and Scope

The central question is whether scoped memory, bounded planning, independent monitoring, controlled adaptation, information-seeking experiment selection and compact learned action policies produce measurable advantages under controlled, reproducible conditions. Each family has its own reference, baseline and evaluation unit. No overall agent intelligence score or clinical inference is justified.

The study implements the seven-stage sequence of Multimodal Medical AI Blueprint V9, MMAI11, and the relevant scientific reference in sections 03G.9–03G.10. MMAI10 owns current-episode orchestration; MMAI11 adds persistent state, multi-step decisions and adaptation. MMAI07 and MMAI09 provide language/retrieval background, while MMAI12 covers broader trustworthy and causal AI. These are learning dependencies, not prerequisites for running the independent synthetic route.

Research questions: (i) does a valid memory retrieve relevant records and improve a decision; (ii) how does prior information affect bounded sequential completion; (iii) what does independent checking add beyond static or same-observation reflection; (iv) how do learning and retention trade off; (v) does experiment utility improve known-mechanism recovery at a common budget; (vi) how do verified trace objectives and authority harnesses alter compact action predictions; (vii) do these findings persist on independent generated tasks?

## 2. Data Sources, Cohort and Target Definitions

All default data are created by the seven study modules at runtime. The generator and partition code use `mmai11-synthetic-v1`. No human cohort has been assembled. Units are fictional, and integer times are relative synthetic clocks. A "case" is not a patient. All labels are deterministic or simulation-derived references.

| Family | Inputs | Reference and analytical unit |
| --- | --- | --- |
| Memory | Immutable record identity, namespace, case, key, episode, observed/available/expiry clocks, revision, source, trust and permission; fixed hashed text features | Current eligible record IDs and categorical marker, or withholding if absent/conflicting; related fault variants within a task group |
| Planning | Prior gate records, horizon, remaining action budget, observed transitions | Hidden per-gate marker sequence, complete sequence or partial progress; task group |
| Monitoring | Noisy primary observation; optional independent secondary observation and validity | Binary sign of latent simulated state; task group |
| Adaptation | Four continuous synthetic features and a three-category one-hot task context | Binary rotating-boundary label; independently generated samples per task/partition |
| Scientific agents | Candidate mechanisms, controlled stimulus, observations and action costs | Known simulator mechanism index; task group |
| Compact models | Structured six-token prompt, verified synthetic teacher action/logits during fitting | One allowed action reference; task group and related episodes |

Default seeds are 11, 23, 31, 41, 53 and 61 for the corresponding independent families. `rng_for` derives partition-specific streams from the seed and stream ID; group IDs include their partition. Default configurations are instructional design choices, not observed cohort statistics:

| Stage | Train | Validation | Test in 07 |
| --- | --- | --- | --- |
| 01 | Not applicable | 16 groups, eight fault variants | 20 groups, same predefined variants |
| 02 | Not applicable | 18 groups, six conditions | 24 groups, same conditions |
| 03 | Not applicable | 30 groups, four conditions | 36 groups, same conditions |
| 04 | 120 samples per task | 100 per task | 160 per task |
| 05 | Not applicable | 24 groups, five conditions | 30 groups, same conditions |
| 06 | 36 groups, 12 episodes each | 16 groups, 12 episodes each | 20 groups, 12 episodes each |

Observed counts are reported by the notebook code after generation. Related group variants remain together, but the same finite vocabulary and simulator mechanisms recur across partitions; this is not evaluation on unseen semantic task families. No fake cross-dataset correspondence or patient pairing is created.

Optional real-source integration is not part of the current core. A local model loader accepts an explicit source URL, revision, licence, processing-permission statement and a local directory; the operator must verify these against the original release. Do not run on private patient data, transmit restricted traces or enable remote custom code. No specific pretrained model is selected, downloaded or evaluated by this implementation.

## 3. Data Preparation and Representations

Memory records are typed immutable objects. Exclude wrong namespace/case, permission or trust mismatch, future episode or availability, and stale or expired observations before ranking. Same-key revisions are resolved by observed time, availability and revision; conflicting latest values are withheld. Write deduplicates exact record identities; identity collisions raise errors; invalidated records cannot be reinserted during the store's lifetime. Capacity is bounded with oldest-record eviction. The store is a finite teaching implementation, not a transactional database or production privacy boundary.

HashingVectorizer uses 128 dimensions with non-negative, L2-normalised features and no fitted vocabulary. For unit-normalised record and query vectors, the dot product equals cosine similarity. Hybrid scores add an exact-key indicator and a small inverse-age term. Retrieval is restricted to three records by default; the window keeps two recent eligible records. The recurrent baseline is a deterministic newest-observation state, not a trained recurrent memory network. Text is evidence, not execution authority.

Planning treats observations and transitions as public history and the current gate reference as environment state. The action catalogue has inspect and advance only. An attempt costs one unit. A wrong choice is rejected; interrupted and unavailable operations are retained as failures.

Monitoring generates independent additive noise on the primary and corroborating measurement conditional on the latent state. The primary may shift; the schema may fail; corroboration may be unavailable. The policy receives only the measurement/validity fields. In adaptation, features and labels are generated independently for each split, with task identity as a legitimate context input. Compact prompts use a fixed 13-token vocabulary; no learned tokenisation or scaling is fitted across partitions. The teacher trace is rechecked for matching task/group/split, source/revision, schema, finite logits, allowed action and simulator reference. Deliberately corrupt proposals are rejected rather than corrected into positive demonstrations.

## 4. Experimental Design and Evaluation

Validation is the development role for non-fitted policies. Settings are prespecified; no final test result is used to select them. Training examples are confined to the train partition in 04 and 06. In 04 the validation set is the candidate-promotion reference, and current/past task accuracies alone determine the decision. Separate test streams are created in 07; the frozen model arrays are loaded rather than fitted. Forward-transfer probes on later validation tasks are descriptive and do not enter promotion.

The paired task comparison requires one row per declared task and method, with matching group, partition and available references. The planning and science benchmarks also reconcile recorded transitions, experiment counts and charges with case-level outcomes. Bootstrap confidence intervals use the mean paired success difference within each task group, then resample independent groups. The intervals are conditional on the simulated generator, configured policies and fitted weights; they are not population or retraining uncertainty. Adaptation reports its task-by-update matrix and forgetting separately, without treating task indices as independent participants.

| Family | Baseline and comparison | Outcomes |
| --- | --- | --- |
| Memory | None, window, recurrent, structured, vector, hybrid, sham wrong-key | Retrieval recall/precision, decision success, abstention, invalid retrieval, context-token proxy, latency and storage representation |
| Planning | Fixed, greedy with/without memory, hierarchical with/without memory, random | Completion, actions, rejected/blocked/actually executed invalid actions, recovery, exhaustion |
| Monitoring | Static, reflection, independent corroboration, sign-flipped sham | Correctness, coverage, correction, introduced errors, false reassurance/blocks, error detection, risk and reliability |
| Adaptation | Static, sequential, replay, gated replay | Validation decisions, learning histories, retained test accuracy and forgetting/backward transfer |
| Scientific | Fixed, random, expected-information greedy, information per cost | Hypothesis recovery, release confidence, wrong released hypotheses, posterior entropy, cost and failed measurements |
| Compact | Rule teacher, untrained, direct labels, verified-trace SFT, soft distillation; raw/guarded and optional int8 | Action success/validity, blocked invalid proposals, raw invalid predictions, abstention, p50/p95 latency, throughput and sampled RSS |

Recall is the number of relevant retrieved IDs divided by the number of reference-relevant IDs. Precision uses the retrieved count as denominator; undefined ratios remain missing. Coverage is released predictions divided by eligible tasks; selective risk is wrong released predictions divided by released predictions. Binary success metrics count withholding only when the reference protocol requires it. The final benchmark does not aggregate unlike outcomes into a composite score.

## 5. Methods, Models and Configurations

### 5.1. Memory and sequential decisions (01–02)

The core store compares $\mathrm{cos}(q,v)=q^\top v/(\|q\|\|v\|)$ for text vectors alongside structured key lookup. The hybrid method uses cosine plus a key-match term and inverse-age contribution. Eligibility is a hard filter, not a learned similarity penalty. Scoped records with different clocks cannot be combined without an explicit compatible mapping. Stage 01 retains retrieved record IDs and exclusion counts.

A finite-horizon process has state, action, transition, observation and reward; the policy conditions on observable history under partial observability. Stage 02 uses ordered subgoals. Fixed reads evidence; greedy attempts a local choice; hierarchical planning reserves one advance per outstanding gate and spends surplus on inspection. This is a transparent heuristic rather than an optimal POMDP solution. All methods share generated task references and per-task budgets. Faults include stale and contradictory priors, interruption, unavailable observations and tight budget.

### 5.2. Observable metacognition (03)

A static prediction is the sign of the primary measurement. Heuristic confidence is the maximum of the two logistic scores using slope two; it is not calibrated by construction. Reflection can flag invalid/low-confidence input and withhold the result without inventing a new observation. An independent checker uses separate corroboration and inverse-variance-weighted evidence, with assumed standard deviations 0.8 and 0.45. Shift and sign-flipped sham evidence challenge the measurement assumptions. The threshold is 0.65 and the checker is limited to one extra observation.

The evaluation retains initial and final decisions, flags, reasons and correctness before and after review. An inconclusive independent check is flagged, and false reassurance counts unflagged wrong responses that were released. Reliability bins compare mean confidence and observed correctness only for released predictions. No verbal self-report is used as proof of consciousness or faithful reasoning.

### 5.3. Continual learning and versioned adaptation (04)

The target for task j is the indicator that cos(1.25j)x1 + sin(1.25j)x2 + 0.35x3 is positive. A one-hot task context is concatenated to four features. The CPU classifier is Linear(7,20), ReLU, Linear(20,2); training uses cross-entropy and Adam with learning rate 0.025, batch size 32 and 25 epochs per update. All methods start from common initial weights. Static fits task zero only; sequential uses the current task; replay adds at most 32 prior examples per old task; gated replay evaluates the proposed model before promotion.

For task t, accept a candidate if the current-task validation gain is at least 0.01 and the largest previous-task validation regression is at most 0.05. These are instructional tolerances, not clinical thresholds. On rejection, return the previous immutable state. Save candidate versions and active state arrays; no source-code rewrite, permission expansion or unrestricted self-modification occurs. A policy change is limited to an explicitly coded candidate family, not arbitrary generated code. Replay uses more examples than sequential fitting, so comparisons are matched on task streams, not exact compute.

For accuracy A(i,j) after update i on task j, forgetting is max over updates i >= j of A(i,j) minus final A(T−1,j). Backward transfer is final accuracy minus the accuracy immediately after learning task j. The held-out matrix is evaluated from complete active snapshots with checked weight shapes and finite values. Forgetting requires a complete task-by-update accuracy matrix. Candidate decisions remain validation evidence. EWC/regularisation are discussed as alternative method families; rehearsal is the implemented learning baseline.

### 5.4. Scientific experiment selection (05)

The candidate mean responses are x, 0.65x² and 1.4 tanh(2x). Measurements have assumed Gaussian noise with standard deviation 0.65. Each experiment selects one of five stimuli −2, −1, 0, 1, 2; costs are 2, 1, 1, 1, 2, with total budget 5. An action cannot repeat. A fixed/random protocol provides controls. The information policy approximates expected entropy reduction with predictive bins including tail probabilities; the budget-aware policy divides gain by action cost.

The simulator generates the measurement and holds the mechanism reference. Bayesian updating normalises prior times Gaussian likelihood only after valid finite measurement. Faults include noise doubling, unavailable or malformed measurement and a cubic misspecification term. The 0.8 release threshold is fixed. Wrong released mechanisms and failed measurements remain visible. This is an experiment-planning sandbox, not autonomous real-world laboratory work or a causal clinical study.

### 5.5. Compact language policy and efficient inference (06)

The action-token model uses a 16-dimensional embedding, a 24-dimensional GRU hidden state and four output logits for inspect, retrieve, release and abstain. The structured prompt contains six tokens. The default training configuration is Adam learning rate 0.012, batch size 32, 18 epochs, common initial weights and seeded batch order. Direct labels and replay-verified teacher hard targets coincide by design on the matched positive training subset; their comparison is a sanity control. Soft distillation combines hard cross-entropy and temperature-scaled KL divergence with temperature 2 and mixing weight 0.5. The teacher logits are designed finite synthetic values, not external LLM outputs. This is a behavioural action-policy demonstration, not unrestricted text generation or access to private reasoning.

The deterministic teacher is a priority policy over permitted operations; replay checks identity, provenance, reference and authority. Invalid actions are blocked by a deterministic harness and mapped to abstention. Raw predictions are scored counterfactually without dispatch. CPU dynamic int8 quantisation of Linear/GRU is attempted only when a compatible backend is available; the quantised model is separately scored and timed. Resource rows contain identified hardware/software context, batch-one p50/p95 latency, throughput, sampled process RSS and model state-archive size. RSS includes the surrounding process, not just model allocations; sampling does not guarantee capturing the instantaneous peak.

LoRA expresses a low-rank update BA to frozen weights. Notebook 06 contains a numerical low-rank shape/parameter example; QLoRA adds a quantised frozen pretrained base with trainable low-rank adapters. The optional pretrained branch performs only bounded local proposals using compatible safetensors and a verified chat template. It does not claim pretrained LoRA/QLoRA training, teacher logit access, GPU performance or privacy certification. Model-specific dependencies and permissions must be checked before enabling it.

### 5.6. Final frozen benchmark (07)

Notebook 07 consumes six current configuration files and the model arrays from 04 and 06, verifies compatible schema and method catalogues, restores named ZIPs if necessary and creates independent test groups. No full training or candidate promotion occurs. It evaluates the same fault conditions and matched policies; quantised inference is attempted only when the validation route was measured. The optional local pretrained route is not part of this frozen test protocol.

## 6. Results and Comparative Analysis

This revision used static notebook and source checks and visual inspection of the three additional protocol figures. No notebook, focused test, main training run or held-out evaluation was executed. There are no compatible recorded numerical outputs. The stage metrics, retention matrices, resource tables and plots are generated when the reader executes the notebooks. Report negative results, missing metrics and unsupported optional routes without post-hoc changes to the test protocol.

## 7. Robustness, Uncertainty and Additional Analyses

The implementation contains scope/namespace/time/expiry checks, conflict resolution, bounded lifecycle checks, sham memory, interruption and missing-tool fixtures, malformed and contradictory evidence, shifted observation distributions, sham corroboration, replay and candidate rollback, posterior misspecification, invalid teacher actions, raw-versus-guarded predictions and optional quantisation regression. Attempts, blocked actions and executed invalid operations are explicitly distinguished in task-level evidence. The tests exercise small synthetic examples; they are not a security proof.

Group-paired bootstrap is implemented for success differences in memory, planning, monitoring, scientific and compact families. Failure tables retain group and task denominators. Calibration and risk-coverage apply only to appropriate confidence outputs. Adaptation uses a separate task-by-update performance matrix; no arbitrary group bootstrap is imposed on this matrix. Timing is environment-dependent, and a single run does not establish general hardware performance.

No tests or scientific benchmark outcomes are asserted in the repository documents before execution. Further meaningful checks include repeated training seeds, stronger temporal/task-family distribution shifts, multi-step verified local-model traces and independently authorised real evidence. Keep the final test isolated from subsequent tuning.

## 8. Current Outputs and Reproducibility

The [notebooks](code/notebooks/) implement generation, theory, code, evaluation and export; the [source modules](code/src/) are import-safe and have no automatic training, data download or external actions. The [workflow figures](images/) are editable conceptual SVGs. The [focused test file](../tests/test_mmai11_adaptive_agents.py) is provided for targeted verification.

| Stage | Main generated artefacts (under local output/) | Downstream consumer |
| --- | --- | --- |
| 01 | Task registry, record snapshots, retrieval traces, cases, metrics, fault metrics, comparison figure, 01_config.json | 07 uses configuration |
| 02 | Public task table, transition traces, cases, metrics, fault/horizon tables, figure, 02_config.json | 07 uses configuration |
| 03 | Initial/final cases, monitor metrics, fault metrics, calibration, risk-coverage, figure, 03_config.json | 07 uses configuration |
| 04 | Validation matrix, learning history, candidate decisions, forgetting, figures, 04_config.json, 04_snapshots.npz | 07 loads frozen active arrays |
| 05 | Experiment traces, cases, metrics, fault metrics, mechanism/recovery figures, 05_config.json | 07 uses configuration |
| 06 | Training tasks, teacher traces, learning history, validation cases/metrics, resources, figures, optional branch status, 06_config.json, 06_students.npz | 07 loads frozen student arrays |
| 07 | Frozen protocol, task-family case/metric/fault/paired interval tables, traces, adaptation matrix, forgetting, resource and failure tables, final plots | Independent review |

These files are expected outputs, not existing numerical evidence. The numeric state archives use NPZ with pickle disabled on loading. Preserve the current stage ZIP outside ephemeral storage; downstream stages read explicitly named files and do not retrain to fill a gap. Code revisions are recorded in configurations; if code changes materially, regenerate dependent stages. Notebook 07 uses fetch-only synchronisation for its frozen run.

Use the repository's existing seven shared core modules unchanged. The MMAI10 contracts hard-code their own modality/marker vocabulary and current-episode roles; importing those task classes would improperly transfer their protocol. The present synthetic tasks use their own scoped schemas. MMAI10's authorised-feature and verified-RAG adapters, and MMAI09 retrieval functions, remain available as separate interfaces for a future explicitly compatible real-source route. There is no duplicated real clinical pipeline or reliance on preceding experimental outputs.

The default dependencies are the root scientific stack. The optional Transformers route uses compatible dependencies from MMAI07 only after local verification. No competing mandatory dependency lock is introduced. Use the code revision and configuration recorded during execution, record actual Python/PyTorch and hardware context and retain useful stage artefacts. No raw/restricted medical data, credentials or sensitive teacher traces should enter public Git.

## 9. Discussion, Limitations and Future Work

The synthetic protocols isolate specific methodological questions at low resource cost. Their finite vocabularies, designed teacher, simplified observation distributions, prescribed mechanism catalogue and task-conditioned classifier cannot represent clinical complexity or open-world language tasks. The deterministic store has finite record capacity but lifetime tombstones; production persistence, transactions, concurrency and comprehensive security require separate evaluation. The hierarchical planner is a bounded heuristic; independent monitoring uses an assumed measurement model; candidate promotion is offline and limited to known configurations. The teacher is exact on accepted demonstrations, which makes the direct-label/SFT comparison intentionally equivalent. These limitations matter more than a favourable synthetic score.

Future extensions should establish genuine source licences, compatible identity and time contracts, independently verified teachers, externally meaningful task families and bounded evaluation before integration. No unrestricted self-modifying source, real patient experiment, clinical recommendation, external action or causal medical claim is in scope. Clinical deployment, privacy/security certification and faithful reasoning are not established by this work.

### Selected methodological references

The following sources support method concepts, not reproduced results:

- Park et al. (2023), [Generative Agents: Interactive Simulacra of Human Behavior](https://arxiv.org/abs/2304.03442), memory and reflection architectures.
- Shinn et al. (2023), [Reflexion: Language Agents with Verbal Reinforcement Learning](https://arxiv.org/abs/2303.11366), feedback and reflective memory.
- Lindley (1956), [On a Measure of the Information Provided by an Experiment](https://doi.org/10.1214/aoms/1177728069), expected information as an experimental-design principle.
- Hu et al. (2021), [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685), low-rank parameter-efficient adaptation.
- Dettmers et al. (2023), [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314), quantised frozen base and low-rank adapter training.
- Multimodal Medical AI Research Blueprint V9 (1 December 2026), MMAI11 and 03G.9–03G.10; approved project scope and historical method lineage N086–N090, N081.
