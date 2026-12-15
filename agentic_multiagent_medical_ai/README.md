# Agentic & Multiagent Medical AI

MMAI10 | Presented by Reza Saadatyar (2026).

An educational study of bounded agent orchestration, from typed tool calling and finite-state workflows to scoped multiagent coordination, context-aware routing, secure delegation and failure recovery. The objective is to compare orchestration policies while keeping task references, available tools and execution constraints explicit.

**Status:** Revised research and evaluation notebooks. Six notebooks, five study modules, ten conceptual SVGs and focused tests are included. Full notebook execution, actual results, optional real-tool/model integration and scientific validation are pending. No clinical claims are made.

![MMAI10 conceptual learning and execution programme](images/00_mmai10_overview.svg)

[Research Methods and Evidence](RESEARCH_METHODS_AND_EVIDENCE.md) · [Programme overview](../README.md)

## 1. Dataset and Experimental Protocol

The main route generates explicitly fictional case groups and categorical markers A/B/C for one to three required modalities (image, ECG, clinical, evidence, surgical and acquisition). The default registry specifies 30 groups with a seed-based group partition: 20 development and 10 test groups by design; counts and distributions are displayed during execution. Eighteen controlled fault variants per group are defined in code. Related scenarios remain together. No actual patient records, images, signals or clinical predictions are acquired.

Reference task outcomes are prescribed by the fixture design and are separate from policy inputs. All policies receive fresh equivalent read-only environments and common maximum attempts (12), synthetic cost units (20), retry allowance (1 where used) and output uncertainty bound (0.25). The development-only routing rule is selected by task success and mean cost; the held-out groups are used for the frozen final comparison. The source and reference generator are public, so this is not a blinded or clinical study.

## 2. Experimental Programme

| ID | Notebook | Required current inputs |
| --- | --- | --- |
| MMAI10.01 | [Agent Foundations, Planning and Structured Tool Calling](code/notebooks/01_agent_foundations_planning_tool_calling.ipynb) | None |
| MMAI10.02 | [Deterministic Workflows and Single-agent Architectures](code/notebooks/02_deterministic_workflows_single_agents.ipynb) | 01 roster |
| MMAI10.03 | [Multiagent Systems, Communication and Specialist Agents](code/notebooks/03_multiagent_communication_specialists.ipynb) | 01 roster; 02 comparison |
| MMAI10.04 | [Multimodal Medical Tool Integration and Context-aware Agents](code/notebooks/04_multimodal_tool_integration_context_agents.ipynb) | 01 roster |
| MMAI10.05 | [Adaptive Orchestration, Dynamic Routing and Secure Delegation](code/notebooks/05_adaptive_routing_secure_delegation.ipynb) | 01 roster; 03 comparison |
| MMAI10.06 | [Integrated Medical Agent Evaluation and Failure Recovery](code/notebooks/06_integrated_agent_evaluation_failure_recovery.ipynb) | 01 roster; 05 frozen router |

The deterministic workflow, observation-dependent single-agent policy, fixed chief/specialist architecture and adaptive router use the same registered tools. Context-blind and context-aware controls, schema and permission violations, conflicting evidence, simulated timeouts, stale records and recovery are examined. The release verifier is deterministic and separate from the proposed actions. An optional structured JSON adapter accepts local model proposals without granting execution authority; no pretrained model is required or claimed to have run.

## 3. Main Results

No full experiment has been executed and no result tables are distributed. The benchmark checks each episode's trace against its scenario, terminal outcome, attempt limit and cost. Generated metrics will distinguish task success, coverage, accepted accuracy, exact source support, reference-inconsistent releases, attempted versus executed invalid calls, conditional recovery and resource cost. Held-out paired group intervals will be interpreted as conditional software-benchmark uncertainty, not clinical population evidence.

## 4. Running and Reviewing the Study

Use Google Colab (including VS Code connected to Colab) and the repository's existing [common environment](../requirements.txt). The mandatory route uses CPU, Python, pandas, NumPy and Matplotlib; no extra dependency file, paid API, clinical data or GPU is necessary. Install only missing compatible packages. Begin with [Notebook 01](code/notebooks/01_agent_foundations_planning_tool_calling.ipynb) and execute in order. Each notebook has separate checkout and shared environment setup. Use the current output ZIP from the relevant producer when starting a fresh runtime. The final stage uses fetch-only shared synchronisation, restores the development-selected rule and records its code revision. The revised notebooks and Python sources were checked statically.

Optional permitted local feature interfaces are documented in Notebook 04 and [the scientific document](RESEARCH_METHODS_AND_EVIDENCE.md). They require actual source identity, schema, time and permission correspondence; the prior studies need not be executed for the default route.

Focused tests: from a checkout root, run `python -m pytest tests/test_mmai10_agents.py -q`. These tests are not a substitute for the full notebook evaluation.

## 5. Files and Saved Outputs

| Location | Purpose |
| --- | --- |
| [code/notebooks/](code/notebooks/) | Six numbered scientific notebooks |
| [code/src/](code/src/) | Task/tool contracts, fixtures, runtime, adapters and evaluation |
| [images/](images/) | Ten editable conceptual SVGs |
| `output/` | Stage-owned current CSV, JSON and PNG artefacts after execution |
| [RESEARCH_METHODS_AND_EVIDENCE.md](RESEARCH_METHODS_AND_EVIDENCE.md) | Detailed methods, evaluation, limitations |
| [Targeted tests](../tests/test_mmai10_agents.py) | Bounded local behaviour and interface checks |

Only useful flat stage-prefixed outputs are saved. Reruns replace the stage's current named files; later notebooks restore explicit compatible inputs. No original or restricted biomedical data belong in the public repository.

## 6. Interpretation and Scope

The study evaluates software-level orchestration with synthetic references, not the accuracy of medical imaging, physiological models, diagnoses, real clinical actions or faithful internal reasoning. Simulated timeouts are local exceptions, cost units are not currency or token billing, and escalation is not a live clinician contact. The scope/validation controls address the registered sandbox, not general hostile Python execution, real identity authentication or comprehensive security. Persistent memory and adaptation belong to MMAI11; broad trustworthy and causal assurance belongs to MMAI12.
