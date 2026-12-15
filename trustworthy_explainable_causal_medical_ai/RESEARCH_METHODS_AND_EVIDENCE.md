# Trustworthy, Explainable & Causal Medical AI: Research Methods and Evidence

MMAI12 | **Status:** Implementation reviewed at source level. Full execution and scientific validation are pending.

See the [study README](README.md) for the approved sequence and [programme overview](../README.md) for the research boundaries.

## 1. Research Objective and Scope

Develop a reproducible educational assurance programme covering statistical inference, calibrated probability, distribution-free uncertainty, attribution, mechanistic intervention, causal estimation and bounded agent verification. The eight stages follow MMAI Blueprint V9 Part I and retained A08, SO02, N052, N075, N079, N083–N085, N089 and B008 directions. Independent questions retain separate inputs and references. Imaging-specific assurance remains in Medical-Image-Processing. Earlier MMAI results are not assumed available.

## 2. Data Sources, Cohort and Target Definitions

| Family | Synthetic source | Independent unit and reference |
| --- | --- | --- |
| Grouped prediction | Repeated feature rows and Bernoulli target; outcome-associated shortcut control | Fictional group; binary label |
| Probability reliability | Independent binary records, measurement offset stress | One group per row; simulation label |
| Conformal | Binary records and separate heteroscedastic horizon regression | One group per horizon; simulated target |
| Attribution | Six features, known nonlinear logit and fitted classifier | Fictional group; model outputs |
| Mechanistic | Four tokens, signal/shortcut/distractor | Independent sequence; controlled reference token |
| Causal | Baseline covariates, exposure, continuous outcome | Independent unit; known sample ATE/CATE |
| Formal | Finite states, allowlisted actions | Abstract state/transition/trace; declared properties |
| Fault | Constructed clean and fault variants | Scenario within fictional group; independent fixture labels |

No clinical records are downloaded or used. Sample sizes and seeds are teaching settings, not clinical cohort counts. Real data require actual source release, access, licence, cloud permission, target/time semantics and split verification. No pretrained medical model is required or distributed.

## 3. Data Preparation and Representations

The grouped simulator provides X [N,6], binary target, group and subgroup IDs. The first four columns are fictional signal/record features, the fifth an intentionally outcome-associated shortcut and the sixth noise. Group partitioning precedes fitting. The shortcut is explicitly invalid as an early clinical predictor. Logistic and reliability examples fit scaling on Training only. Class-set calibration uses independent groups rather than repeated correlated rows. Calibration scores and class split membership are saved. Independent coverage indicators use Wilson binomial intervals. The interval-score summary excludes empty intervals and reports its denominator separately. Horizon regression has a single target per group at each prespecified horizon.

The token classifier consumes integer IDs [N,4] and hidden states [N,4,16]. Causal baseline X precedes exposure A and outcome Y; simulated truth is reserved for evaluation. Verification states include attempts, evidence class, delegated permission, memory scope, adaptation and terminal status. All local actions are mock, without arbitrary execution or external effects.

## 4. Experimental Design and Evaluation

| Stage | Fitting/evaluation roles | Comparisons and metrics |
| --- | --- | --- |
| 01 | Group-disjoint Training, Validation, Calibration and Test | Prevalence/logistic/control, AUROC, AP, class metrics, Brier, paired group bootstrap, subgroup stress |
| 02 | Train members; independent Calibration; held-out Test | Single/ensemble/dropout/calibrated probabilities, NLL/Brier/ECE, entropy proxies |
| 03 | Train; Validation for abstention; separate Calibration; Test | LAC/APS/RAPS coverage/efficiency, selective risk, residual/CQR intervals |
| 04 | Fit classifier on Training; held-out fictional cases | Completeness, deletion/retention, baseline/randomisation, recourse |
| 05 | Train token model/SAE; development probes; held-out sequences | Probe accuracy, reconstruction/sparsity, patch effects, scripted claim checks |
| 06 | Cross-fitted nuisances; independent CATE test | Naive, g-computation, IPW, AIPW, error, overlap/balance, ESS, CATE RMSE |
| 07 | Exhaustive finite reachability, not learned fitting | Guarded/weak abstractions, invariants, ranking and counterexamples |
| 08 | Explicit current files, independent constructed faults | Detection, false alarms, unsafe release, metamorphic relations and replay |

Binary metrics use label 1 as positive. AP is average precision, not trapezoidal PR-AUC. Row metrics and independent group support are distinct. Undefined quantities remain missing. Group bootstrap conditions on fitted models and resamples paired group-average Brier differences. Subgroup analyses are exploratory. Selective risk uses accepted-case denominators. Conformal marginal coverage assumes exchangeability; controlled shift is an empirical stress test, not a guaranteed correction.

## 5. Methods, Models and Configurations

### 5.1 Statistical evaluation (01)

Logistic regression estimates a sigmoid of an affine logit. The Training prevalence baseline and eligible feature model are specified before Test. The outcome-associated shortcut is a negative control. Paired group Brier differences average squared-probability error contrasts within groups and then across groups. The percentile bootstrap and exploratory Wilcoxon statistic quantify different aspects of paired evidence.

The Test subgroup audit reports pointwise 95% Hoeffding intervals for group-balanced Brier score and recall of class 1, conditional on the fitted models. Each independent group contributes its mean eligible row score. All groups contribute to Brier score, and only groups with positive labels contribute to recall at the fixed 0.5 threshold. For $G$ eligible groups, the interval half-width before clipping is $\sqrt{\log(2/\alpha)/(2G)}$. Small subgroups can yield a full-range interval. With zero eligible groups, the estimate and bounds are missing. The interval metrics in `01_metrics.csv` use eligible independent groups as their denominator. These exploratory intervals do not test subgroup differences.

### 5.2 Probability and uncertainty (02)

Three MLP members (24 hidden units, dropout 0.2, fixed seeds 21–23, 45 full-batch epochs) form an ensemble. A single member provides 25 stochastic dropout samples. Temperature is fitted by independent calibration NLL, and isotonic regression fits a monotone map. ECE uses 5/10/20 bins. Predictive entropy minus mean member entropy is an empirical disagreement proxy, not an exact Bayesian posterior. Member budgets differ.

### 5.3 Conformal and selective prediction (03)

The finite-sample rank is ceil((n+1)(1-alpha)); when rank exceeds n, use infinity. LAC uses one minus candidate probability. Deterministic APS sums probabilities through the candidate class; RAPS adds 0.05 times positive rank excess above 1. These are deterministic, not randomised variants. Alpha is 0.1. Residual and quantile regression intervals use independent calibration at horizons 1, 3 and 6. CQR expands/contracts sorted raw bounds by a calibrated score. Empty sets and intervals are retained. Weighted conformal requires justified density ratios and overlap; it is discussed, not implemented as a shift correction. Validation selects the largest fixed-grid threshold retaining at least 70% coverage. The same threshold is evaluated on both Test and the observation-shift cohort.

### 5.4 Attribution and recourse (04)

Integrated gradients use trapezoidal integration (64 steps); exact Shapley enumerates a fixed-baseline game, not conditional SHAP. The known nonlinear logit includes an interaction and irrelevant feature. Compare learned and known functions, random rankings, alternate baseline, parameter randomisation, concept block and permutation. Recourse searches a fixed grid changing only two features within bounds; predictor validity/distance are not evidence of medical actionability.

### 5.5 Internal intervention (05)

One residual attention block (width 16, two heads) uses CLS readout and 80 fixed training epochs. Linear probes fit development activations with shuffled-label controls. Sparse autoencoder uses 32 latent features and L1 activation penalty 0.02. Paired clean/corrupt margins and clean, shuffled and zero patches quantify local effects. The shuffled donor comes from a different case. Restoration is undefined if contrast vanishes. Scripted claims compare token swaps and probability changes. The model is not an LLM; a licensed pretrained medical LLM/free-form rationale benchmark remains an optional extension.

### 5.6 Causal estimation (06)

At time zero, baseline X precedes fictional exposure A and fixed endpoint Y. DAG includes X as common cause, optionally hidden U; true effect is 1+0.5 X2. Under consistency, exchangeability and positivity, standardisation identifies the average effect. Five-fold cross-fitting estimates propensities and arm-specific regressions; clip propensities at 0.03 before evaluation. AIPW combines the outcome contrast with inverse-propensity residual corrections. Report balance, ESS and weak-overlap/hidden-confounding scenarios. Forest T/DR meta-learners evaluate CATE against independent simulated truth, not a specialised causal forest. Repeated simulations assess approximate interval coverage. ATT is a separate simulator reference, not real clinical treatment effectiveness.

### 5.7 Formal verification (07)

Breadth-first search explores reachable states and open-state edges from two initial authority conditions. Invariants cover eligible release, case/time scope, memory/adaptation authority and bounded attempts. A ranking argument proves termination only for the abstraction assuming available actions are taken. The trace monitor checks observed state invariants, authority changes, action-dependent progress, abstention and escalation at the attempt bound. Weak policy deliberately permits invalid states. Optional Z3 checks an abstract Boolean formula; PRISM needs probabilistic transitions and is not used. No real clinical action is available.

### 5.8 Integrated testing (08)

Read explicitly named metrics/configs and validate family, source, schema, stage, revision presence, keys and denominator. Schema compatibility is not scientific certification. Fixtures distinguish benign missing note and unsafe faults. A plausible fabricated reference deliberately exposes the incomplete checker. Enumerate action pairs, replay selected failures, check clean-fixture acceptance before testing optional-note invariance and repair one of two simultaneously injected scope faults against a matched reference. The loss reduction is scenario-specific, not causal responsibility. Report detection, false alarms, unsafe releases and subgroup results with separate denominators. No overall trustworthiness score.

## 6. Results and Comparative Analysis

Full experiments have not been executed. No numerical findings, performance rankings, statistical significance, clinical utility or generalisation are established. Interpret current outputs after execution, retaining negative findings and failed cases.

## 7. Robustness, Uncertainty and Additional Analyses

Controlled stresses include shortcut reversal, observation shift, subgroup comparison, conformal miscoverage, attribution baseline/randomisation, token patch controls, hidden confounding/weak overlap and bounded faults. These do not establish external clinical reliability or comprehensive security.

## 8. Current Outputs and Reproducibility

Every stage writes `NN_config.json` and `NN_metrics.csv` recording task, source, settings, revision and metrics. Additional expected outputs (not generated at authoring time):

| Stage | Additional outputs |
| --- | --- |
| 01 | `01_split.csv`, `01_test_predictions.csv`, `01_paired_brier.csv`, `01_brier_comparison.png` |
| 02 | `02_split.csv`, `02_test_predictions.csv`, `02_reliability.csv`, `02_reliability.png` |
| 03 | `03_class_split.csv`, `03_calibration_scores.csv`, `03_class_sets.csv`, `03_risk_coverage.csv`, `03_intervals.csv`, `03_risk_coverage.png`, `03_horizon_coverage.png` |
| 04 | `04_attributions.csv`, `04_counterfactuals.csv`, `04_attribution.png` |
| 05 | `05_sparse_features.csv`, `05_patch_effects.csv`, `05_behavioural_audit.csv`, `05_patch_effects.png` |
| 06 | `06_synthetic_cohort.csv`, `06_effects.csv`, `06_balance.csv`, `06_overlap.csv`, `06_cate.csv`, `06_repetitions.csv`, `06_estimator_error.png` |
| 07 | `07_reachable_states.csv`, `07_counterexamples.csv`, `07_optional_smt.csv`, `07_trace_monitor.csv`, `07_monitor.png` |
| 08 | `08_integrated_metrics.csv`, `08_fault_traces.csv`, `08_combinatorial_traces.csv`, `08_missed_faults.csv`, `08_counterfactual_fault_replay.csv`, `08_fault_release.png` |

The [source modules](code/src/) implement the calculations. The [focused test file](../tests/test_mmai12_trustworthiness.py) targets synthetic contracts rather than full experiments. Save stage ZIPs before resetting Colab; 08 consumes explicit 01–07 metrics/configs via the shared restore helper. Reruns replace owned current files without historical fallback. Pin final revision and settings, record package versions/hardware and regenerate affected outputs after material changes. The common [requirements](../requirements.txt) support the default route; optional Z3 skips when absent.

## 9. Discussion, Limitations and Future Work

The default route remains a synthetic teaching implementation awaiting scientific validation. Simulations do not measure clinical performance, population fairness, treatment effectiveness or clinician-facing explanation quality. The controlled classifier is not a medical language-model benchmark. Formal properties apply only to the specified model and assumptions. Fault injection cannot establish comprehensive security. Real-model, linked-cohort, external and prospective validation require separate protocols, permissions and resources. Review actual outputs after execution and correct demonstrated defects without selecting on Test.

Method lineage: approved MMAI Blueprint V9, Part I MMAI12 and retained A08, formal workflow verification, fault injection, mechanistic interpretation and B008 conformal/causal extensions. This independent teaching design does not reproduce research-advert findings.
