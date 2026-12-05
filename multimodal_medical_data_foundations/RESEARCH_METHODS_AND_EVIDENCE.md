# Multimodal Medical Data Foundations: Research Methods and Evidence

MMAI01 | Presented by Reza Saadatyar (2026).

**Status:** Initial implementation; full notebook execution and scientific validation pending.

This document explains the implemented teaching tasks, data contracts, scientific safeguards and current verification. The [study README](README.md) contains the learning order and execution links. All diagrams are conceptual unless explicitly generated from actual execution.

## 1. Research Objective and Scope

MMAI01 establishes how numerical methods, biomedical measurements, relational identity, available-at time, independent groups and reproducible interfaces determine the validity of later multimodal AI tasks. It teaches from first principles and separates the computational independence of numerical and unimodal examples from the linked relational teaching pipeline.

The study implements six notebooks as specified in Blueprint V9. It does not train a medical representation encoder, create a validated clinical cohort or implement advanced fusion, NLP, longitudinal inference or omics modelling. Those belong to subsequent studies.

## 2. Data Sources, Cohort and Target Definitions

| Task | Source and observation unit | Status |
| --- | --- | --- |
| Numerical foundations | Deterministic arrays and independent simulated observations | Synthetic |
| Modality examples | Independent image, EHR/text, signal, motion and count representations | Synthetic |
| Relational clinical example | Fictional namespaced patient, encounter and candidate event records, release 1.0 | Synthetic |
| Optional image exchange | Simulated MIP-compatible feature record | Synthetic; not an actual MIP export |
| Future clinical and spatial sources | MIMIC-IV/ED/CXR/ECG, HEST-1k or suitable alternatives | Candidate only; no acquisition or access claim |

The relational generator is seeded. Patients have repeated encounters; patient, encounter and event keys are not interchangeable. Laboratory values, diagnosis codes and note text are fictional. The generator intentionally includes wrong-source/wrong-patient events, an orphan, unknown timing, competing candidates and exact-boundary cases. It assigns a fictional binary outcome or unknown/censored status; it does not simulate validated disease mechanisms.

The analytic unit is an encounter with a labelled fictional binary outcome and valid 24-hour horizon. Patient is the independent split group. Eligibility does not require every modality. The acquisition window is six hours before the index, inclusive. Event and availability times are synthetic hours, not real dates. Candidate events encode modality metadata; corresponding image, waveform or molecular arrays are not claimed.

## 3. Data Preparation and Representations

### Measurement and modality schema

The v1 modality contract includes source, release, namespace, sample ID, modality, axes, shape, dtype, units, data origin and measurement status. Time arrays require positive sampling frequency and seconds; channel and gene identifiers must match their axes. Optional physical spacing is positive and accompanied by a frame. Validity masks are Boolean and shape-aligned; finite values are required at valid positions.

CT attenuation, MRI sequence-dependent signal, radiographic projections, ECG/EEG, acceleration, clinical measurements, text and molecular counts have different semantics. Sampling frequency is the reciprocal of the time step; Nyquist frequency is half the sampling frequency. Aliasing, measurement bias and random error are illustrated independently. A zero reading can be observed, while a padded zero is not a valid observation.

### Individual modality processing

The axis-aligned phantom uses cell-centred image resampling with declared physical extent. It is not a general physical registration or image reconstruction routine. A versioned optional visual interface requires patient/study keys, source/release, frame, invertible affine, acquisition and availability, feature order, units, processing/model version, quality flags, uncertainty and origin/status. Compatibility is not a permission check.

ECG and EEG examples use different illustrative Butterworth bands (0.5–40 Hz and 1–35 Hz at 250 Hz); motion uses a separate low-pass example. Offline forward-backward filtering is non-causal. A causal prefix check compares the original input with one whose future portion is altered. Polyphase offline resampling reduces aliasing before integer downsampling. Missing channels are masked separately, and windows use a half-open index interval.

Raw counts are nonnegative integer observations. The illustrative per-observation transform is log(1 + 10000 × count / library size) for a positive library size, with zero-library invalidity preserved separately. Sparse processing is used before the small dense demonstration. No data-dependent batch correction or feature selection is fitted on held-out observations.

### Relational identity and time

Patient and encounter tables are joined with namespaced composite keys. Candidate events retain their raw identities, time and units. The SQL aggregation groups before joining to avoid encounter-level fan-out; an independent pandas aggregation checks the result. Diagnosis and lab availability is not inferred from acquisition time. Fictional notes illustrate normalisation and the limitations of literal negation matching.

For index time t0, event time te and available time ta, the admissible rule is t0 − 6 ≤ te ≤ ta ≤ t0 (hours). Unknown timing, unmatched identities, invalid time order, post-index and outside-lookback candidates are rejected with explicit reasons. The rule is specific to this educational task.

## 4. Experimental Design and Evaluation

The principal reference comparisons are numerical agreement, schema validity, known identity and time decisions, reproducible group partitions and train-only transformation invariance.

| Stage | Reference and check |
| --- | --- |
| 01 | Analytic dot product, decompositions, finite-difference/automatic gradient, Bayes reference, sample variance and small simulated baseline metrics |
| 02 | Known aliasing example, explicit schema, masks and synthetic measurement summaries |
| 03 | SQL versus independent pandas counts, duplicate/orphan checks, join cardinality and text/lab provenance |
| 04 | Physical extent, filter response, causal-prefix invariance, channel validity, expression scale and interface compatibility |
| 05 | Known identity/time edge cases, deterministic ties and permutation-invariant selection, presence versus dropout |
| 06 | Independent patient-group separation, labelled cohort accounting, held-out shift test of train-only parameters and manifest compatibility |

The numerical learning example uses independent simulated rows with deterministic Train/Validation/Test assignment, training-fitted scaling and fixed model settings. For the relational task, group randomisation approximates 60/20/20 by patient, not encounter. Alternative site grouping and independent donor/spot examples are demonstrations, not external validation. Report actual counts after execution. No model or threshold selection based on Test is performed.

## 5. Methods, Models and Configurations

### MMAI01.01 — Mathematical, statistical and computational foundations

[Notebook 01](code/notebooks/01_mathematical_statistical_computational_foundations.ipynb) covers Python structures, NumPy/pandas, array shape and broadcasting, linear maps, inverse/pseudoinverse, SVD/eigenvectors and projections. It computes central differences for a quadratic and compares them with PyTorch autograd. Probability exercises include Bayes' rule, distribution sampling, covariance, independent-sample t interval, bootstrap, one-sample test and effect size. The model exercises compare a training-mean regression baseline, linear regression, training-prevalence classification baseline, logistic regression and a small PyTorch linear model with binary cross-entropy and L2 weight decay. A multiclass cross-entropy example uses integer class labels. Seed 42 and fixed CPU-scale training are teaching settings, not optimised medical models.

### MMAI01.02 — Biomedical modalities and representations

[Notebook 02](code/notebooks/02_biomedical_modalities_and_representation.ipynb) demonstrates image, text tokens, EHR, ECG, EEG, IMU and expression representations with explicit axes, source/release and validity. A known aliasing example and a simulated noisy measurement establish the difference between sampling and measurement uncertainty. HEST is considered only as an example of source-provided image/spot/expression correspondence.

### MMAI01.03 — Clinical data engineering

[Notebook 03](code/notebooks/03_clinical_data_engineering_sql_ehr_text.ipynb) implements SQLite queries, WHERE/GROUP BY/HAVING, inner/left joins, a CTE and acquisition-ranking window function. Primary uniqueness and child-to-parent identity checks are performed. Candidate defects remain in the candidate event table for stage 05. Fictional lab and diagnosis records illustrate coding and time boundaries, not clinically validated ICD/LOINC examples.

### MMAI01.04 — Individual modality preparation

[Notebook 04](code/notebooks/04_imaging_signals_molecular_preparation.ipynb) applies the processing described in section 3. It writes arrays and validity masks to an NPZ, with metadata and QC. The MIP interface is exercised with synthetic visual features and does not require a checkout or trained encoder from another repository.

### MMAI01.05 — Linkage and missingness

[Notebook 05](code/notebooks/05_patient_linkage_temporal_alignment_missing_data.ipynb) selects one eligible candidate per encounter and modality using latest event time, earliest availability and lexicographic event ID. It retains competing candidates and reasons for rejection. MCAR, MAR and MNAR are explained as assumptions; they are not established from the observed missingness pattern. Additional simulated dropout is recorded separately from the original synthetic availability state.

### MMAI01.06 — Cohort governance and reproducibility

[Notebook 06](code/notebooks/06_multimodal_cohort_governance_reproducibility.ipynb) reconciles the stage 03 cohort and stage 05 selected events/availability. It excludes unknown or invalid targets, checks identity/time boundaries, and extracts an eligible pulse feature. It retains modality presence and event IDs as metadata. Candidate counts, discharge information, outcome and identity do not enter the feature vector. Median imputation and standardisation fit on Train only; the saved feature order, missing flags, median, mean and scale support reproducible transformation. The v1 manifest loads explicit current files, validates origin/release, group independence, keys, target/horizon and feature order.

## 6. Results and Comparative Analysis

Full notebook execution is pending. No computed notebook plots, empirical scores or clinical results have been generated or published. Nine independent lightweight tests were executed locally using the final corresponding six scientific source blobs and the test source blob. These tests passed. An initial CSV roundtrip failure revealed numeric inference of the textual release field; explicit string typing was added at the loader and upstream notebook read boundaries. This repair was verified in the independent test suite.

A separate small synthetic CSV handoff through stages 03, 05 and 06 was checked successfully, including source version typing, presence flags, grouped partitions, training-only transformation and manifest roundtrip. All six source modules and the test file compiled locally; their Git blob SHA values matched the prepared versions. All six notebook JSON documents and cell metadata, relative image links and seven SVG source structures were inspected. Complete local compilation of every notebook code cell and visual rendering of the exact seven SVGs were not completed because the working container could not retrieve the repository blobs directly. These checks remain outstanding; no full runtime or visual certification is claimed.

The observed evidence is software and synthetic reference behaviour only. Successful tests do not establish correctness for every source release, real-patient linkage, external generalisation or a complete Colab execution.

## 7. Robustness, Uncertainty and Additional Analyses

The independent checks include invalid schema/units, non-finite or missing channels, invalid filter bands, zero-library counts, incompatible visual geometry/time metadata, duplicate event identity, known source mismatch, missing availability, deterministic ties, post-index rejection, group overlap and corrupted/missing manifest data. The held-out shift example tests that training-derived preprocessing parameters are unaffected by held-out values.

Sampling uncertainty in notebook 01 assumes independent observations. Patient groups, encounters, spots, windows and channels are not interchangeable statistical units. Site grouping and donor grouping examples do not establish external validation or subgroup fairness. No clinical robustness, calibration or causal effect is inferred.

## 8. Current Outputs and Reproducibility

The [README](README.md) lists the six notebooks and seven conceptual figures. Current outputs are written to the study output directory with flat stage prefixes. Stages 01, 02 and 04 are independent examples; stages 03, 05 and 06 form the actual file dependency path.

| Consumer | Required named inputs | Producer |
| --- | --- | --- |
| 05 | `03_cohort.csv`, `03_events.csv` | 03 |
| 06 | `03_cohort.csv` | 03 |
| 06 | `05_pairs.csv`, `05_availability.csv` | 05 |
| Future compatible consumers | `04_modality_manifest.json` and arrays, or `06_data_manifest.json` and its explicit tables | 04 / 06, depending on the task |

The seven shared Core files remain unchanged. Existing stage output ZIP helpers package and restore named current files. The manifest loader does not use historical fallbacks. See [data guidance](../data/README.md) for storage, permissions and publication limits. No runtime result files are included in Git.

Independent test command: `python -m pytest -q tests/test_mmai01_foundations.py`. The tests ran locally on CPU with NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, scikit-learn 1.8.0 and PyTorch 2.10.0+cpu. These are observed test versions, not new compulsory dependency pins.

## 9. Discussion, Limitations and Future Work

The current synthetic path is intended to teach methods and establish reference behaviour. It cannot demonstrate clinical performance or the actual distribution of measurements, missingness and outcomes. The fictional target has no disease model. MIP feature compatibility is demonstrated only with simulated inputs; HEST and MIMIC are candidate sources and no source acquisition, individual permission, clinical linkage, release-specific adapter or real-data experiment has been established.

Future work should verify the actual source release, licence, cloud/secure-environment permission, cohort semantics, acquisition and available-at times, outcome horizon, modality pairing, independent units and data access. The real-data route remains deferred until these conditions are met; restricted data must never be transferred to an unauthorised service. Advanced encoders, fusion, clinical prediction and specialised omics belong to later MMAI studies. Initial implementation is not final scientific validation.

### References and source documentation

- [PhysioNet: Access and frequently asked questions](https://physionet.org/about/faqs/).
- [PhysioNet: Use of MIMIC data with large language models and online services](https://www.physionet.org/news/post/llm-responsible-use/).
- [PhysioNet: MIMIC-IV-ED](https://physionet.org/content/mimic-iv-ed/1.0/) (source documentation; no release selected here).
- [PhysioNet: MIMIC-IV-ECG diagnostic electrocardiogram matched subset](https://physionet.org/content/mimic-iv-ecg/1.0/) (source documentation; no release selected here).
- [Jaume et al., HEST-1k, NeurIPS 2024: dataset repository](https://github.com/mahmoodlab/HEST) and [source schema documentation](https://hest.readthedocs.io/en/latest/tutorials/2-Interacting-with-HEST-1k.html).
- [NumPy documentation](https://numpy.org/doc/), [SciPy documentation](https://docs.scipy.org/doc/scipy/), [pandas documentation](https://pandas.pydata.org/docs/), [scikit-learn documentation](https://scikit-learn.org/stable/), [PyTorch documentation](https://docs.pytorch.org/docs/stable/) and [SQLite documentation](https://www.sqlite.org/docs.html).
